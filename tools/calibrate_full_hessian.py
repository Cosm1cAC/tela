#!/usr/bin/env python3
"""
PhD-Grade Full-Hessian Coupled HSVDQuant + Hadamard-Domain GPTQ Calibrator for MiniMax-H3 W4A4.

Produces 100% h3-engine native `h3_svdquant_w4a4_v1` safetensors checkpoints directly loadable by
`h3`, `h3-validate`, and `h3-bench` with zero runtime overhead.

Algorithm (per linear layer W [N, K], empirical Hessian H = E[X^T X] [K, K], act RMS x_rms [K]):
  1. Damped Hessian: H_d = H + lambda * mean(diag(H)) * I  (lambda = 0.01, SPD guaranteed).
  2. RMS SmoothQuant (alpha=0.5, exact runtime BF16 s):
       W_s = W * diag(s),   H_s = diag(1/s) @ H_d @ diag(1/s).
  3. Exact Cholesky Square Root: L = cholesky(H_s)  (H_s = L L^T), so
       ||(W_s - W_hat_s) X_s^T||_F^2 / N_tok = ||(W_s - W_hat_s) L||_F^2.
  4. Hadamard-Domain Hessian: H_rot = H_G^T H_s H_G  (block-diagonal Walsh-Hadamard H_G, G=256),
     and exact GPTQ inverse Cholesky Hinv = cholesky(H_rot^{-1}, upper=True).
     Optional group-level ActOrder permutes G-column blocks by descending Hessian trace.
  5. Coupled Alternating Deflation (T outer iterations, arXiv:2610.11315):
     - Exact Hessian-weighted rank-r SVD of (W_s - Q_hat) L -> balanced BF16 factors (L_1, L_2).
     - Form residual R = W_s - bf16(L_1) @ bf16(L_2), rotate R_rot = R @ H_G.
     - Block-wise Hadamard-Domain GPTQ with per-(row, group) Hessian-weighted optimal clip_w grid
       search -> signed INT4 [-8, +7] codes + FP16 w_scale.
     - Final Hessian-weighted rank-r SVD polish on exact residual (W_s - Q_hat_final) L.
  6. Streaming atomic safetensors writer (< 3 GB host RAM).
"""
import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open


# ---------------------------------------------------------------------------
# Exact Walsh-Hadamard & Signed INT4 Pack/Unpack (bit-exact with C++ runtime)
# ---------------------------------------------------------------------------

_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def get_walsh_hadamard(group_size: int, device: torch.device) -> torch.Tensor:
    key = (group_size, str(device))
    if key not in _HAD_CACHE:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < group_size:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD_CACHE[key] = (h / math.sqrt(group_size)).contiguous()
    return _HAD_CACHE[key]


def apply_hadamard_cols(mat: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Applies block-diagonal Walsh-Hadamard H_G to the columns of mat [..., K]."""
    g = h_mat.shape[0]
    orig_shape = mat.shape
    return (mat.reshape(-1, orig_shape[-1] // g, g) @ h_mat).reshape(orig_shape)


def apply_hadamard_hessian(h_s: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Computes H_rot = H_G^T @ H_s @ H_G for symmetric [K, K] matrix H_s."""
    k = h_s.shape[0]
    g = h_mat.shape[0]
    ng = k // g
    # Right multiply columns: H_s @ H_G
    tmp = (h_s.reshape(k, ng, g) @ h_mat).reshape(k, k)
    # Left multiply rows: H_G^T @ tmp = (tmp^T @ H_G)^T (H_G is symmetric)
    out = (tmp.T.reshape(k, ng, g) @ h_mat).reshape(k, k).T.contiguous()
    return 0.5 * (out + out.T)


def pack_int4_signed(q_int: torch.Tensor) -> torch.Tensor:
    """Packs signed int4 [-8, +7] tensor [N, K] into uint8 [N, K//2] (even=low nibble, odd=high nibble)."""
    nib = (q_int.to(torch.int32) & 0xF).to(torch.uint8)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


def unpack_int4_signed(q_packed: torch.Tensor) -> torch.Tensor:
    """Unpacks uint8 [N, K//2] back to signed int32 [-8, +7] [N, K]."""
    n, half_k = q_packed.shape
    low = (q_packed & 0xF).to(torch.int32)
    low = torch.where(low >= 8, low - 16, low)
    high = ((q_packed >> 4) & 0xF).to(torch.int32)
    high = torch.where(high >= 8, high - 16, high)
    out = torch.empty((n, half_k * 2), device=q_packed.device, dtype=torch.int32)
    out[:, 0::2] = low
    out[:, 1::2] = high
    return out


# ---------------------------------------------------------------------------
# Streaming Safetensors Writer (exact h3_svdquant_w4a4_v1 contract)
# ---------------------------------------------------------------------------

class StreamingW4A4Writer:
    def __init__(self, out_path: Path, layer_specs: List[Tuple[str, int, int]], rank: int, group_size: int,
                 extra_meta: Optional[Dict[str, str]] = None):
        self.out_path = out_path
        self.tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.group_size = group_size

        meta = {
            "clip_w": "gptq_opt",
            "format": "h3_svdquant_w4a4_v1",
            "group_size": str(group_size),
            "hadamard": "walsh",
            "rank": str(rank),
            "smooth_alpha": "0.5",
            "smooth_stat": "rms",
            "symmetric_7": "False",
        }
        if extra_meta:
            meta.update(extra_meta)

        header: Dict[str, object] = {"__metadata__": meta}
        off = 0
        for prefix, n, k in layer_specs:
            specs = [
                (f"{prefix}.q_weight", "U8", [n, k // 2], n * (k // 2)),
                (f"{prefix}.w_scale", "F16", [n, k // group_size], n * (k // group_size) * 2),
                (f"{prefix}.lora_up", "BF16", [n, rank], n * rank * 2),
                (f"{prefix}.lora_down", "BF16", [rank, k], rank * k * 2),
                (f"{prefix}.smooth_scale", "BF16", [k], k * 2),
            ]
            for name, dtype, shape, nbytes in specs:
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
                off += nbytes

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - ((8 + len(hdr_bytes)) % 8)) % 8
        hdr_bytes += b" " * pad
        self.fp = open(self.tmp_path, "wb", buffering=8 * 1024 * 1024)
        self.fp.write(struct.pack("<Q", len(hdr_bytes)))
        self.fp.write(hdr_bytes)

    def write_layer(self, q_weight: torch.Tensor, w_scale: torch.Tensor,
                    lora_up: torch.Tensor, lora_down: torch.Tensor, smooth_scale: torch.Tensor):
        for t in (q_weight, w_scale, lora_up, lora_down, smooth_scale):
            cpu_t = t.detach().cpu().contiguous()
            self.fp.write(cpu_t.view(torch.uint8).numpy().tobytes())

    def finish(self):
        self.fp.flush()
        self.fp.close()
        os.replace(self.tmp_path, self.out_path)


# ---------------------------------------------------------------------------
# Checkpoint, LoRA, and Hessian Loaders
# ---------------------------------------------------------------------------


_CONVROT_CACHE: Dict[str, torch.Tensor] = {}


def get_convrot_hadamard_256(device: torch.device) -> torch.Tensor:
    """Exact ConvRot-256 regular Hadamard H_conv = (H_4 / 2)^otimes4 used by comfy_quant int8_tensorwise."""
    key = str(device)
    if key not in _CONVROT_CACHE:
        h4 = torch.tensor(
            [[1.0, 1.0, 1.0, -1.0],
             [1.0, 1.0, -1.0, 1.0],
             [1.0, -1.0, 1.0, 1.0],
             [-1.0, 1.0, 1.0, 1.0]],
            device=device,
            dtype=torch.float32,
        ) * 0.5
        h = h4
        for _ in range(3):
            h = torch.kron(h, h4)
        _CONVROT_CACHE[key] = h.contiguous()
    return _CONVROT_CACHE[key]


def load_layer_weight(ckpt_f, prefix: str, key_prefix: str, device: torch.device,
                      lora_handles: List[Tuple[object, float, set, str]]) -> torch.Tensor:
    w_key = f"{key_prefix}{prefix}.weight"
    w_raw = ckpt_f.get_tensor(w_key).to(device=device)
    if w_raw.dtype == torch.int8:
        sc = ckpt_f.get_tensor(f"{key_prefix}{prefix}.weight_scale").to(device=device, dtype=torch.float32)
        w = w_raw.to(torch.float32) * sc
        cq_key = f"{key_prefix}{prefix}.comfy_quant"
        if cq_key in ckpt_f.keys():
            cq_str = bytes(ckpt_f.get_tensor(cq_key).tolist()).decode("utf-8", errors="replace")
            if '"convrot": true' in cq_str or '"convrot":true' in cq_str:
                w = apply_hadamard_cols(w, get_convrot_hadamard_256(device))
    else:
        w = w_raw.to(torch.float32)

    # Fold optional LoRAs identically to h3::lora::stack.cpp + fold.cu (supports both diffusion_model. and bare prefixes)
    for lf, strength, lkeys, lprefix in lora_handles:
        a_key = f"{lprefix}{prefix}.lora_A.weight"
        b_key = f"{lprefix}{prefix}.lora_B.weight"
        if a_key in lkeys:
            a = lf.get_tensor(a_key).to(device=device, dtype=torch.float32)
            b = lf.get_tensor(b_key).to(device=device, dtype=torch.float32)
            rank = a.shape[0]
            alpha_key = f"{lprefix}{prefix}.alpha"
            if alpha_key in lkeys:
                alpha = float(lf.get_tensor(alpha_key).float().item())
                scale = strength * (alpha / float(rank))
            else:
                scale = strength
            w.addmm_(b, a, beta=1.0, alpha=scale)
    return w


def load_hessian_upper_tri(hess_dir: Path, entry: dict, device: torch.device) -> torch.Tensor:
    """Reads packed FP32 upper triangle from block_XX.bin and unpacks symmetric [K, K] on GPU."""
    dim = int(entry["dim"])
    tri_len = dim * (dim + 1) // 2
    fpath = hess_dir / entry["file"]
    with open(fpath, "rb") as f:
        f.seek(int(entry["offset"]))
        raw = np.frombuffer(f.read(tri_len * 4), dtype=np.float32).copy()
    tri_t = torch.from_numpy(raw).to(device=device, dtype=torch.float32)
    h = torch.zeros((dim, dim), device=device, dtype=torch.float32)
    idx = torch.triu_indices(dim, dim, device=device)
    h[idx[0], idx[1]] = tri_t
    h[idx[1], idx[0]] = tri_t
    return h


# ---------------------------------------------------------------------------
# Core Algorithms: Full-Hessian HSVD + Hadamard-Domain Block-Wise GPTQ
# ---------------------------------------------------------------------------

def safe_cholesky(mat: torch.Tensor, base_damping: float = 0.01) -> Tuple[torch.Tensor, float]:
    """Computes lower-triangular Cholesky L of damped SPD matrix H_d = mat + damp * mean(diag) * I."""
    k = mat.shape[0]
    diag = torch.diagonal(mat)
    diag_mean = float(diag.clamp_min(0.0).mean().item())
    if diag_mean <= 0.0:
        diag_mean = 1.0
    eye_idx = torch.arange(k, device=mat.device)
    damp = base_damping
    for _ in range(10):
        hd = mat.clone()
        hd[eye_idx, eye_idx] += damp * diag_mean
        L, info = torch.linalg.cholesky_ex(hd)
        if int(info.item()) == 0:
            return L, damp
        damp *= 2.0
    raise RuntimeError(f"Cholesky failed even at damping={damp}")


@torch.no_grad()
def hessian_weighted_svd_bf16(
    target: torch.Tensor,
    L: torch.Tensor,
    rank: int,
    niter: int = 6,
    oversample: int = 32,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Solves min_{L1 [N, r], L2 [r, K]} ||(target - L1 @ L2) @ L||_F^2 exactly via randomized SVD of
    M = target @ L, back-substituting L2 = (sqrt(S) * Vh) @ L^{-1}, rank-1 balancing, and exact BF16 round-trip.
    Returns (L1_bf16, L2_bf16, L1_f32, L2_f32).
    """
    n, k = target.shape
    q = min(rank + oversample, min(n, k))
    M = target @ L  # [N, K]

    gen = torch.Generator(device=target.device)
    gen.manual_seed(1337 + seed)
    omega = torch.randn((k, q), device=target.device, dtype=torch.float32, generator=gen)
    Y = M @ omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(niter):
        Z = M.T @ Q
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = M @ Qz
        Q, _ = torch.linalg.qr(Y, mode="reduced")

    B = Q.T @ M  # [q, K]
    # Exact SVD of small [q, K] via [q, q] symmetric eigendecomposition in FP64 for machine precision
    gram = (B @ B.T).to(torch.float64)
    gram = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram)
    top_idx = torch.argsort(evals, descending=True)[:rank]
    sv = torch.sqrt(evals[top_idx].clamp_min(0.0))  # [r] FP64
    u_small = evecs[:, top_idx]  # [q, r] FP64
    sq = torch.sqrt(sv).to(torch.float32)  # [r]
    inv_sq = torch.where(sv > 1e-12, 1.0 / torch.sqrt(sv), torch.zeros_like(sv)).to(torch.float32)

    u_sc = u_small.to(torch.float32) * sq[None, :]  # [q, r]
    v_sc = (u_small.to(torch.float32) * inv_sq[None, :]).T  # [r, q]

    L1 = Q @ u_sc  # [N, r]
    rhs = v_sc @ B  # [r, K] = sqrt(S) * Vh
    # Solve L2 @ L = rhs  <=>  L^T @ L2^T = rhs^T
    L2 = torch.linalg.solve_triangular(L.T, rhs.T, upper=True).T.contiguous()  # [r, K]

    # Rank-1 balancing so BF16 dynamic range is matched across L1 and L2
    nu = L1.norm(dim=0).clamp_min(1e-12)
    nd = L2.norm(dim=1).clamp_min(1e-12)
    alpha = torch.sqrt(nd / nu).clamp(1e-3, 1e3)
    L1 = L1 * alpha[None, :]
    L2 = L2 / alpha[:, None]

    L1_bf16 = L1.to(torch.bfloat16)
    L2_bf16 = L2.to(torch.bfloat16)
    return L1_bf16, L2_bf16, L1_bf16.to(torch.float32), L2_bf16.to(torch.float32)


@torch.no_grad()
def find_optimal_group_scale(
    w_blk: torch.Tensor,
    h_diag_blk: torch.Tensor,
    clip_ratios: Tuple[float, ...],
) -> torch.Tensor:
    """
    Finds per-row FP16 scale s_h [N] minimizing Hessian-diagonal-weighted quantization error
      sum_j h_diag_blk[j] * (w_blk[:, j] - dequant(w_blk[:, j], s_h))^2
    over candidate clip ratios for signed INT4 [-8, +7].
    """
    pmax = w_blk.clamp_min(0.0).max(dim=1).values
    nmax = (-w_blk).clamp_min(0.0).max(dim=1).values
    base_s = torch.maximum(pmax / 7.0, nmax / 8.0)

    best_err = torch.full((w_blk.shape[0],), float("inf"), device=w_blk.device, dtype=torch.float32)
    best_s = torch.full((w_blk.shape[0],), 1e-7, device=w_blk.device, dtype=torch.float16)
    h_w = h_diag_blk[None, :]  # [1, G]

    for c in clip_ratios:
        s_h = (base_s * c).clamp(1e-7, 65504.0).to(torch.float16)
        s_f = s_h.to(torch.float32)[:, None]
        q = torch.round(w_blk / s_f).clamp(-8.0, 7.0)
        diff = w_blk - q * s_f
        err = (diff * diff * h_w).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_h, best_s)
    return best_s


@torch.no_grad()
def hadamard_gptq_quantize(
    residual: torch.Tensor,
    h_mat: torch.Tensor,
    h_rot_diag: torch.Tensor,
    hinv: torch.Tensor,
    group_size: int,
    clip_ratios: Tuple[float, ...],
    group_perm: Optional[torch.Tensor] = None,
    group_inv_perm: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs exact block-wise GPTQ in the Walsh-Hadamard rotated domain (blocksize = group_size).
    Returns:
      q_weight_u8: [N, K//2] uint8 packed signed INT4 (in original un-permuted group order)
      w_scale_f16: [N, K//G] float16 scales (in original un-permuted group order)
      Q_orig_f32:  [N, K] float32 dequantized residual in unrotated smoothed-weight space
    """
    n, k = residual.shape
    ng = k // group_size

    # Rotate residual into Hadamard space
    w_rot = apply_hadamard_cols(residual, h_mat).clone()  # [N, K]
    if group_perm is not None:
        w_rot = w_rot.reshape(n, ng, group_size)[:, group_perm, :].reshape(n, k).contiguous()

    q_all = torch.empty((n, k), device=residual.device, dtype=torch.int32)
    dq_all = torch.empty((n, k), device=residual.device, dtype=torch.float32)
    scales_all = torch.empty((n, ng), device=residual.device, dtype=torch.float16)

    for g in range(ng):
        c0 = g * group_size
        c1 = c0 + group_size
        w_blk = w_rot[:, c0:c1].clone()  # [N, G]
        hinv_blk = hinv[c0:c1, c0:c1]    # [G, G] upper triangular
        h_diag_blk = h_rot_diag[c0:c1]

        # Optimal per-row FP16 scale for this group (using current compensated block!)
        s_h = find_optimal_group_scale(w_blk, h_diag_blk, clip_ratios)
        scales_all[:, g] = s_h
        s_f = s_h.to(torch.float32)
        inv_s = 1.0 / s_f

        err_blk = torch.empty_like(w_blk)
        q_blk = torch.empty((n, group_size), device=residual.device, dtype=torch.int32)
        dq_blk = torch.empty_like(w_blk)

        # Exact column-by-column GPTQ error compensation inside the group
        for j in range(group_size):
            w_col = w_blk[:, j]
            q_col = torch.round(w_col * inv_s).clamp(-8.0, 7.0)
            dq_col = q_col * s_f
            q_blk[:, j] = q_col.to(torch.int32)
            dq_blk[:, j] = dq_col
            err_j = (w_col - dq_col) / hinv_blk[j, j]
            err_blk[:, j] = err_j
            if j + 1 < group_size:
                w_blk[:, j + 1:].addr_(err_j, hinv_blk[j, j + 1:], alpha=-1.0)

        q_all[:, c0:c1] = q_blk
        dq_all[:, c0:c1] = dq_blk

        # Lazy batch update to all remaining groups (single cuBLAS GEMM!)
        if c1 < k:
            w_rot[:, c1:].addmm_(err_blk, hinv[c0:c1, c1:], beta=1.0, alpha=-1.0)

    if group_inv_perm is not None:
        q_all = q_all.reshape(n, ng, group_size)[:, group_inv_perm, :].reshape(n, k)
        dq_all = dq_all.reshape(n, ng, group_size)[:, group_inv_perm, :].reshape(n, k)
        scales_all = scales_all[:, group_inv_perm].contiguous()

    q_weight_u8 = pack_int4_signed(q_all)
    Q_orig_f32 = apply_hadamard_cols(dq_all, h_mat)  # Inverse H_G (H_G^T = H_G)
    return q_weight_u8, scales_all, Q_orig_f32


@torch.no_grad()
def fast_rtn_baseline_err(
    w_s: torch.Tensor,
    L: torch.Tensor,
    h_mat: torch.Tensor,
    rank: int,
    group_size: int,
    clip_w: float = 0.90,
) -> float:
    """Computes exact Hessian-weighted rel error of standard unweighted SVD + RTN (clip_w=0.90) baseline."""
    n, k = w_s.shape
    eye = torch.eye(k, device=w_s.device, dtype=torch.float32)
    _, _, L1, L2 = hessian_weighted_svd_bf16(w_s, eye, rank=rank, niter=4, oversample=16, seed=0)
    res_rot = apply_hadamard_cols(w_s - L1 @ L2, h_mat)
    ng = k // group_size
    r3 = res_rot.reshape(n, ng, group_size)
    pmax = r3.clamp_min(0.0).max(dim=2).values
    nmax = (-r3).clamp_min(0.0).max(dim=2).values
    s_h = (torch.maximum(pmax / 7.0, nmax / 8.0) * clip_w).clamp(1e-7, 65504.0).to(torch.float16)
    s_f = s_h.to(torch.float32).unsqueeze(2)
    dq_rot = (torch.round(r3 / s_f).clamp(-8.0, 7.0) * s_f).reshape(n, k)
    w_hat = apply_hadamard_cols(dq_rot, h_mat) + L1 @ L2
    return float(((w_s - w_hat) @ L).norm().item() / (w_s @ L).norm().clamp_min(1e-12).item())


@torch.no_grad()
def calibrate_one_layer(
    w: torch.Tensor,
    x_rms_bf16: torch.Tensor,
    H: torch.Tensor,
    rank: int,
    group_size: int,
    damping: float,
    outer_iters: int,
    clip_ratios: Tuple[float, ...],
    group_actorder: bool,
    compute_baseline: bool = True,
) -> Tuple[dict, dict]:
    device = w.device
    n, k = w.shape
    h_mat = get_walsh_hadamard(group_size, device)

    # 1. RMS SmoothQuant (exact runtime BF16 smooth_scale formula)
    w_rms = torch.sqrt((w.to(torch.float64) * w.to(torch.float64)).mean(dim=0)).to(torch.float32).clamp_min(1e-5)
    x_rms = x_rms_bf16.to(device=device, dtype=torch.float32).clamp_min(1e-5)
    smooth_bf16 = (torch.sqrt(x_rms) / torch.sqrt(w_rms)).clamp(1e-3, 1e3).to(torch.bfloat16)
    smooth_f32 = smooth_bf16.to(torch.float32)

    w_s = w * smooth_f32[None, :]
    inv_s = 1.0 / smooth_f32
    H_s = (H * inv_s[:, None]) * inv_s[None, :]
    H_s = 0.5 * (H_s + H_s.T)

    # 2. Cholesky square-root of damped H_s
    L, used_damp = safe_cholesky(H_s, base_damping=damping)
    ref_norm = float((w_s @ L).norm().clamp_min(1e-12).item())

    # Optional baseline unweighted SVD + RTN error for apples-to-apples layer table
    base_err = fast_rtn_baseline_err(w_s, L, h_mat, rank, group_size) if compute_baseline else -1.0

    # 3. Hadamard-domain Hessian H_rot = H_G^T H_d H_G (using same damped H_d = L @ L^T!)
    H_d = L @ L.T
    H_rot = apply_hadamard_hessian(H_d, h_mat)

    # Optional group-level ActOrder (permute whole G-col blocks by descending group Hessian trace)
    ng = k // group_size
    group_perm = None
    group_inv_perm = None
    if group_actorder:
        grp_energy = torch.diagonal(H_rot).reshape(ng, group_size).sum(dim=1)
        group_perm = torch.argsort(grp_energy, descending=True)
        group_inv_perm = torch.argsort(group_perm)
        col_perm = (group_perm[:, None] * group_size + torch.arange(group_size, device=device)[None, :]).reshape(-1)
        H_rot_use = H_rot.index_select(0, col_perm).index_select(1, col_perm).contiguous()
    else:
        H_rot_use = H_rot

    L_rot, _ = safe_cholesky(H_rot_use, base_damping=1e-6)
    H_rot_inv = torch.cholesky_inverse(L_rot)
    H_rot_inv = 0.5 * (H_rot_inv + H_rot_inv.T)
    Hinv, info = torch.linalg.cholesky_ex(H_rot_inv, upper=True)
    if int(info.item()) != 0:
        # Tiny ridge on inverse if near-singular
        diag_inv = torch.diagonal(H_rot_inv).clamp_min(0.0).mean().item()
        H_rot_inv.diagonal().add_(1e-6 * max(diag_inv, 1.0))
        Hinv = torch.linalg.cholesky(H_rot_inv, upper=True)
    h_rot_diag = torch.diagonal(H_rot_use).clamp_min(1e-12)

    # 4. Coupled Alternating Full-Hessian HSVD + Hadamard-Domain GPTQ
    iter_errs: List[float] = []
    best_err = float("inf")
    best_pack = None

    L1_bf16, L2_bf16, L1_f32, L2_f32 = hessian_weighted_svd_bf16(w_s, L, rank=rank, niter=6, oversample=32, seed=0)

    for it in range(outer_iters):
        res = w_s - L1_f32 @ L2_f32
        qw_u8, ws_f16, Q_orig = hadamard_gptq_quantize(
            res, h_mat, h_rot_diag, Hinv, group_size, clip_ratios, group_perm, group_inv_perm
        )
        # Refit BF16 low-rank branch on the exact total residual W_s - Q_orig under full Hessian L!
        L1_bf16, L2_bf16, L1_f32, L2_f32 = hessian_weighted_svd_bf16(
            w_s - Q_orig, L, rank=rank, niter=6, oversample=32, seed=it + 1
        )
        total_err = float(((w_s - Q_orig - L1_f32 @ L2_f32) @ L).norm().item() / ref_norm)
        iter_errs.append(total_err)
        if total_err < best_err:
            best_err = total_err
            best_pack = (qw_u8, ws_f16, L1_bf16, L2_bf16, smooth_bf16)

    qw_u8, ws_f16, L1_bf16, L2_bf16, smooth_bf16 = best_pack
    tensors = {
        "q_weight": qw_u8,
        "w_scale": ws_f16,
        "lora_up": L1_bf16,
        "lora_down": L2_bf16,
        "smooth_scale": smooth_bf16,
    }
    stats = {
        "baseline_rtn_rel_err": base_err,
        "iter_rel_errs": iter_errs,
        "final_rel_err": best_err,
        "reduction_pct": (1.0 - best_err / base_err) * 100.0 if base_err > 0 else 0.0,
        "damping_used": used_damp,
    }
    return tensors, stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Full-Hessian Coupled HSVDQuant + Hadamard-GPTQ Calibrator")
    ap.add_argument("--checkpoint", required=True, help="Base MiniMax-H3 .safetensors checkpoint")
    ap.add_argument("--lora", action="append", default=[], help="Optional LoRA to fold: path:strength (repeatable)")
    ap.add_argument("--act-scales", required=True, help="h3-act-scales-diverse-v2.safetensors")
    ap.add_argument("--hessians", required=True, help="Directory with manifest.json + block_XX.bin")
    ap.add_argument("--output", required=True, help="Output W4A4 .safetensors path")
    ap.add_argument("--metrics-out", required=True, help="Output JSON metrics report path")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=256)
    ap.add_argument("--damping", type=float, default=0.01)
    ap.add_argument("--outer-iters", type=int, default=2)
    ap.add_argument("--group-actorder", action="store_true", help="Order G-col groups by descending Hessian trace")
    ap.add_argument("--blocks", default="", help="Optional comma-separated block indices for fast ablation (e.g. 0,10,25,49)")
    ap.add_argument("--no-write", action="store_true", help="Skip writing .safetensors (for fast ablations)")
    ap.add_argument("--rescale-hessian", action="store_true", help="Rescale H diagonally so sqrt(diag(H)) matches --act-scales (for folded LoRAs)")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    hess_dir = Path(args.hessians)
    with open(hess_dir / "manifest.json") as f:
        h_man = json.load(f)
    h_by_name = {e["name"]: e for e in h_man["layers"]}

    sel_blocks = set(int(x) for x in args.blocks.split(",") if x.strip()) if args.blocks else set(range(50))
    kinds = [("attn.qkv_proj", 21504, 5376), ("attn.out_proj", 5376, 7168),
             ("mlp.fc1", 28672, 5376), ("mlp.fc2", 5376, 14336)]
    layer_specs = []
    for b in sorted(sel_blocks):
        for suf, n, k in kinds:
            layer_specs.append((f"blocks.{b}.{suf}", n, k))

    clip_ratios = (0.76, 0.80, 0.84, 0.87, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00)

    lora_handles = []
    for spec in args.lora:
        p, s = spec.rsplit(":", 1)
        lf = safe_open(p, framework="pt", device="cpu")
        lkeys = set(lf.keys())
        lprefix = "diffusion_model." if any(k.startswith("diffusion_model.") for k in lkeys) else ""
        matched = sum(1 for k in lkeys if k.endswith(".lora_A.weight") and k.startswith(lprefix + "blocks."))
        assert matched > 0, f"LoRA {p} matched 0 DiT block keys (prefix='{lprefix}')"
        print(f"[lora] loaded {Path(p).name} strength={float(s)} prefix='{lprefix}' matched_linears={matched}", flush=True)
        lora_handles.append((lf, float(s), lkeys, lprefix))

    ckpt_f = safe_open(args.checkpoint, framework="pt", device="cpu")
    ckpt_keys = set(ckpt_f.keys())
    key_prefix = "model.diffusion_model." if "model.diffusion_model.blocks.0.attn.qkv_proj.weight" in ckpt_keys else ""
    act_f = safe_open(args.act_scales, framework="pt", device="cpu")

    writer = None
    if not args.no_write:
        writer = StreamingW4A4Writer(
            Path(args.output),
            layer_specs,
            rank=args.rank,
            group_size=args.group_size,
            extra_meta={
                "calibrator": "full_hessian_coupled_hsvd_hadamard_gptq_v1",
                "damping": str(args.damping),
                "outer_iters": str(args.outer_iters),
                "group_actorder": str(args.group_actorder),
                "calib_clips": str(h_man.get("clips", 0)),
            },
        )

    t0 = time.time()
    all_stats = {}
    base_errs, final_errs = [], []
    by_kind = {suf: {"base": [], "final": []} for suf, _, _ in kinds}

    for idx, (prefix, n, k) in enumerate(layer_specs, 1):
        lt0 = time.time()
        w = load_layer_weight(ckpt_f, prefix, key_prefix, device, lora_handles)
        assert tuple(w.shape) == (n, k), f"Shape mismatch on {prefix}: {w.shape} vs {(n, k)}"
        x_rms = act_f.get_tensor(prefix)
        H = load_hessian_upper_tri(hess_dir, h_by_name[prefix], device)
        if args.rescale_hessian:
            h_rms = torch.sqrt(torch.diagonal(H).clamp_min(1e-10))
            ratio = (x_rms.to(device=device, dtype=torch.float32).clamp_min(1e-5) / h_rms).clamp(0.1, 10.0)
            H = (H * ratio[:, None]) * ratio[None, :]

        tensors, st = calibrate_one_layer(
            w, x_rms, H,
            rank=args.rank,
            group_size=args.group_size,
            damping=args.damping,
            outer_iters=args.outer_iters,
            clip_ratios=clip_ratios,
            group_actorder=args.group_actorder,
            compute_baseline=True,
        )
        if writer is not None:
            writer.write_layer(
                tensors["q_weight"], tensors["w_scale"],
                tensors["lora_up"], tensors["lora_down"], tensors["smooth_scale"],
            )
        del w, H, tensors
        all_stats[prefix] = st
        base_errs.append(st["baseline_rtn_rel_err"])
        final_errs.append(st["final_rel_err"])
        suf = ".".join(prefix.split(".")[2:])
        by_kind[suf]["base"].append(st["baseline_rtn_rel_err"])
        by_kind[suf]["final"].append(st["final_rel_err"])

        if idx % 20 == 0 or idx == len(layer_specs) or len(layer_specs) <= 20:
            print(
                f"[{idx:3d}/{len(layer_specs)}] {prefix:28s} "
                f"base={st['baseline_rtn_rel_err']:.5f} -> gptq={st['final_rel_err']:.5f} "
                f"({st['reduction_pct']:+5.2f}%) [{time.time()-lt0:.2f}s, tot={time.time()-t0:.1f}s]",
                flush=True,
            )

    if writer is not None:
        writer.finish()

    summary = {
        "checkpoint": args.checkpoint,
        "loras": args.lora,
        "act_scales": args.act_scales,
        "rank": args.rank,
        "group_size": args.group_size,
        "damping": args.damping,
        "outer_iters": args.outer_iters,
        "group_actorder": args.group_actorder,
        "num_layers": len(layer_specs),
        "wall_seconds": time.time() - t0,
        "mean_baseline_rtn_rel_err": float(np.mean(base_errs)),
        "mean_final_rel_err": float(np.mean(final_errs)),
        "mean_reduction_pct": float((1.0 - np.mean(final_errs) / np.mean(base_errs)) * 100.0),
        "by_kind": {
            suf: {
                "mean_base": float(np.mean(v["base"])),
                "mean_final": float(np.mean(v["final"])),
                "reduction_pct": float((1.0 - np.mean(v["final"]) / np.mean(v["base"])) * 100.0),
            }
            for suf, v in by_kind.items()
        },
        "layers": all_stats,
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\nDONE ({len(layer_specs)} layers in {summary['wall_seconds']:.1f}s): "
        f"mean Hessian rel_err {summary['mean_baseline_rtn_rel_err']:.5f} -> {summary['mean_final_rel_err']:.5f} "
        f"({summary['mean_reduction_pct']:+.2f}% error reduction!)",
        flush=True,
    )


if __name__ == "__main__":
    main()

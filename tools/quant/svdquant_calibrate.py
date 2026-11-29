"""SVDQuant W4A4 offline calibration, Check-1 SQNR sensitivity sweep, and checkpoint exporter.

Hardware contract (matching S4-00 CUTLASS s4xs4 m16n8k64 spec):
  - Weight residual R (after SmoothQuant + rank-r BF16 SVD + optional block-G Walsh-Hadamard)
    is quantized per-(row, group-G) to signed INT4 ([-7, +7] or [-8, +7]) with FP16 scales.
  - Activations X_smooth are dynamically quantized per-(row, group-G) to signed INT4 with FP16 scales.
  - Low-rank BF16 branch (L_down [r, K], L_up [N, r]) absorbs outlier singular directions.
  - Packed weight layout: uint8 [N, K // 2], low nibble = even col (2c), high nibble = odd col (2c+1),
    two's complement signed 4-bit (exact s4xs4 hardware nibble layout for S5-05).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

_MODELS_DIR = os.environ.get("H3_MODELS") or os.path.expanduser("~/ComfyUI/models")
BASE_MODEL_DEFAULT = os.path.join(_MODELS_DIR, "diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors")
PIKA_LORA_DEFAULT = os.path.join(_MODELS_DIR, "loras/pika_h3_flex_ref2va_v1_bf16.safetensors")
REALISM_LORA_DEFAULT = os.path.join(_MODELS_DIR, "loras/MMH3-RealismSlider-V1.safetensors")

LAYER_SUFFIXES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
NUM_BLOCKS = 50

_WALSH_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def all_layer_names() -> List[str]:
    return [f"blocks.{b}.{s}" for b in range(NUM_BLOCKS) for s in LAYER_SUFFIXES]


def build_walsh_hadamard(size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized symmetric Sylvester Walsh-Hadamard matrix H_size (H @ H = I).

    [Agent] Uses H_2^{⊗k} / sqrt(size) so both G=64 and G=128 are supported with identical
    XOR-butterfly register structure in CUDA (6 or 7 __shfl_xor_sync stages).
    """
    key = (size, str(device), dtype)
    if key in _WALSH_CACHE:
        return _WALSH_CACHE[key]
    if size < 2 or (size & (size - 1)) != 0:
        raise ValueError(f"Walsh-Hadamard size must be power of 2, got {size}")
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    h = h2
    cur = 2
    while cur < size:
        h = torch.kron(h, h2)
        cur *= 2
    h = (h / math.sqrt(size)).to(dtype=dtype)
    _WALSH_CACHE[key] = h
    return h


def rotate_blocks(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply block-diagonal normalized Walsh-Hadamard rotation along last dim (symmetric: H == H^T)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Dim {k} not divisible by group_size {group_size}")
    h = build_walsh_hadamard(group_size, x.device, x.dtype)
    y = torch.matmul(x.reshape(-1, k // group_size, group_size), h)
    return y.reshape(orig_shape)


def quantize_int4_group(
    x: torch.Tensor,
    group_size: int,
    symmetric_7: bool = True,
    clip_ratio: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] per-(row, group_size) to signed INT4 codes (stored in int8) + FP16 scales.

    [Agent] Scale is rounded to FP16 BEFORE dividing (clamped <= 65504 to prevent Inf on extreme
    post-SwiGLU outliers) so offline and online quantization match CUTLASS s4xs4 group scales.
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    xg = x.float().reshape(-1, k // group_size, group_size)
    if symmetric_7:
        absmax = xg.abs().amax(dim=-1)
        scale = (absmax * clip_ratio / 7.0).clamp(min=1e-7, max=65504.0).to(torch.float16)
        q = (xg / scale.float().unsqueeze(-1)).round().clamp(-7.0, 7.0).to(torch.int8)
    else:
        pos_max = xg.amax(dim=-1).clamp(min=0.0)
        neg_max = (-xg.amin(dim=-1)).clamp(min=0.0)
        scale = (torch.maximum(pos_max / 7.0, neg_max / 8.0) * clip_ratio).clamp(min=1e-7, max=65504.0).to(torch.float16)
        q = (xg / scale.float().unsqueeze(-1)).round().clamp(-8.0, 7.0).to(torch.int8)
    q = q.reshape(orig_shape)
    scale = scale.reshape(*orig_shape[:-1], k // group_size)
    return q, scale


def dequantize_int4_group(q: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantize int8 codes [..., K] and FP16 scales [..., K // G] to FP32."""
    orig_shape = q.shape
    k = orig_shape[-1]
    qg = q.float().reshape(-1, k // group_size, group_size)
    sg = scale.float().reshape(-1, k // group_size, 1)
    return (qg * sg).reshape(orig_shape)


def pack_int4(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 codes (stored in int8, [-8, 7]) [..., K] -> uint8 [..., K // 2]."""
    assert q_int8.dtype == torch.int8
    k = q_int8.shape[-1]
    assert k % 2 == 0
    low = q_int8[..., 0::2].to(torch.uint8) & 0x0F
    high = (q_int8[..., 1::2].to(torch.uint8) & 0x0F) << 4
    return (low | high).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [..., K // 2] -> signed INT4 codes in int8 [-8, 7] [..., K]."""
    assert packed.dtype == torch.uint8
    low_u = (packed & 0x0F).to(torch.int8)
    high_u = ((packed >> 4) & 0x0F).to(torch.int8)
    # Two's complement sign extension from 4 bits: values >= 8 map to val - 16
    low = torch.where(low_u >= 8, low_u - 16, low_u)
    high = torch.where(high_u >= 8, high_u - 16, high_u)
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.int8, device=packed.device)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return out


class FoldedWeightLoader:
    """Loads ConvRot-256 INT8 base weights and folds Pika (1.0) + RealismSlider (1.5) with exact ComfyUI BF16 rounding."""

    def __init__(
        self,
        base_path: str = BASE_MODEL_DEFAULT,
        loras: Optional[List[Tuple[str, float]]] = None,
    ):
        self.base_path = base_path
        self.loras = loras if loras is not None else [
            (PIKA_LORA_DEFAULT, 1.0),
            (REALISM_LORA_DEFAULT, 1.5),
        ]
        self._base = safe_open(self.base_path, framework="pt", device="cpu")
        self._lora_files = [(safe_open(p, framework="pt", device="cpu"), s) for p, s in self.loras]
        self._lora_keys = [set(f.keys()) for f, _ in self._lora_files]

    def load_weight(self, layer_name: str, device: torch.device) -> torch.Tensor:
        """Return folded FP32 weight [N, K] on `device`."""
        q = self._base.get_tensor(f"model.diffusion_model.{layer_name}.weight").to(device)
        s = self._base.get_tensor(f"model.diffusion_model.{layer_name}.weight_scale").to(device)
        w = dequantize_int8_convrot_weight(q, s, 256).to(torch.bfloat16)

        for (lf, strength), keys in zip(self._lora_files, self._lora_keys):
            ka = f"diffusion_model.{layer_name}.lora_A.weight"
            kb = f"diffusion_model.{layer_name}.lora_B.weight"
            if ka not in keys or kb not in keys:
                continue
            la = lf.get_tensor(ka).to(device)
            lb = lf.get_tensor(kb).to(device)
            alpha_key = f"diffusion_model.{layer_name}.alpha"
            scale = strength * (float(lf.get_tensor(alpha_key).item()) / la.shape[0] if alpha_key in keys else 1.0)
            # [Agent] Exact ComfyUI / native fold.cu BF16 patch rounding:
            # round_bf16(round_bf16(W) + round_bf16(scale * round_bf16(B @ A)))
            delta = torch.mm(lb.float(), la.float()).to(torch.bfloat16)
            scaled = (delta.float() * scale).to(torch.bfloat16)
            w = (w + scaled).to(torch.bfloat16)
        return w.float()


def svdquant_calibrate_layer(
    w: torch.Tensor,
    act_stat: Optional[torch.Tensor],
    rank: int,
    group_size: int,
    smooth_alpha: float = 0.5,
    use_hadamard: bool = True,
    symmetric_7: bool = True,
    smooth_stat: str = "absmax",
    clip_w: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Calibrate one linear weight W [N, K] via SmoothQuant + truncated SVD + optional Hadamard + group INT4."""
    device = w.device
    n, k = w.shape

    # Step A: SmoothQuant migration (RMS-based avoids single-token outlier distortion on post-SwiGLU fc2)
    if smooth_alpha > 0.0 and act_stat is not None:
        x_stat = act_stat.to(device=device, dtype=torch.float32).clamp(min=1e-5)
        if smooth_stat == "rms":
            w_stat = w.pow(2).mean(dim=0).sqrt().clamp(min=1e-5)
        else:
            w_stat = w.abs().amax(dim=0).clamp(min=1e-5)
        smooth = (x_stat.pow(smooth_alpha) / w_stat.pow(1.0 - smooth_alpha)).clamp(1e-3, 1e3)
        smooth_bf16 = smooth.to(torch.bfloat16)
        w_smooth = w * smooth_bf16.float().unsqueeze(0)
    else:
        smooth_bf16 = torch.ones(k, dtype=torch.bfloat16, device=device)
        w_smooth = w

    # Step B: Low-rank BF16 SVD branch absorbing migrated outlier directions
    if rank > 0:
        q_oversample = min(rank + 16, min(n, k))
        u, sv, v = torch.svd_lowrank(w_smooth, q=q_oversample, niter=4)
        u_r = u[:, :rank]
        sv_r = sv[:rank].clamp(min=0.0)
        v_r = v[:, :rank]
        sqrt_sv = sv_r.sqrt()
        lora_up = (u_r * sqrt_sv.unsqueeze(0)).to(torch.bfloat16)     # [N, r]
        lora_down = (v_r.T * sqrt_sv.unsqueeze(1)).to(torch.bfloat16) # [r, K]
        # [Agent] Subtract actual BF16 low-rank product so BF16 rounding residual goes into R.
        residual = w_smooth - torch.mm(lora_up.float(), lora_down.float())
    else:
        lora_up = torch.empty((n, 0), dtype=torch.bfloat16, device=device)
        lora_down = torch.empty((0, k), dtype=torch.bfloat16, device=device)
        residual = w_smooth

    # Step C: Optional block-G Walsh-Hadamard rotation on residual
    r_target = rotate_blocks(residual, group_size) if use_hadamard else residual

    # Step D: Group-G signed INT4 quantization with FP16 scale
    q_int8, w_scale = quantize_int4_group(r_target, group_size, symmetric_7=symmetric_7, clip_ratio=clip_w)
    q_packed = pack_int4(q_int8)

    return {
        "q_weight": q_packed,
        "w_scale": w_scale,
        "smooth_scale": smooth_bf16,
        "lora_down": lora_down,
        "lora_up": lora_up,
    }


def fake_quant_w4a4_linear(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    w_scale: torch.Tensor,
    smooth_scale: torch.Tensor,
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    group_size: int,
    use_hadamard: bool = True,
    symmetric_7: bool = True,
    chunk_m: int = 4096,
) -> torch.Tensor:
    """Hardware-faithful fake-quant W4A4 + BF16 SVDQuant linear: Y = q4(X~)@q4(R)^T + (X~@L_down^T)@L_up^T.

    [Agent] Chunks along M (4096 rows) and computes dequantized GEMM in FP32 (TF32 on Ampere/Ada)
    so peak scratch stays < 0.7 GB even at 0.92 MP and FP16 scales never overflow/underflow.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    x2d = x.reshape(-1, orig_shape[-1])
    m, k = x2d.shape
    n = q_weight.shape[0]

    qw_int8 = unpack_int4(q_weight)
    w_deq = dequantize_int4_group(qw_int8, w_scale, group_size)  # [N, K] FP32
    inv_smooth = (1.0 / smooth_scale.float()).unsqueeze(0)        # [1, K] FP32
    has_lora = lora_down.shape[0] > 0

    out = torch.empty((m, n), dtype=orig_dtype, device=x.device)
    for m0 in range(0, m, chunk_m):
        m1 = min(m0 + chunk_m, m)
        xs = x2d[m0:m1].float() * inv_smooth

        xr = rotate_blocks(xs, group_size) if use_hadamard else xs
        qx, sx = quantize_int4_group(xr, group_size, symmetric_7=symmetric_7)
        x_deq = dequantize_int4_group(qx, sx, group_size)

        yq = F.linear(x_deq, w_deq)
        if has_lora:
            # BF16 low-rank branch matching CUDA kernel
            xs_bf16 = xs.to(torch.bfloat16)
            yl = F.linear(F.linear(xs_bf16, lora_down), lora_up).float()
            yq = yq + yl
        out[m0:m1] = yq.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], n)


def sqnr_and_rel_l2(y_ref: torch.Tensor, y_hat: torch.Tensor) -> Tuple[float, float]:
    diff = (y_ref.float() - y_hat.float())
    ref_norm2 = y_ref.float().pow(2).sum().item()
    err_norm2 = diff.pow(2).sum().item()
    rel_l2 = math.sqrt(err_norm2 / max(ref_norm2, 1e-24))
    sqnr_db = 10.0 * math.log10(max(ref_norm2, 1e-24) / max(err_norm2, 1e-24))
    return sqnr_db, rel_l2


def run_selftest(device: torch.device) -> None:
    """Verify pack/unpack, Walsh-Hadamard orthogonality, ConvRot+LoRA fold, and exact group-dot oracle."""
    print("=== Running S5-01 calibration selftest ===")
    torch.manual_seed(0)

    # 1. Pack / unpack round-trip across full signed INT4 range [-8, 7]
    q_orig = torch.randint(-8, 8, (17, 128), dtype=torch.int8, device=device)
    q_rt = unpack_int4(pack_int4(q_orig))
    assert torch.equal(q_orig, q_rt), "pack_int4/unpack_int4 round-trip failed!"
    print("[PASS] pack_int4 / unpack_int4 exact round-trip [-8, 7]")

    # 2. Walsh-Hadamard orthogonality for G=64 and G=128
    for g in (64, 128):
        h = build_walsh_hadamard(g, device, torch.float32)
        eye_err = (h @ h.T - torch.eye(g, device=device)).abs().max().item()
        sym_err = (h - h.T).abs().max().item()
        assert eye_err < 1e-5 and sym_err == 0.0, f"Hadamard G={g} failed: eye={eye_err} sym={sym_err}"
    print("[PASS] Walsh-Hadamard G=64 & G=128 orthogonal + symmetric")

    # 3. Hardware s4xs4 group-dot FP64 oracle vs fake_quant_w4a4_linear
    x = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
    w = torch.randn(64, 256, device=device, dtype=torch.float32)
    act_max = x.float().abs().amax(dim=0)
    cal = svdquant_calibrate_layer(w, act_max, rank=32, group_size=64, smooth_alpha=0.5, use_hadamard=True, symmetric_7=True)
    y_fq = fake_quant_w4a4_linear(
        x, cal["q_weight"], cal["w_scale"], cal["smooth_scale"], cal["lora_down"], cal["lora_up"],
        group_size=64, use_hadamard=True, symmetric_7=True,
    )
    # Explicit FP64 group integer dot product oracle
    xs = x.float() / cal["smooth_scale"].float().unsqueeze(0)
    xr = rotate_blocks(xs, 64)
    qx, sx = quantize_int4_group(xr, 64, symmetric_7=True)
    qw = unpack_int4(cal["q_weight"])
    # Sum over groups of (sx * sw * int32_dot(qx_g, qw_g))
    qx_g = qx.to(torch.int32).reshape(32, 4, 64)
    qw_g = qw.to(torch.int32).reshape(64, 4, 64)
    dot_g = torch.einsum("mgk,ngk->mng", qx_g.double(), qw_g.double())
    y_q_oracle = (dot_g * sx.double().unsqueeze(1) * cal["w_scale"].double().unsqueeze(0)).sum(dim=-1)
    y_lora_oracle = F.linear(F.linear(xs.to(torch.bfloat16), cal["lora_down"]), cal["lora_up"]).double()
    y_oracle = (y_q_oracle + y_lora_oracle).to(torch.bfloat16)
    rel_oracle = ((y_fq.float() - y_oracle.float()).norm() / y_oracle.float().norm()).item()
    assert rel_oracle < 1e-3, f"Oracle mismatch: rel_l2={rel_oracle}"
    print(f"[PASS] fake_quant_w4a4_linear vs FP64 group-int32-dot oracle: rel_l2={rel_oracle:.6e}")

    # 4. Outlier absorption test: inject 100x channel outlier in X and verify SVDQuant crushes naive W4A4 error
    x_out = torch.randn(64, 512, device=device, dtype=torch.bfloat16)
    x_out[:, :4] *= 100.0
    w_out = torch.randn(256, 512, device=device, dtype=torch.float32) * 0.05
    y_ref = F.linear(x_out.float(), w_out)
    cal_naive = svdquant_calibrate_layer(w_out, None, rank=0, group_size=64, smooth_alpha=0.0, use_hadamard=False)
    y_naive = fake_quant_w4a4_linear(x_out, cal_naive["q_weight"], cal_naive["w_scale"], cal_naive["smooth_scale"], cal_naive["lora_down"], cal_naive["lora_up"], group_size=64, use_hadamard=False)
    cal_svd = svdquant_calibrate_layer(w_out, x_out.float().abs().amax(dim=0), rank=32, group_size=64, smooth_alpha=0.5, use_hadamard=True)
    y_svd = fake_quant_w4a4_linear(x_out, cal_svd["q_weight"], cal_svd["w_scale"], cal_svd["smooth_scale"], cal_svd["lora_down"], cal_svd["lora_up"], group_size=64, use_hadamard=True)
    sq_naive, _ = sqnr_and_rel_l2(y_ref, y_naive)
    sq_svd, _ = sqnr_and_rel_l2(y_ref, y_svd)
    assert sq_svd > sq_naive + 8.0, f"SVDQuant failed outlier test: naive={sq_naive:.2f}dB svd={sq_svd:.2f}dB"
    print(f"[PASS] 100x outlier test: naive={sq_naive:.2f} dB -> SVDQuant={sq_svd:.2f} dB (+{sq_svd - sq_naive:.2f} dB)")


def run_sweep(args: argparse.Namespace) -> None:
    """Check 1: Per-block SQNR & sensitivity sweep across all 200 linears on real calibration activations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    stats = torch.load(args.act_stats, map_location="cpu", weights_only=False)
    loader = FoldedWeightLoader(args.base_model, [(args.pika_lora, 1.0), (args.realism_lora, 1.5)])

    configs = [
        ("naive_g64",         dict(rank=0,  group_size=64,  smooth_alpha=0.0, use_hadamard=False, symmetric_7=True)),
        ("naive_g128",        dict(rank=0,  group_size=128, smooth_alpha=0.0, use_hadamard=False, symmetric_7=True)),
        ("smooth_had_g64",    dict(rank=0,  group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("smooth_had_g128",   dict(rank=0,  group_size=128, smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("svd_r32_g64_nohad", dict(rank=32, group_size=64,  smooth_alpha=0.5, use_hadamard=False, symmetric_7=True)),
        ("svd_r32_g64_had",   dict(rank=32, group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("svd_r32_g128_had",  dict(rank=32, group_size=128, smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("svd_r64_g64_nohad", dict(rank=64, group_size=64,  smooth_alpha=0.5, use_hadamard=False, symmetric_7=True)),
        ("svd_r64_g64_had",   dict(rank=64, group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("svd_r64_g128_had",  dict(rank=64, group_size=128, smooth_alpha=0.5, use_hadamard=True,  symmetric_7=True)),
        ("svd_r64_g64_had_s8",dict(rank=64, group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=False, smooth_stat="absmax", clip_w=1.0)),
        ("svd_r32_opt_g64",   dict(rank=32, group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=False, smooth_stat="rms",    clip_w=0.90)),
        ("svd_r64_opt_g64",   dict(rank=64, group_size=64,  smooth_alpha=0.5, use_hadamard=True,  symmetric_7=False, smooth_stat="rms",    clip_w=0.90)),
        ("svd_r64_opt_g128",  dict(rank=64, group_size=128, smooth_alpha=0.5, use_hadamard=True,  symmetric_7=False, smooth_stat="rms",    clip_w=0.90)),
    ]

    layers = all_layer_names()
    if args.max_layers > 0:
        layers = layers[:args.max_layers]

    results: Dict[str, Dict[str, Dict[str, float]]] = {name: {} for name, _ in configs}
    t0 = time.time()

    with torch.no_grad():
        for idx, layer in enumerate(layers):
            w = loader.load_weight(layer, device)
            entry = stats["layers"][layer]
            act_absmax = entry["absmax"].to(device=device, dtype=torch.float32)
            x_sample = entry["samples"].to(device=device, dtype=torch.bfloat16)  # [S, K]
            y_ref = F.linear(x_sample.float(), w)

            # Precompute SVDs for absmax-smooth and rms-smooth
            act_rms = entry["rms"].to(device=device, dtype=torch.float32).clamp(min=1e-5)
            w_max = w.abs().amax(dim=0).clamp(min=1e-5)
            w_rms = w.pow(2).mean(dim=0).sqrt().clamp(min=1e-5)
            svd_cache = {}
            for st_key, x_s, w_s in (("absmax", act_absmax.clamp(min=1e-5), w_max), ("rms", act_rms, w_rms)):
                sm_b = (x_s.pow(0.5) / w_s.pow(0.5)).clamp(1e-3, 1e3).to(torch.bfloat16)
                w_sm = w * sm_b.float().unsqueeze(0)
                uf, svf, vf = torch.svd_lowrank(w_sm, q=80, niter=4)
                svd_cache[st_key] = (sm_b, w_sm, uf, svf.clamp(min=0.0), vf)

            for cname, cfg in configs:
                r = cfg["rank"]
                g = cfg["group_size"]
                use_had = cfg["use_hadamard"]
                sym7 = cfg["symmetric_7"]
                st_key = cfg.get("smooth_stat", "absmax")
                clip_w = cfg.get("clip_w", 1.0)
                if cfg["smooth_alpha"] == 0.0:
                    sm = torch.ones(w.shape[1], dtype=torch.bfloat16, device=device)
                    res = w
                    l_down = torch.empty((0, w.shape[1]), dtype=torch.bfloat16, device=device)
                    l_up = torch.empty((w.shape[0], 0), dtype=torch.bfloat16, device=device)
                else:
                    sm, w_sm, uf, svf, vf = svd_cache[st_key]
                    if r > 0:
                        sq = svf[:r].sqrt()
                        l_up = (uf[:, :r] * sq.unsqueeze(0)).to(torch.bfloat16)
                        l_down = (vf[:, :r].T * sq.unsqueeze(1)).to(torch.bfloat16)
                        res = w_sm - torch.mm(l_up.float(), l_down.float())
                    else:
                        l_down = torch.empty((0, w.shape[1]), dtype=torch.bfloat16, device=device)
                        l_up = torch.empty((w.shape[0], 0), dtype=torch.bfloat16, device=device)
                        res = w_sm
                r_tgt = rotate_blocks(res, g) if use_had else res
                qw, ws = quantize_int4_group(r_tgt, g, symmetric_7=sym7, clip_ratio=clip_w)
                y_hat = fake_quant_w4a4_linear(
                    x_sample, pack_int4(qw), ws, sm, l_down, l_up,
                    group_size=g, use_hadamard=use_had, symmetric_7=sym7,
                )
                sqnr_db, rel_l2 = sqnr_and_rel_l2(y_ref, y_hat)
                results[cname][layer] = {"sqnr_db": round(sqnr_db, 4), "rel_l2": round(rel_l2, 6)}

            if (idx + 1) % 20 == 0 or idx + 1 == len(layers):
                el = time.time() - t0
                r64_cur = results["svd_r64_g64_had"][layer]["sqnr_db"]
                naive_cur = results["naive_g64"][layer]["sqnr_db"]
                print(f"[{idx+1:3d}/{len(layers)}] {layer:24s} naive_g64={naive_cur:6.2f}dB  svd_r64_g64_had={r64_cur:6.2f}dB  ({el:.1f}s)")

    # Build summary statistics
    summary = {}
    for cname, _ in configs:
        vals = results[cname]
        sqnrs = [v["sqnr_db"] for v in vals.values()]
        rels = [v["rel_l2"] for v in vals.values()]
        worst = sorted(vals.items(), key=lambda kv: kv[1]["sqnr_db"])[:10]
        by_type = {}
        for suf in LAYER_SUFFIXES:
            sub = [v["sqnr_db"] for k, v in vals.items() if k.endswith(suf)]
            by_type[suf] = round(sum(sub) / max(len(sub), 1), 3)
        summary[cname] = {
            "mean_sqnr_db": round(sum(sqnrs) / len(sqnrs), 3),
            "min_sqnr_db": round(min(sqnrs), 3),
            "mean_rel_l2": round(sum(rels) / len(rels), 5),
            "max_rel_l2": round(max(rels), 5),
            "by_type_sqnr_db": by_type,
            "worst_10": [{"layer": k, **v} for k, v in worst],
        }

    out_payload = {"num_layers": len(layers), "summary": summary, "per_layer": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)

    print("\n=== CHECK 1 SUMMARY (ALL 200 LAYERS) ===")
    print(f"{'config':22s} {'mean_dB':>8s} {'min_dB':>8s} {'mean_L2':>8s} {'qkv':>7s} {'out':>7s} {'fc1':>7s} {'fc2':>7s}")
    for cname, _ in configs:
        s = summary[cname]
        bt = s["by_type_sqnr_db"]
        print(f"{cname:22s} {s['mean_sqnr_db']:8.3f} {s['min_sqnr_db']:8.3f} {s['mean_rel_l2']:8.5f} "
              f"{bt['attn.qkv_proj']:7.2f} {bt['attn.out_proj']:7.2f} {bt['mlp.fc1']:7.2f} {bt['mlp.fc2']:7.2f}")


def run_export(args: argparse.Namespace) -> None:
    """Export calibrated W4A4 SVDQuant checkpoint (.safetensors) ready for svdquant_eval.py and S5-05 int4.cu."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load(args.act_stats, map_location="cpu", weights_only=False)
    if args.lora_mode == "mode_a":
        lora_list = []
    elif args.lora_mode == "mode_b":
        lora_list = [(args.pika_lora, 1.0)]
    else:
        lora_list = [(args.pika_lora, 1.0), (args.realism_lora, 1.5)]
    loader = FoldedWeightLoader(args.base_model, lora_list)

    tensors: Dict[str, torch.Tensor] = {}
    total_bytes = 0
    t0 = time.time()
    layers = all_layer_names()

    with torch.no_grad():
        for idx, layer in enumerate(layers):
            w = loader.load_weight(layer, device)
            stat_key = "rms" if args.smooth_stat == "rms" else "absmax"
            act_stat = stats["layers"][layer][stat_key].to(device=device, dtype=torch.float32)
            cal = svdquant_calibrate_layer(
                w,
                act_stat,
                rank=args.rank,
                group_size=args.group_size,
                smooth_alpha=args.smooth_alpha,
                use_hadamard=args.hadamard,
                symmetric_7=not args.sym8,
                smooth_stat=args.smooth_stat,
                clip_w=args.clip_w,
            )
            for k, v in cal.items():
                vc = v.cpu().contiguous()
                tensors[f"{layer}.{k}"] = vc
                total_bytes += vc.numel() * vc.element_size()
            if (idx + 1) % 40 == 0 or idx + 1 == len(layers):
                print(f"[export {idx+1:3d}/{len(layers)}] elapsed={time.time()-t0:.1f}s  bytes={total_bytes/1e9:.3f} GB")

    meta = {
        "format": "h3_svdquant_w4a4_v1",
        "rank": str(args.rank),
        "group_size": str(args.group_size),
        "smooth_alpha": str(args.smooth_alpha),
        "smooth_stat": args.smooth_stat,
        "clip_w": str(args.clip_w),
        "hadamard": "walsh" if args.hadamard else "none",
        "symmetric_7": str(not args.sym8),
        "base_model": os.path.basename(args.base_model),
        "lora_mode": args.lora_mode,
        "loras": ",".join(f"{os.path.basename(p)}:{s}" for p, s in lora_list),
        "total_bytes": str(total_bytes),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(tensors, args.out, metadata=meta)
    print(f"Saved calibrated checkpoint: {args.out} ({total_bytes / 1e9:.3f} GB, {len(tensors)} tensors)")



def run_svd_bench(args: argparse.Namespace) -> None:
    """Compare randomized truncated SVD (q=r+16, niter=3/4) vs exact torch.linalg.svd on representative layers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    stats = torch.load(args.act_stats, map_location="cpu", weights_only=False)
    loader = FoldedWeightLoader(args.base_model, [(args.pika_lora, 1.0), (args.realism_lora, 1.5)])
    rep_layers = [
        "blocks.0.attn.qkv_proj",
        "blocks.24.mlp.fc1",
        "blocks.24.mlp.fc2",
        "blocks.33.attn.out_proj",
        "blocks.47.mlp.fc2",
    ]
    rows = []
    with torch.no_grad():
        for lname in rep_layers:
            w = loader.load_weight(lname, device)
            ent = stats["layers"][lname]
            x_s = ent["samples"].to(device=device, dtype=torch.bfloat16)
            x_rms = ent["rms"].to(device=device, dtype=torch.float32).clamp(min=1e-5)
            w_rms = w.pow(2).mean(dim=0).sqrt().clamp(min=1e-5)
            sm = (x_rms.pow(0.5) / w_rms.pow(0.5)).clamp(1e-3, 1e3).to(torch.bfloat16)
            w_sm = w * sm.float().unsqueeze(0)
            y_ref = F.linear(x_s.float(), w)

            # Exact SVD
            torch.cuda.synchronize()
            t0 = time.time()
            ue, sve, vhe = torch.linalg.svd(w_sm, full_matrices=False)
            torch.cuda.synchronize()
            t_exact = (time.time() - t0) * 1000.0
            ve = vhe.T

            rec = {"layer": lname, "shape": list(w.shape), "exact_ms": round(t_exact, 1)}
            for r in (32, 64):
                # Exact top-r
                sq = sve[:r].clamp(min=0.0).sqrt()
                lu_e = (ue[:, :r] * sq.unsqueeze(0)).to(torch.bfloat16)
                ld_e = (ve[:, :r].T * sq.unsqueeze(1)).to(torch.bfloat16)
                res_e = w_sm - torch.mm(lu_e.float(), ld_e.float())
                qwe, wse = quantize_int4_group(rotate_blocks(res_e, 64), 64, symmetric_7=False, clip_ratio=0.90)
                ye = fake_quant_w4a4_linear(x_s, pack_int4(qwe), wse, sm, ld_e, lu_e, 64, True, False)
                sq_exact, _ = sqnr_and_rel_l2(y_ref, ye)
                rec[f"r{r}_exact_db"] = round(sq_exact, 4)

                for niter in (3, 4):
                    torch.cuda.synchronize()
                    t0 = time.time()
                    ur, svr, vr = torch.svd_lowrank(w_sm, q=r + 16, niter=niter)
                    torch.cuda.synchronize()
                    t_rand = (time.time() - t0) * 1000.0
                    sqr = svr[:r].clamp(min=0.0).sqrt()
                    lu_r = (ur[:, :r] * sqr.unsqueeze(0)).to(torch.bfloat16)
                    ld_r = (vr[:, :r].T * sqr.unsqueeze(1)).to(torch.bfloat16)
                    res_r = w_sm - torch.mm(lu_r.float(), ld_r.float())
                    qwr, wsr = quantize_int4_group(rotate_blocks(res_r, 64), 64, symmetric_7=False, clip_ratio=0.90)
                    yr = fake_quant_w4a4_linear(x_s, pack_int4(qwr), wsr, sm, ld_r, lu_r, 64, True, False)
                    sq_rand, _ = sqnr_and_rel_l2(y_ref, yr)
                    rec[f"r{r}_n{niter}_db"] = round(sq_rand, 4)
                    rec[f"r{r}_n{niter}_delta_db"] = round(sq_rand - sq_exact, 4)
                    rec[f"r{r}_n{niter}_ms"] = round(t_rand, 1)
            rows.append(rec)
            print(f"{lname:24s} exact={t_exact:6.0f}ms | r32 exact={rec['r32_exact_db']:.3f} n3={rec['r32_n3_db']:.3f}({rec['r32_n3_delta_db']:+.4f}dB,{rec['r32_n3_ms']:.0f}ms) n4={rec['r32_n4_db']:.3f}({rec['r32_n4_delta_db']:+.4f}dB) | r64 exact={rec['r64_exact_db']:.3f} n3={rec['r64_n3_db']:.3f}({rec['r64_n3_delta_db']:+.4f}dB,{rec['r64_n3_ms']:.0f}ms) n4={rec['r64_n4_db']:.3f}({rec['r64_n4_delta_db']:+.4f}dB)")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"rows": rows}, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["selftest", "sweep", "export", "svd-bench"], required=True)
    ap.add_argument("--act-stats", default="")
    ap.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    ap.add_argument("--pika-lora", default=PIKA_LORA_DEFAULT)
    ap.add_argument("--realism-lora", default=REALISM_LORA_DEFAULT)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--smooth-alpha", type=float, default=0.5)
    ap.add_argument("--hadamard", action="store_true", default=True)
    ap.add_argument("--no-hadamard", dest="hadamard", action="store_false")
    ap.add_argument("--sym8", action="store_true", default=False)
    ap.add_argument("--smooth-stat", choices=["rms", "absmax"], default="rms")
    ap.add_argument("--clip-w", type=float, default=0.90)
    ap.add_argument("--lora-mode", choices=["baked", "mode_a", "mode_b"], default="baked")
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.mode == "selftest":
        run_selftest(torch.device("cpu"))
    elif args.mode == "sweep":
        run_sweep(args)
    elif args.mode == "export":
        run_export(args)
    elif args.mode == "svd-bench":
        run_svd_bench(args)


if __name__ == "__main__":
    main()

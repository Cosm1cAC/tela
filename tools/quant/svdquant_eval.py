"""ComfyUI hook node (LabSVDQuantW4A4) and CLI runner for S5-01 SVDQuant W4A4 quality gate.

Dual-purpose module:
  1. When loaded by ComfyUI via --extra-model-paths-config (custom_nodes -> tools/quant):
     Registers `LabSVDQuantW4A4` which hooks all 200 DiT linear layers (blocks.0..49 x {qkv,out,fc1,fc2})
     for (a) real activation stats collection, (b) W8A8 baseline step-latent capture, or
     (c) hardware-faithful fake-quant W4A4 + SVDQuant evaluation with optional per-layer W8A8 hybrid fallback.
  2. When invoked from CLI:
     Launches a private ComfyUI server, executes Checks 2/3/4 on eval/workflow-api/*.json,
     scores renders with eval/score/{l3,score}.py, and builds 4-row side-by-side contact sheets.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

# Allow sibling import whether loaded as ComfyUI custom node or CLI script
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from svdquant_calibrate import (  # noqa: E402
    fake_quant_w4a4_linear,
)

_REPO_ROOT_DEFAULT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_DATA_DIR_DEFAULT = os.environ.get("H3_DATA") or os.path.expanduser("~/h3-engine-data")
COMFY_DIR = os.environ.get("COMFY_DIR") or os.path.expanduser("~/ComfyUI")
COMFY_PY = os.environ.get("COMFY_PY") or os.path.join(COMFY_DIR, ".venv", "bin", "python")
ARCFACE_ONNX = os.environ.get("ARCFACE_ONNX") or os.path.join(_DATA_DIR_DEFAULT, "S2-04/insightface/w600k_r50.onnx")


def _get_block_linears(blocks) -> List[Tuple[str, torch.nn.Module]]:
    out = []
    for b_idx, blk in enumerate(blocks):
        out.append((f"blocks.{b_idx}.attn.qkv_proj", blk.attn.qkv_proj))
        out.append((f"blocks.{b_idx}.attn.out_proj", blk.attn.out_proj))
        out.append((f"blocks.{b_idx}.mlp.fc1", blk.mlp.fc1))
        out.append((f"blocks.{b_idx}.mlp.fc2", blk.mlp.fc2))
    return out


class LabSVDQuantW4A4:
    """ComfyUI node injecting activation stats collection or exact fake-quant W4A4+SVDQuant into MiniMax-H3 DiT."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": (["off", "collect_stats", "baseline_latents", "w4a4"], {"default": "off"}),
                "calib_path": ("STRING", {"default": ""}),
                "stats_out": ("STRING", {"default": ""}),
                "latent_dir": ("STRING", {"default": ""}),
                "hybrid_w8_layers": ("STRING", {"default": ""}),
                "dyn_loras": ("STRING", {"default": ""}),
                "run_id": ("STRING", {"default": "0"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "lab/quant"

    @classmethod
    def IS_CHANGED(cls, model, mode, calib_path, stats_out, latent_dir, hybrid_w8_layers, dyn_loras, run_id):
        return f"{mode}|{calib_path}|{stats_out}|{latent_dir}|{hybrid_w8_layers}|{dyn_loras}|{run_id}"

    def apply(self, model, mode, calib_path, stats_out, latent_dir, hybrid_w8_layers, dyn_loras, run_id):
        if mode == "off":
            return (model,)

        m = model.clone()
        blocks = m.get_model_object("diffusion_model").blocks
        hybrid_set = {s.strip() for s in hybrid_w8_layers.split(",") if s.strip()}

        # State shared across steps of one sampling call
        state: Dict[str, Any] = {
            "step_counter": 0,
            "stats": {},        # layer -> {"absmax": tensor, "sum_sq": tensor, "count": int, "calls": int, "samples": [tensor]}
            "step_meta": [],
            "calib_sf": None,
            "calib_meta": {},
            "dyn_lora_files": [],
        }

        if mode == "w4a4":
            if not calib_path or not os.path.exists(calib_path):
                raise FileNotFoundError(f"LabSVDQuantW4A4 calib_path not found: {calib_path}")
            sf = safe_open(calib_path, framework="pt", device="cpu")
            meta = sf.metadata() or {}
            state["calib_sf"] = sf
            state["calib_meta"] = {
                "group_size": int(meta.get("group_size", 64)),
                "use_hadamard": meta.get("hadamard", "walsh") == "walsh",
                "symmetric_7": meta.get("symmetric_7", "True") == "True",
                "rank": int(meta.get("rank", 64)),
            }
            if dyn_loras:
                for item in dyn_loras.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    lp, ls = item.rsplit(":", 1)
                    lf = safe_open(lp, framework="pt", device="cpu")
                    state["dyn_lora_files"].append((lf, set(lf.keys()), float(ls)))
            cm_str = state["calib_meta"]
            print(f"[LabSVDQuantW4A4] loaded {calib_path}: {cm_str} hybrid_w8={len(hybrid_set)} dyn_loras={len(state['dyn_lora_files'])}")

        def _flush_stats():
            if not stats_out:
                return
            os.makedirs(os.path.dirname(os.path.abspath(stats_out)), exist_ok=True)
            merged = {"layers": {}, "clips": []}
            if os.path.exists(stats_out):
                merged = torch.load(stats_out, map_location="cpu", weights_only=False)
            for layer_name, rec in state["stats"].items():
                new_samples = torch.cat(rec["samples"], dim=0) if rec["samples"] else torch.empty(0)
                if layer_name in merged["layers"]:
                    prev = merged["layers"][layer_name]
                    prev["absmax"] = torch.maximum(prev["absmax"], rec["absmax"].cpu())
                    prev["sum_sq"] = prev["sum_sq"] + rec["sum_sq"].cpu()
                    prev["count"] = int(prev["count"]) + int(rec["count"])
                    prev["calls"] = int(prev["calls"]) + int(rec["calls"])
                    prev["rms"] = (prev["sum_sq"] / max(prev["count"], 1)).sqrt()
                    if new_samples.numel() > 0:
                        cat = torch.cat([prev["samples"], new_samples], dim=0)
                        # Cap stored calibration rows per layer at 512 evenly strided
                        if cat.shape[0] > 512:
                            idx = torch.linspace(0, cat.shape[0] - 1, 512).long()
                            cat = cat[idx]
                        prev["samples"] = cat
                else:
                    merged["layers"][layer_name] = {
                        "absmax": rec["absmax"].cpu(),
                        "sum_sq": rec["sum_sq"].cpu(),
                        "rms": (rec["sum_sq"].cpu() / max(rec["count"], 1)).sqrt(),
                        "count": int(rec["count"]),
                        "calls": int(rec["calls"]),
                        "samples": new_samples,
                    }
            merged["clips"].append(run_id)
            torch.save(merged, stats_out)
            calls_min = min(v["calls"] for v in state["stats"].values()) if state["stats"] else 0
            print(f"[LabSVDQuantW4A4] flushed stats ({len(state['stats'])} layers, min_calls={calls_min}) -> {stats_out}")

        def wrapper(executor, x, timestep, context, transformer_options, *args, **kwargs):
            step = state["step_counter"]
            sigmas = transformer_options.get("sample_sigmas")
            total_steps = max(len(sigmas) - 1, 1) if sigmas is not None else 6
            state["step_counter"] += 1
            linears = _get_block_linears(blocks)

            handles = []
            saved_forwards = []
            saved_force = []
            t_step0 = time.time()

            try:
                if mode == "collect_stats":
                    def make_hook(lname: str):
                        def pre_hook(_mod, inputs):
                            inp = inputs[0]
                            x2d = inp.detach().reshape(-1, inp.shape[-1])
                            m_rows = x2d.shape[0]
                            xf = x2d.float()
                            amax = xf.abs().amax(dim=0)
                            ssq = xf.pow(2).sum(dim=0)
                            # Sample 32 strided rows per call (caps cleanly across chunked MLP calls)
                            n_take = min(32, m_rows)
                            idx = torch.linspace(0, m_rows - 1, n_take, device=x2d.device).long()
                            samp = x2d.index_select(0, idx).to(dtype=torch.bfloat16, device="cpu")
                            rec = state["stats"].get(lname)
                            if rec is None:
                                state["stats"][lname] = {
                                    "absmax": amax.cpu(),
                                    "sum_sq": ssq.cpu(),
                                    "count": m_rows,
                                    "calls": 1,
                                    "samples": [samp],
                                }
                            else:
                                rec["absmax"] = torch.maximum(rec["absmax"], amax.cpu())
                                rec["sum_sq"] = rec["sum_sq"] + ssq.cpu()
                                rec["count"] += m_rows
                                rec["calls"] += 1
                                rec["samples"].append(samp)
                        return pre_hook

                    for lname, mod in linears:
                        if lname.endswith("mlp.fc2"):
                            saved_force.append((mod, getattr(mod, "comfy_force_forward", None)))
                            mod.comfy_force_forward = True
                        handles.append(mod.register_forward_pre_hook(make_hook(lname)))

                elif mode == "w4a4":
                    sf = state["calib_sf"]
                    cm = state["calib_meta"]
                    g_sz = cm["group_size"]
                    use_had = cm["use_hadamard"]
                    sym7 = cm["symmetric_7"]
                    torch.backends.cuda.matmul.allow_tf32 = True

                    def make_w4a4_fwd(lname: str):
                        def w4a4_fwd(inp: torch.Tensor) -> torch.Tensor:
                            dev = inp.device
                            qw = sf.get_tensor(f"{lname}.q_weight").to(dev, non_blocking=True)
                            ws = sf.get_tensor(f"{lname}.w_scale").to(dev, non_blocking=True)
                            sm = sf.get_tensor(f"{lname}.smooth_scale").to(dev, non_blocking=True)
                            ld = sf.get_tensor(f"{lname}.lora_down").to(dev, non_blocking=True)
                            lu = sf.get_tensor(f"{lname}.lora_up").to(dev, non_blocking=True)
                            y = fake_quant_w4a4_linear(
                                inp, qw, ws, sm, ld, lu,
                                group_size=g_sz, use_hadamard=use_had, symmetric_7=sym7,
                            )
                            if state["dyn_lora_files"]:
                                x_bf16 = inp.to(torch.bfloat16)
                                for lf, lkeys, lscale in state["dyn_lora_files"]:
                                    ka = f"diffusion_model.{lname}.lora_A.weight"
                                    kb = f"diffusion_model.{lname}.lora_B.weight"
                                    if ka in lkeys and kb in lkeys:
                                        la = lf.get_tensor(ka).to(dev, non_blocking=True)
                                        lb = lf.get_tensor(kb).to(dev, non_blocking=True)
                                        alpha_k = f"diffusion_model.{lname}.alpha"
                                        sc_eff = lscale * (float(lf.get_tensor(alpha_k).item()) / la.shape[0] if alpha_k in lkeys else 1.0)
                                        y = y + (torch.nn.functional.linear(torch.nn.functional.linear(x_bf16, la), lb).float() * sc_eff).to(y.dtype)
                            return y
                        return w4a4_fwd

                    for lname, mod in linears:
                        if lname in hybrid_set:
                            continue
                        saved_forwards.append((mod, mod.forward))
                        mod.forward = make_w4a4_fwd(lname)
                        if lname.endswith("mlp.fc2"):
                            saved_force.append((mod, getattr(mod, "comfy_force_forward", None)))
                            mod.comfy_force_forward = True

                out = executor(x, timestep, context, transformer_options, *args, **kwargs)
            finally:
                for h in handles:
                    h.remove()
                for mod, orig_fwd in saved_forwards:
                    mod.forward = orig_fwd
                for mod, orig_val in saved_force:
                    if orig_val is None:
                        if hasattr(mod, "comfy_force_forward"):
                            delattr(mod, "comfy_force_forward")
                    else:
                        mod.comfy_force_forward = orig_val

            dt = time.time() - t_step0
            if latent_dir:
                os.makedirs(latent_dir, exist_ok=True)
                ov = (out[0] if isinstance(out, (tuple, list)) else out).detach().cpu().float()
                oa = out[1].detach().cpu().float() if isinstance(out, (tuple, list)) and len(out) > 1 and isinstance(out[1], torch.Tensor) else None
                nan_n = int(torch.isnan(ov).sum().item() + torch.isinf(ov).sum().item())
                if oa is not None:
                    nan_n += int(torch.isnan(oa).sum().item() + torch.isinf(oa).sum().item())
                rec = {
                    "step": step,
                    "step_call": state["step_counter"] - 1,
                    "norm": float(ov.norm().item()),
                    "std": float(ov.std().item()),
                    "max_abs": float(ov.abs().max().item()),
                    "audio_norm": float(oa.norm().item()) if oa is not None else 0.0,
                    "nan_inf": nan_n,
                    "sec": round(dt, 3),
                }
                state["step_meta"].append(rec)
                torch.save({"video": ov, "audio": oa}, os.path.join(latent_dir, f"step_{step}.pt"))
                with open(os.path.join(latent_dir, "steps.json"), "w") as f:
                    json.dump(state["step_meta"], f, indent=2)
                print(f"[LabSVDQuantW4A4:{mode}] step={step} dt={dt:.2f}s norm={rec['norm']:.2f} std={rec['std']:.4f} nan={nan_n}")

            if mode == "collect_stats" and step >= total_steps - 1:
                _flush_stats()

            return out

        import comfy.patcher_extension as pe
        m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "lab_svdquant", wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {"LabSVDQuantW4A4": LabSVDQuantW4A4}
NODE_DISPLAY_NAME_MAPPINGS = {"LabSVDQuantW4A4": "Lab SVDQuant W4A4"}


# ---------------------------------------------------------------------------
# CLI Orchestration for Checks 2, 3, 4 (only runs when invoked as __main__)
# ---------------------------------------------------------------------------

def _inject_node(
    graph: Dict[str, Any],
    mode: str,
    calib_path: str = "",
    stats_out: str = "",
    latent_dir: str = "",
    hybrid_w8_layers: str = "",
    dyn_loras: str = "",
    run_id: str = "0",
    prefix: str = "s501/out",
) -> Dict[str, Any]:
    g = copy.deepcopy(graph)
    node_id = "901"
    guider_model = g["22"]["inputs"]["model"]
    g[node_id] = {
        "class_type": "LabSVDQuantW4A4",
        "_meta": {"title": "Lab SVDQuant W4A4"},
        "inputs": {
            "model": guider_model,
            "mode": mode,
            "calib_path": calib_path,
            "stats_out": stats_out,
            "latent_dir": latent_dir,
            "hybrid_w8_layers": hybrid_w8_layers,
            "dyn_loras": dyn_loras,
            "run_id": run_id,
        },
    }
    g["22"]["inputs"]["model"] = [node_id, 0]
    if "32" in g:
        g["32"]["inputs"]["filename_prefix"] = prefix
        g["32"]["inputs"]["save_output"] = True
    return g


async def _submit_prompt(server: str, api_graph: Dict[str, Any], timeout: int = 1800) -> Dict[str, Any]:
    import aiohttp

    client = uuid.uuid4().hex
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"http://{server}/ws?clientId={client}", max_msg_size=0) as ws:
            t0 = time.time()
            async with http.post(f"http://{server}/prompt", json={"prompt": api_graph, "client_id": client}) as r:
                ans = await r.json()
            if "prompt_id" not in ans:
                raise RuntimeError(f"ComfyUI rejected prompt: {json.dumps(ans)[:2000]}")
            pid = ans["prompt_id"]
            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=timeout)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                if m.get("data", {}).get("prompt_id") not in (None, pid):
                    continue
                if m["type"] == "execution_error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(m['data'])[:2000]}")
                if m["type"] == "executing" and m["data"].get("node") is None:
                    break
            wall = time.time() - t0
        async with http.get(f"http://{server}/history/{pid}") as r:
            hist = (await r.json()).get(pid, {})
    return {"prompt_id": pid, "wall_s": round(wall, 2), "outputs": hist.get("outputs", {})}


def _extract_video_path(outputs: Dict[str, Any], output_dir: str) -> Optional[str]:
    for _nid, out in outputs.items():
        for key in ("gifs", "videos"):
            if key in out and out[key]:
                cands = []
                for item in out[key]:
                    sub = item.get("subfolder", "")
                    fn = item["filename"]
                    p = os.path.join(output_dir, sub, fn) if sub else os.path.join(output_dir, fn)
                    if os.path.exists(p):
                        cands.append(p)
                for p in cands:
                    if "-audio." in p:
                        return p
                if cands:
                    return cands[0]
    return None


def _start_comfy_server(port: int, input_dir: str, output_dir: str, log_path: str) -> Tuple[subprocess.Popen, str]:
    os.makedirs(output_dir, exist_ok=True)
    yaml_fd, yaml_path = tempfile.mkstemp(prefix="s501_comfy_", suffix=".yaml")
    with os.fdopen(yaml_fd, "w") as f:
        f.write(f"s501:\n  custom_nodes: {_THIS_DIR}\n")

    cmd = [
        COMFY_PY,
        os.path.join(COMFY_DIR, "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(port),
        "--input-directory", input_dir,
        "--output-directory", output_dir,
        "--extra-model-paths-config", yaml_path,
        "--disable-auto-launch",
    ]
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=COMFY_DIR, close_fds=True, start_new_session=True)
    # Wait for server ready
    url = f"http://127.0.0.1:{port}/object_info/LabSVDQuantW4A4"
    t0 = time.time()
    try:
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited early (rc={proc.returncode}), check {log_path}")
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    data = json.loads(resp.read().decode())
                    if "LabSVDQuantW4A4" in data:
                        print(f"[server] ComfyUI ready on :{port} in {time.time()-t0:.1f}s (LabSVDQuantW4A4 registered)")
                        return proc, yaml_path
            except Exception:
                time.sleep(1.5)
        raise RuntimeError(f"ComfyUI failed to become ready in 180s, check {log_path}")
    except Exception:
        _stop_comfy_server(proc, yaml_path)
        raise


def _stop_comfy_server(proc: subprocess.Popen, yaml_path: str) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    if yaml_path and os.path.exists(yaml_path):
        os.remove(yaml_path)


def _compare_latents(base_dir: str, test_dir: str) -> List[Dict[str, Any]]:
    rows = []
    for s in range(6):
        bp = os.path.join(base_dir, f"step_{s}.pt")
        tp = os.path.join(test_dir, f"step_{s}.pt")
        if not (os.path.exists(bp) and os.path.exists(tp)):
            continue
        bd = torch.load(bp, map_location="cpu", weights_only=False)
        td = torch.load(tp, map_location="cpu", weights_only=False)
        b = (bd["video"] if isinstance(bd, dict) else bd).float()
        t = (td["video"] if isinstance(td, dict) else td).float()
        diff = t - b
        rel_l2 = float(diff.norm() / b.norm().clamp(min=1e-12))
        b_std = float(b.std())
        t_std = float(t.std())
        nan_n = int(torch.isnan(t).sum().item() + torch.isinf(t).sum().item())
        a_rel = None
        if isinstance(bd, dict) and bd.get("audio") is not None and td.get("audio") is not None:
            ba, ta = bd["audio"].float(), td["audio"].float()
            a_rel = round(float((ta - ba).norm() / ba.norm().clamp(min=1e-12)), 6)
        rows.append({
            "step": s,
            "rel_l2": round(rel_l2, 6),
            "audio_rel_l2": a_rel,
            "std_ratio": round(t_std / max(b_std, 1e-12), 5),
            "max_abs_diff": round(float(diff.abs().max()), 5),
            "nan_inf": nan_n,
        })
    return rows


def _transcode_faststart(src_mp4: str, dst_mp4: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_mp4)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", src_mp4,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        dst_mp4,
    ]
    subprocess.run(cmd, check=True)


def _make_contact_sheet(
    videos: List[Tuple[str, str]],
    out_jpg: str,
    frame_indices: Tuple[int, ...] = (0, 24, 48, 72),
    cell_width: int = 400,
) -> None:
    """Build side-by-side 4-row contact sheet: rows = frame_indices (0/24/48/72), cols = videos."""
    import cv2
    import numpy as np

    caps = [cv2.VideoCapture(p) for _, p in videos]
    loaded_rows = []
    for fidx in frame_indices:
        row_imgs = []
        for (label, _p), cap in zip(videos, caps):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                # Fallback to last valid frame
                n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(n_total - 1, 0))
                ok, frame = cap.read()
            h, w = frame.shape[:2]
            ch = int(round(h * cell_width / w))
            cell = cv2.resize(frame, (cell_width, ch), interpolation=cv2.INTER_AREA)
            # Header strip
            bar = np.zeros((32, cell_width, 3), dtype=np.uint8)
            cv2.putText(bar, f"{label} | f={fidx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            row_imgs.append(np.vstack([bar, cell]))
        loaded_rows.append(np.hstack(row_imgs))
    for cap in caps:
        cap.release()
    sheet = np.vstack(loaded_rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
    cv2.imwrite(out_jpg, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[contact] saved {out_jpg} ({sheet.shape[1]}x{sheet.shape[0]})")


def _score_render(repo_root: str, clip: str, ref_mp4: str, test_mp4: str, out_dir: str, tag: str) -> Dict[str, Any]:
    env = os.environ.copy()
    env["ARCFACE_ONNX"] = ARCFACE_ONNX
    l3_json = os.path.join(out_dir, f"l3_{clip}_{tag}.json")
    l4_json = os.path.join(out_dir, f"l4_{clip}_{tag}.json")
    src_cand = os.path.join(_DATA_DIR_DEFAULT, f"S2-04/sources/{clip}-source.mp4")
    if os.path.exists(src_cand):
        source_mp4 = src_cand
    else:
        source_mp4 = os.path.join(out_dir, f"{clip}-source.mp4")
        cache_dst = source_mp4 + ".track.npz"
        cache_src = os.path.join(repo_root, "eval", "clips", f"{clip}-source.mp4.track.npz")
        if not os.path.exists(source_mp4):
            open(source_mp4, "wb").close()
            os.utime(source_mp4, (1000000, 1000000))
        if not os.path.exists(cache_dst):
            import shutil
            shutil.copy2(cache_src, cache_dst)
    picture = os.path.join(repo_root, "eval", "clips", "soi-face.png")

    if ref_mp4 != test_mp4:
        subprocess.run([
            COMFY_PY, os.path.join(repo_root, "eval", "score", "l3.py"),
            "--reference", ref_mp4, "--test", test_mp4, "--out", l3_json,
        ], check=True, env=env, stdout=subprocess.DEVNULL)
        with open(l3_json) as _f:
            l3 = json.load(_f)
    else:
        l3 = None

    subprocess.run([
        COMFY_PY, os.path.join(repo_root, "eval", "score", "score.py"),
        "--render", test_mp4, "--source", source_mp4, "--picture", picture, "--out", l4_json,
    ], check=True, env=env, stdout=subprocess.DEVNULL)
    with open(l4_json) as _f:
        l4 = json.load(_f)
    return {"l3": l3, "l4": l4}


def _parse_config_spec(spec: str) -> Dict[str, str]:
    """Parse `name=calib_path[::hybrid_layers[::dyn_loras]]`."""
    name, rest = spec.split("=", 1)
    parts = rest.split("::")
    calib_path = parts[0]
    hybrid = parts[1] if len(parts) > 1 else ""
    dyn_loras = parts[2] if len(parts) > 2 else ""
    return {"name": name, "calib_path": calib_path, "hybrid": hybrid, "dyn_loras": dyn_loras}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["collect", "latents", "render-eval"], required=True)
    ap.add_argument("--repo-root", default=_REPO_ROOT_DEFAULT)
    ap.add_argument("--work-dir", default=os.path.join(_DATA_DIR_DEFAULT, "S5-01"))
    ap.add_argument("--input-dir", default=os.path.join(_DATA_DIR_DEFAULT, "S2-04/input"))
    ap.add_argument("--port", type=int, default=8191)
    ap.add_argument("--clips", default="crush,aqm")
    ap.add_argument("--resolutions", default="05mp,092mp")
    ap.add_argument("--stats-out", default=os.path.join(_DATA_DIR_DEFAULT, "S5-01/act_stats.pt"))
    ap.add_argument("--configs", nargs="*", default=[], help="name=calib_path[::hybrid_layers[::dyn_loras]]")
    ap.add_argument("--skip-baseline", action="store_true", default=False)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    input_dir = args.input_dir
    comfy_out = os.path.join(args.work_dir, "comfy_outputs")
    log_path = os.path.join(args.work_dir, f"comfy_{args.action}.log")
    os.makedirs(args.work_dir, exist_ok=True)

    proc, yaml_path = _start_comfy_server(args.port, input_dir, comfy_out, log_path)
    server = f"127.0.0.1:{args.port}"
    try:
        if args.action == "collect":
            if os.path.exists(args.stats_out):
                os.remove(args.stats_out)
            for clip in [c.strip() for c in args.clips.split(",") if c.strip()]:
                wf_path = os.path.join(args.repo_root, "eval", "workflow-api", f"{clip}-05mp.json")
                with open(wf_path) as _wf:
                    wf_data = json.load(_wf)
                g = _inject_node(
                    wf_data,
                    mode="collect_stats",
                    stats_out=args.stats_out,
                    run_id=f"collect_{clip}_05mp",
                    prefix=f"s501/collect_{clip}",
                )
                res = asyncio.run(_submit_prompt(server, g))
                print(f"[collect] {clip}-05mp done in {res['wall_s']}s")

        elif args.action == "latents":
            cfgs = [_parse_config_spec(s) for s in args.configs]
            report: Dict[str, Any] = {}
            for res_tag in [r.strip() for r in args.resolutions.split(",") if r.strip()]:
                wf_path = os.path.join(args.repo_root, "eval", "workflow-api", f"crush-{res_tag}.json")
                with open(wf_path) as _wf:
                    base_graph = json.load(_wf)
                base_lat = os.path.join(args.work_dir, "latents", f"crush-{res_tag}-w8a8")
                g_base = _inject_node(
                    base_graph, mode="baseline_latents", latent_dir=base_lat,
                    run_id=f"base_crush_{res_tag}", prefix=f"s501/crush_{res_tag}_w8a8",
                )
                r_base = asyncio.run(_submit_prompt(server, g_base))
                print(f"[latents] crush-{res_tag} W8A8 baseline done in {r_base['wall_s']}s")
                report[res_tag] = {"baseline_wall_s": r_base["wall_s"], "configs": {}}

                for cfg in cfgs:
                    c_lat = os.path.join(args.work_dir, "latents", f"crush-{res_tag}-{cfg['name']}")
                    g_c = _inject_node(
                        base_graph, mode="w4a4", calib_path=cfg["calib_path"],
                        latent_dir=c_lat, hybrid_w8_layers=cfg["hybrid"], dyn_loras=cfg["dyn_loras"],
                        run_id=f"{cfg['name']}_crush_{res_tag}", prefix=f"s501/crush_{res_tag}_{cfg['name']}",
                    )
                    r_c = asyncio.run(_submit_prompt(server, g_c))
                    steps_cmp = _compare_latents(base_lat, c_lat)
                    report[res_tag]["configs"][cfg["name"]] = {
                        "wall_s": r_c["wall_s"],
                        "steps": steps_cmp,
                    }
                    final_l2 = steps_cmp[-1]["rel_l2"] if steps_cmp else -1.0
                    print(f"[latents] crush-{res_tag} {cfg['name']} done in {r_c['wall_s']}s | step5 rel_l2={final_l2:.5f}")

            out_json = os.path.join(args.work_dir, "check2_latents.json")
            with open(out_json, "w") as f:
                json.dump(report, f, indent=2)
            print(f"[latents] saved {out_json}")

        elif args.action == "render-eval":
            cfgs = [_parse_config_spec(s) for s in args.configs]
            media_dir = os.path.join(args.work_dir, "media")
            scores_dir = os.path.join(args.work_dir, "scores")
            os.makedirs(media_dir, exist_ok=True)
            os.makedirs(scores_dir, exist_ok=True)
            summary: Dict[str, Any] = {}

            for clip in [c.strip() for c in args.clips.split(",") if c.strip()]:
                wf_path = os.path.join(args.repo_root, "eval", "workflow-api", f"{clip}-092mp.json")
                with open(wf_path) as _wf:
                    base_graph = json.load(_wf)
                base_lat = os.path.join(args.work_dir, "latents", f"{clip}-092mp-w8a8")

                base_mp4 = os.path.join(media_dir, f"{clip}-092mp-w8a8.mp4")
                if args.skip_baseline and os.path.exists(base_mp4):
                    r_base = {"wall_s": 0.0}
                    print(f"[render] {clip} W8A8 reusing existing {base_mp4}")
                else:
                    g_base = _inject_node(
                        base_graph, mode="baseline_latents", latent_dir=base_lat,
                        run_id=f"render_base_{clip}", prefix=f"s501/{clip}_092mp_w8a8",
                    )
                    r_base = asyncio.run(_submit_prompt(server, g_base))
                    raw_base = _extract_video_path(r_base["outputs"], comfy_out)
                    if not raw_base:
                        raise RuntimeError(f"Could not find rendered video for {clip} baseline: {r_base['outputs']}")
                    _transcode_faststart(raw_base, base_mp4)
                    print(f"[render] {clip} W8A8 done in {r_base['wall_s']}s -> {base_mp4}")

                base_scores = _score_render(args.repo_root, clip, base_mp4, base_mp4, scores_dir, "w8a8")
                clip_rec: Dict[str, Any] = {
                    "w8a8": {"mp4": base_mp4, "wall_s": r_base["wall_s"], **base_scores},
                    "configs": {},
                }
                sheet_videos: List[Tuple[str, str]] = [("W8A8 base", base_mp4)]

                # 2. W4A4 configs (text encoder & VAE encode stay cached in ComfyUI!)
                for cfg in cfgs:
                    cname = cfg["name"]
                    c_lat = os.path.join(args.work_dir, "latents", f"{clip}-092mp-{cname}")
                    g_c = _inject_node(
                        base_graph, mode="w4a4", calib_path=cfg["calib_path"],
                        latent_dir=c_lat, hybrid_w8_layers=cfg["hybrid"], dyn_loras=cfg["dyn_loras"],
                        run_id=f"render_{cname}_{clip}", prefix=f"s501/{clip}_092mp_{cname}",
                    )
                    r_c = asyncio.run(_submit_prompt(server, g_c))
                    raw_c = _extract_video_path(r_c["outputs"], comfy_out)
                    if not raw_c:
                        raise RuntimeError(f"Could not find rendered video for {clip} {cname}: {r_c['outputs']}")
                    c_mp4 = os.path.join(media_dir, f"{clip}-092mp-{cname}.mp4")
                    _transcode_faststart(raw_c, c_mp4)
                    steps_cmp = _compare_latents(base_lat, c_lat)
                    sc = _score_render(args.repo_root, clip, base_mp4, c_mp4, scores_dir, cname)
                    clip_rec["configs"][cname] = {
                        "mp4": c_mp4,
                        "wall_s": r_c["wall_s"],
                        "latents": steps_cmp,
                        **sc,
                    }
                    sheet_videos.append((cname, c_mp4))
                    psnr = sc["l3"]["psnr_mean"] if sc["l3"] else 0.0
                    ssim = sc["l3"]["ssim_mean"] if sc["l3"] else 0.0
                    b_sh = base_scores["l4"]["sharpness"]["mean"] if base_scores["l4"]["sharpness"] else 0.0
                    c_sh = sc["l4"]["sharpness"]["mean"] if sc["l4"]["sharpness"] else 0.0
                    sh_pct = (c_sh / b_sh * 100.0) if b_sh > 0 else 0.0
                    print(f"[render] {clip} {cname} done in {r_c['wall_s']}s | PSNR={psnr:.2f}dB SSIM={ssim:.4f} Sharp={c_sh:.1f} ({sh_pct:.1f}% of W8A8)")

                sheet_jpg = os.path.join(media_dir, f"contact-w4a4-{clip}.jpg")
                _make_contact_sheet(sheet_videos, sheet_jpg)
                clip_rec["contact_sheet"] = sheet_jpg
                summary[clip] = clip_rec

            out_json = args.out_json or os.path.join(args.work_dir, "check34_eval.json")
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[render-eval] saved {out_json}")
    finally:
        _stop_comfy_server(proc, yaml_path)


if __name__ == "__main__":
    main()

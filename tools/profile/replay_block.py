"""Replays one dumped block in plain PyTorch, stage by stage, each stage fed with the dumped output of the stage before it (teacher-forced),
and reports how many values of the dumped result it reproduces bit for bit.

  python3 replay_block.py <dump dir> --step 0 --block 0 --device cuda --out result.json

Stages: h1 (RMSNorm + modulation), v (the qkv GEMM's value slice), attn_proj (out GEMM), mlp_out (fc1, SwiGLU, fc2), x_out (both gated residuals from the dumped attention and MLP outputs).
The GEMMs run the reference int8 linear of comfy-kitchen's eager backend (activation rotation, row-wise quantization, torch._int_mm, row scales).
A stage that needs weights is skipped when the dump has none. No ComfyUI model, no custom kernel.
"""
import argparse, json, sys
import torch
from safetensors import safe_open

sys.path.insert(0, "/media/zuppif/Cancro/ComfyUI/.venv/lib/python3.12/site-packages")
from comfy_kitchen.backends.eager import quantization as eq

HEADS, HEAD_DIM = 56, 128
# [Agent] The checkpoint says convrot_groupsize 256 for these layers (the first guess, 64, was the quantizer kernel name's number, not the layer's).
GS = 256


def load(path):
    f = safe_open(path, "pt")
    return {k: f.get_tensor(k) for k in f.keys()}, {k: json.loads(v) for k, v in f.metadata().items()}


def modulate(h, shift, scale, segments, dtype):
    # [Agent] Same arithmetic as the model's _mod_scale_shift: the row vectors are cast to the activation dtype first, then h * (1 + scale) + shift in that dtype, one slice at a time.
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row].to(dtype)).add_(shift[row].to(dtype))
    return h


def gate(x, g, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], g[row].to(x.dtype))
    return x


def compare(name, got, want):
    got, want = got.cpu(), want.cpu()
    equal = (got == want).float().mean().item()
    diff = (got.float() - want.float()).abs()
    return {"stage": name, "shape": list(want.shape), "dtype": str(want.dtype), "bit_equal_pct": round(100 * equal, 4), "max_abs_diff": float(diff.max()),
            "rel_l2": float(diff.norm() / want.float().norm().clamp(min=1e-30))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", help="block file that holds the weights when this step's file has none (they are dumped once)")
    ap.add_argument("--layout", help="spark-layout safetensors: the row order of a Spark step's q, k, v")
    ap.add_argument("--rows", type=int, default=0, help="replay only the first N rows of the GEMM stages (rows are independent)")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = f"{a.dump}/step{a.step}"
    t, meta = load(f"{d}/block{a.block}.safetensors")
    step, smeta = load(f"{d}/step.safetensors")
    if "w_out_q" not in t and a.weights:
        t.update({k: v for k, v in load(a.weights)[0].items() if k.startswith(("w_", "p_"))})
    dev, dt = a.device, t["x_in"].dtype
    segments = [(s[0], s[1], s[2]) for s in smeta["mod_segments"]]
    to = lambda k: t[k].to(dev)
    results = []
    # modulation tables are dumped with the stage that uses them; rows index them
    x_in = to("x_in").clone()
    if "p_norm1" in t:
        n1 = torch.nn.functional.rms_norm(x_in, (x_in.shape[-1],), to("p_norm1"), 1e-5)
        results.append(compare("h1", modulate(n1, to("shift_msa"), to("scale_msa"), segments, dt), t["h1"]))
    x1 = gate(x_in.clone(), to("gate_msa"), to("attn_proj"), segments)
    x_out = gate(x1.clone(), to("gate_mlp"), to("mlp_out"), segments)
    results.append(compare("x_out_from_dumped_residuals", x_out, t["x_out"]))
    if "w_out_q" in t and a.rows:
        for key in ("h2", "h1", "attn_proj", "mlp_out"):
            t[key] = t[key][:a.rows]
        if meta.get("attn") == "dense_lean_sage_hnd":
            t["attn_core"] = t["attn_core"][:, :, :a.rows]
            t["v"] = t["v"][:, :, :a.rows]
    if "w_out_q" in t:
        core = to("attn_core")
        # [Agent] The dense (Lean) dump keeps the attention output as 8-head chunks in [1, heads, rows, 128]; Spark's is [1, rows, heads, 128]. The out GEMM reads [rows, 7168].
        core = core[0].transpose(0, 1).reshape(core.shape[2], -1) if meta.get("attn") == "dense_lean_sage_hnd" else core.reshape(core.shape[1], -1)
        out = eq.int8_linear(core, to("w_out_q"), to("w_out_scale"), None, out_dtype=dt, convrot=True, convrot_groupsize=GS)
        results.append(compare("attn_proj", out, t["attn_proj"]))
        fc1 = eq.int8_linear(to("h2"), to("w_fc1_q"), to("w_fc1_scale"), None, out_dtype=dt, convrot=True, convrot_groupsize=GS)
        fc2 = eq.int8_linear(fc1, to("w_fc2_q"), to("w_fc2_scale"), None, out_dtype=dt, convrot=True, convrot_groupsize=GS, input_act="swiglu")
        results.append(compare("mlp_out", fc2, t["mlp_out"]))
        n = 3 * HEADS * HEAD_DIM
        v_rows = slice(2 * HEADS * HEAD_DIM, 3 * HEADS * HEAD_DIM)
        v = eq.int8_linear(to("h1"), to("w_qkv_q")[v_rows], to("w_qkv_scale")[v_rows] if to("w_qkv_scale").numel() > 1 else to("w_qkv_scale"), None, out_dtype=dt, convrot=True, convrot_groupsize=GS)
        if meta.get("attn") == "dense_lean_sage_hnd":
            want_v = t["v"][0].transpose(0, 1).reshape(v.shape[0], -1)
            results.append(compare("v", v, want_v))
        elif meta.get("attn") == "spark" and a.layout:
            # [Agent] Spark's producer projects the rows in its own order, so v of a Spark step is the GEMM of the permuted h1 rows.
            perm = load(a.layout)[0]["permutation"].long().to(dev)
            v_sp = eq.int8_linear(to("h1")[perm], to("w_qkv_q")[v_rows], to("w_qkv_scale")[v_rows] if to("w_qkv_scale").numel() > 1 else to("w_qkv_scale"), None, out_dtype=dt, convrot=True, convrot_groupsize=GS)
            results.append(compare("v_in_spark_row_order", v_sp, t["v"][0].reshape(v_sp.shape[0], -1)))
    for r in results:
        print(r)
    if a.out:
        json.dump({"dump": a.dump, "step": a.step, "block": a.block, "device": dev, "attn": meta.get("attn"), "stages": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

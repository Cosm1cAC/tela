"""Finds the int8 GEMM convention of the dumped block: tries ConvRot group sizes and weight-scale layouts on 256 rows of the out GEMM and the value slice of qkv (rows are independent: the activation is quantized per row)."""
import json, sys
import torch
from safetensors import safe_open
sys.path.insert(0, "/media/zuppif/Cancro/ComfyUI/.venv/lib/python3.12/site-packages")
from comfy_kitchen.backends.eager import quantization as eq

f = safe_open("/media/zuppif/Cancro/ComfyUI/models/diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "pt")
for k in ("qkv_proj", "out_proj"):
    key = f"model.diffusion_model.blocks.0.attn.{k}.comfy_quant"
    print(k, bytes(f.get_tensor(key).tolist()).decode())
D = "/media/zuppif/Cancro/h3-engine-data/S1-01/h5-dumps/crush05-dump/dump/step0/block0.safetensors"
t = {}
with safe_open(D, "pt") as g:
    for k in ("attn_core", "attn_proj", "w_out_q", "w_out_scale"):
        t[k] = g.get_tensor(k)
core = t["attn_core"][0].transpose(0, 1).reshape(t["attn_core"].shape[2], -1)[:256]
want = t["attn_proj"][:256]
for convrot, gs in ((False, 64), (True, 64), (True, 128), (True, 256), (True, 32)):
    try:
        out = eq.int8_linear(core, t["w_out_q"], t["w_out_scale"], None, out_dtype=torch.bfloat16, convrot=convrot, convrot_groupsize=gs)
        d = (out.float() - want.float()).abs()
        print("convrot", convrot, "gs", gs, "bit_equal %.2f%%" % (100 * (out == want).float().mean()), "rel_l2 %.3e" % float(d.norm() / want.float().norm()))
    except Exception as e:
        print("convrot", convrot, gs, "error", repr(e)[:100])

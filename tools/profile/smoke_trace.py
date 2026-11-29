"""CPU smoke test of the trace module: a tiny random DiT block goes through the same Capture, save and dump nodes the real render uses.
Run: cpu-run <comfyui python> tools/profile/smoke_trace.py   (no GPU, no weights)."""
import os, sys, tempfile
sys.path.insert(0, "/media/zuppif/Cancro/ComfyUI")
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import torch
import comfy.ops
from comfy.ldm.minimax import model as M

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "comfy", "lab"))
os.environ.pop("H3LAB_EVENTS", None)
import dump_trace as D

torch.manual_seed(0)
ops = comfy.ops.disable_weight_init
blk = M.DiTBlock(256, 2, 128, 512, 64, 1e-5, 1e-5, dtype=torch.float32, device="cpu", operations=ops).eval()
for p in blk.parameters():
    p.requires_grad_(False)
    torch.nn.init.normal_(p, std=0.05)
S = 200
x = torch.randn(S, 256)
t_emb = torch.randn(2, 64)
segs = [(0, 100, 0), (100, 200, 4)]
angles = torch.randn(S, 96)
rope = M.rope_rotation_table(angles, torch.float32)
with torch.inference_mode():
    ref = blk(x.clone(), t_emb, segs, rope)
    with D.Capture() as cap:
        out = blk(x.clone(), t_emb, segs, rope)
print("block outputs equal with and without capture:", torch.equal(ref, out))
print("captured:", {k: tuple(v.shape) for k, v in cap.t.items()}, "attn:", cap.attn)
need = {"h1", "h2", "q", "k", "v", "attn_core", "attn_proj", "mlp_out", "gate_msa", "gate_mlp", "shift_msa", "scale_msa", "shift_mlp", "scale_mlp"}
assert need <= set(cap.t), need - set(cap.t)
# the replay of the block from the capture must reproduce x_out: x1 = x + gate_msa[seg] * attn_proj, x_out = x1 + gate_mlp[seg] * mlp_out
x1 = x.clone()
for a, b, row in segs:
    x1[a:b].addcmul_(cap.t["attn_proj"][a:b], cap.t["gate_msa"][row])
x2 = x1.clone()
for a, b, row in segs:
    x2[a:b].addcmul_(cap.t["mlp_out"][a:b], cap.t["gate_mlp"][row])
with torch.inference_mode():
    r = D.Ranges([blk]); undo = D.class_ranges()
    out_ranged = blk(x.clone(), t_emb, segs, rope)
    r.remove(); undo()
print("block output unchanged under nsys ranges:", torch.equal(out_ranged, ref))
assert torch.equal(out_ranged, ref)
print("residual replay equals block output:", torch.equal(x2, out))
assert torch.equal(ref, out) and torch.equal(x2, out)
# patched names are restored
assert M._mod_scale_shift.__name__ == "_mod_scale_shift" and M.optimized_attention.__name__ != "dense_attention"
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
    D.save(os.path.join(d, "a", "b.safetensors"), {"x": torch.randn(3, 4).bfloat16()}, {"step": 1})
    print("saved", D.sha256_file(os.path.join(d, "a", "b.safetensors"))[:12])
    node = D.LabDumpFrames()
    imgs = torch.rand(5, 32, 48, 3)
    node.run(imgs, os.path.join(d, "f.mkv"), 24)
    print("frames mkv bytes", os.path.getsize(os.path.join(d, "f.mkv")))
# the node's block tap on a fake patcher: it must save the files, leave the block output untouched and chain a previous patch
class FakeModel:
    def __init__(self):
        self.model_options = {"transformer_options": {"patches_replace": {"dit": {}}}}
        self.blocks = [blk]
    def clone(self): return self
    def get_model_object(self, name):
        class DM: pass
        d = DM(); d.blocks = self.blocks; return d
    def set_model_patch_replace(self, fn, name, block, number):
        self.model_options["transformer_options"]["patches_replace"].setdefault(name, {})[(block, number)] = fn
    def add_wrapper_with_key(self, *a, **k): pass
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
    fm = FakeModel()
    D.LabTraceModel().run(fm, d, "0", "0", "0", False, "", False)
    tap = fm.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    with torch.inference_mode():
        D.LabTraceModel  # step counter starts at 0, which is in both step sets
        res = tap({"img": x.clone(), "t_emb": t_emb, "mod_segments": segs, "rope_freqs": rope}, {"original_block": lambda a: {"img": blk(a["img"], a["t_emb"], a["mod_segments"], a["rope_freqs"])}})
    print("tap output equals plain block:", torch.equal(res["img"], ref))
    assert torch.equal(res["img"], ref)
    from safetensors import safe_open
    f = safe_open(os.path.join(d, "step0", "block0.safetensors"), "pt")
    print("block file keys:", sorted(f.keys()), f.metadata()["attn"])
    assert os.path.exists(os.path.join(d, "step0", "step.safetensors"))
print("OK")

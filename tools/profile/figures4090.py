"""Figures for the S2-04 page: the 4090's stage bar against the 3090's, and the 4090's per-class step bars. Reads results/S2-04 and results/S1-01, writes PNGs into results/S2-04.

  ~/ComfyUI/.venv/bin/python tools/profile/figures4090.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R4, R3 = "results/S2-04", "results/S1-01"
t4 = json.load(open(f"{R4}/stage-table-4090-rows.json"))["0.92 MP"]
a = json.load(open(f"{R3}/stage-table-3090.json"))["c092_plain_totals_with_instrumented_splits"]
r = t4["rows_s"]


def parts(other, te, venc, s, dec):
    return [("loaders, save, other", other, "#bbbbbb"), ("text encoder", te, "#4c78a8"), ("video VAE encode", venc, "#72b7b2"), ("DiT dense 1", s[0], "#e45756"),
            ("DiT dense 2", s[1], "#f58518"), ("DiT Spark x4", sum(s[2:]), "#54a24b"), ("video VAE decode", dec, "#b279a2")]


p3 = parts(a["loaders"] + a["save"] + a["refs_other"] + a["forced"] + a["sampler_other"], a["te"], a["venc"], a["steps"], a["dec"])
p4 = parts(r["loaders"] + r["save"] + r["references, other"] + r["forced audio"] + r["sampler, other"], r["text encoder"], r["video VAE encode"], t4["steps_s"], r["video VAE decode"])
fig, ax = plt.subplots(figsize=(11, 3.3))
for row, (name, ps) in enumerate((("RTX 3090, 300 W", p3), ("RTX 4090, 400 W", p4))):
    left = 0
    for label, v, c in ps:
        ax.barh(row, v, left=left, color=c, edgecolor="white", label=label if row == 0 else None)
        if v > 3.5:
            ax.text(left + v / 2, row, f"{v:.1f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += v
    ax.text(left + 1, row, f"{left:.1f} s", va="center", fontsize=10)
ax.set_yticks([0, 1]); ax.set_yticklabels(["RTX 3090\n300 W", "RTX 4090\n400 W"]); ax.invert_yaxis(); ax.set_xlim(0, 130)
ax.set_xlabel("seconds, warm render of crush at 0.92 MP (30,310 rows)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, frameon=False, fontsize=8)
ax.set_title("The 4090 renders in 48 s what the 3090 renders in 117 s; the DiT is 72 % of it", fontsize=11)
plt.tight_layout(); plt.savefig(f"{R4}/fig_stages_092mp.png", dpi=140); plt.close()

d = json.load(open(f"{R4}/nsys-step1-dense-092mp.json")); s = json.load(open(f"{R4}/nsys-step3-spark-092mp.json"))
groups = [("attention (Sage or Spark exact)", ["attn_sage_dense", "attn_spark_exact"], "#e45756"), ("Spark planner, routing, summaries", ["attn_spark_planner", "attn_spark_route_summary"], "#f58518"),
          ("int8 GEMMs", ["gemm_qkv", "gemm_out", "gemm_fc1", "gemm_fc2"], "#4c78a8"), ("activation + Sage quantizers", ["quantize_activations", "attn_sage_quantize"], "#72b7b2"),
          ("small ops (RoPE, norms, modulation, other)", ["qk_norm_rope", "norm", "modulation_gate_residual", "adaln", "other_elementwise_and_copies"], "#999999")]
fig, ax = plt.subplots(figsize=(9, 3.4))
for row, (name, rr) in enumerate((("dense", d), ("Spark", s))):
    left = 0
    for g, keys, c in groups:
        v = sum(rr["classes"].get(k, {}).get("seconds", 0) for k in keys)
        ax.barh(row, v, left=left, color=c, edgecolor="white", label=g if row == 0 else None)
        if v > 0.25:
            ax.text(left + v / 2, row, f"{v:.2f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels([f"dense step\n{d['step_wall_s']:.2f} s", f"Spark step\n{s['step_wall_s']:.2f} s"]); ax.invert_yaxis()
ax.set_xlabel("GPU kernel seconds in one DiT step, 0.92 MP, RTX 4090 (nsys)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=8)
ax.set_title("On the 4090 a Spark step is only 12 % faster than a dense step", fontsize=11)
plt.tight_layout(); plt.savefig(f"{R4}/fig_step_classes_092mp.png", dpi=140); plt.close()

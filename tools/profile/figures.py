"""Figures for the S1-01 page: the render's stage bar and the per-class step bars. Reads results/S1-01/*.json, writes PNGs next to them."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results/S1-01"
st = json.load(open(f"{R}/stage-table-3090.json"))
a = st["c092_plain_totals_with_instrumented_splits"]
parts = [("loaders + save + other", a["loaders"] + a["save"] + a["refs_other"] + a["forced"] + a["sampler_other"], "#bbbbbb"), ("text encoder", a["te"], "#4c78a8"),
         ("video VAE encode", a["venc"], "#72b7b2"), ("DiT dense 1 (incl. weight upload)", a["steps"][0], "#e45756"), ("DiT dense 2", a["steps"][1], "#f58518"),
         ("DiT Spark x4", sum(a["steps"][2:]), "#54a24b"), ("video VAE decode", a["dec"], "#b279a2")]
fig, ax = plt.subplots(figsize=(11, 2.6))
left = 0
for name, v, c in parts:
    ax.barh(0, v, left=left, color=c, edgecolor="white")
    ax.text(left + v / 2, 0, f"{v:.1f}" if v > 4 else "", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    left += v
ax.set_yticks([]); ax.set_xlim(0, left); ax.set_xlabel("seconds, warm render at 0.92 MP, RTX 3090 (total %.1f s)" % left)
ax.legend([p[0] + f" {p[1]:.1f} s" for p in parts], loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, frameon=False, fontsize=8)
ax.set_title("Where one default render's 117 s go: the DiT loop is 79 %", fontsize=11)
plt.tight_layout(); plt.savefig(f"{R}/fig_stages_092mp.png", dpi=140); plt.close()

d = json.load(open(f"{R}/nsys-step1-dense-092mp.json")); s = json.load(open(f"{R}/nsys-step3-spark-092mp.json"))
groups = [("attention (Sage or Spark exact)", ["attn_sage_dense", "attn_spark_exact"], "#e45756"), ("Spark planner, routing, summaries", ["attn_spark_planner", "attn_spark_route_summary"], "#f58518"),
          ("int8 GEMMs", ["gemm_qkv", "gemm_out", "gemm_fc1", "gemm_fc2"], "#4c78a8"), ("activation quantizer", ["quantize_activations", "attn_sage_quantize"], "#72b7b2"),
          ("small ops (RoPE, norms, modulation, other)", ["qk_norm_rope", "norm", "modulation_gate_residual", "adaln", "other_elementwise_and_copies"], "#999999")]
fig, ax = plt.subplots(figsize=(9, 3.4))
for row, (name, r) in enumerate((("dense step\n19.3 s", d), ("Spark step\n12.7 s", s))):
    left = 0
    for g, keys, c in groups:
        v = sum(r["classes"].get(k, {}).get("seconds", 0) for k in keys)
        ax.barh(row, v, left=left, color=c, edgecolor="white", label=g if row == 0 else None)
        if v > 0.8:
            ax.text(left + v / 2, row, f"{v:.1f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels(["dense step\n19.3 s", "Spark step\n12.7 s"]); ax.invert_yaxis()
ax.set_xlabel("GPU kernel seconds in one DiT step, 0.92 MP, RTX 3090 (nsys)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=8)
ax.set_title("After Spark, the int8 GEMMs are the biggest part of a step", fontsize=11)
plt.tight_layout(); plt.savefig(f"{R}/fig_step_classes_092mp.png", dpi=140); plt.close()

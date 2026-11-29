"""Sums the GPU kernels of one nsys-captured DiT step by op class and joins them with the step's FLOP count.

  python3 nsys_classify.py <trace.sqlite> --rows 30310 --step-joules 5695 --out result.json

A kernel is assigned to a class by its name first (the int8 GEMM, Sage, Spark's exact kernel, the quantizer, RoPE, norms), then by the
innermost NVTX range its launch sits in (Spark's planner, routing, gather, the modulation kernels). The four GEMMs of a block are told
apart by their range, or by their place before or after the block's output projection when the range is missing (Lean attention and the
second MLP GEMM call the layer without a module hook).
"""
import argparse, bisect, json, sqlite3
from collections import defaultdict

HIDDEN, INNER, FFN, HEADS, HEAD_DIM, BLOCKS = 5376, 7168, 14336, 56, 128, 50
NAME_CLASS = {"Kernel2": "gemm", "_attn_fwd": "attn_sage_dense", "quant_per_block_int8_kernel": "attn_sage_quantize", "sol_exact_kernel": "attn_spark_exact",
              "quantize_int8_rowwise_convrot64_kernel": "quantize_activations", "rope_kernel": "qk_norm_rope", "vectorized_layer_norm_kernel": "norm",
              # [Agent] The 4090 runs SageAttention 2.2 with its sm89 CUDA kernel (int8 QK, fp8 PV) instead of the 3090 Triton kernel; its per-thread quantizers, key-mean and V transpose kernels are Sage preparation.
              "qk_int_sv_f8_attn_kernel": "attn_sage_dense", "quant_query_per_thread_int8_ke_1...": "attn_sage_quantize", "quant_key_per_thread_int8_kern_2...": "attn_sage_quantize",
              "MeanScaleKernel": "attn_sage_quantize", "TransposePadPermuteKernel": "attn_sage_quantize"}
RANGE_CLASS = {"spark_reblock": "attn_spark_planner", "spark_kernel": "attn_spark_route_summary", "spark_qkv_producer": "qk_norm_rope", "attn_spark": "attn_spark_output_gather",
               "mod_scale_shift": "modulation_gate_residual", "mod_gate": "modulation_gate_residual", "adaln": "adaln"}


def flops(rows):
    return {"gemm_qkv": 2 * rows * HIDDEN * 3 * INNER * BLOCKS, "gemm_out": 2 * rows * INNER * HIDDEN * BLOCKS, "gemm_fc1": 2 * rows * HIDDEN * 2 * FFN * BLOCKS,
            "gemm_fc2": 2 * rows * FFN * HIDDEN * BLOCKS, "attn_dense": 4 * rows * rows * HEADS * HEAD_DIM * BLOCKS}


def load(path):
    c = sqlite3.connect(path)
    kernels = c.execute("select k.correlationId, k.start, k.end, s.value, k.gridX*k.gridY*k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
    launch = {r[0]: (r[1], r[2]) for r in c.execute("select correlationId, globalTid, start from CUPTI_ACTIVITY_KIND_RUNTIME")}
    ranges = defaultdict(list)
    for start, end, text, tid in c.execute("select start, end, text, globalTid from NVTX_EVENTS where text is not null and end is not null"):
        ranges[tid].append((start, end, text))
    for r in ranges.values():
        r.sort()
    step = c.execute("select start, end from NVTX_EVENTS where text like 'dit_step%'").fetchone()
    return kernels, launch, ranges, step


def stack_at(ranges, tid, t):
    out = []
    for start, end, text in ranges.get(tid, []):
        if start > t:
            break
        if end >= t:
            out.append((start, text))
    return [text for _, text in sorted(out)]


def classify(kernels, launch, ranges):
    per_block = defaultdict(list)
    rows = []
    for corr, start, end, name, grid in kernels:
        tid, t = launch.get(corr, (None, start))
        stack = stack_at(ranges, tid, t) if tid is not None else []
        block = next((int(s[5:]) for s in stack if s.startswith("block")), None)
        labels = [s for s in stack if not s.startswith(("block", "dit_step"))]
        rows.append({"name": name, "start": start, "end": end, "grid": grid, "block": block, "labels": labels})
        per_block[block].append(rows[-1])
    for block, ks in per_block.items():
        ks.sort(key=lambda k: k["start"])
        out_start = next((k["start"] for k in ks if "gemm_out" in k["labels"] and k["name"] == "Kernel2"), None)
        for k in ks:
            cls = NAME_CLASS.get(k["name"])
            if cls == "gemm":
                label = next((l for l in reversed(k["labels"]) if l.startswith("gemm_")), None)
                if label is None:
                    label = "gemm_qkv" if out_start is not None and k["start"] < out_start else "gemm_fc2"
                cls = label
            if cls is None:
                cls = next((RANGE_CLASS[l] for l in reversed(k["labels"]) if l in RANGE_CLASS), "other_elementwise_and_copies")
            k["cls"] = cls
    return rows


def summarize(rows, step, rows_count, joules):
    wall = (step[1] - step[0]) / 1e9
    by = defaultdict(lambda: [0, 0.0])
    names = defaultdict(lambda: [0, 0.0])
    for k in rows:
        d = (k["end"] - k["start"]) / 1e9
        by[k["cls"]][0] += 1
        by[k["cls"]][1] += d
        names[k["name"]][0] += 1
        names[k["name"]][1] += d
    # [Agent] The union of kernel intervals is the time the card ran something; the rest of the step is launch gaps and waits.
    spans = sorted((k["start"], k["end"]) for k in rows)
    busy, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    busy /= 1e9
    kernel_sum = sum(v[1] for v in by.values())
    fl = flops(rows_count)
    out = {"step_wall_s": round(wall, 3), "gpu_busy_s": round(busy, 3), "kernel_sum_s": round(kernel_sum, 3), "gpu_idle_s": round(wall - busy, 3), "kernels": len(rows), "classes": {}}
    for cls, (n, t) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        e = {"kernels": n, "seconds": round(t, 3), "share_of_step_pct": round(100 * t / wall, 2)}
        if joules:
            e["joules_est"] = round(joules * t / wall, 1)
        key = "attn_dense" if cls == "attn_sage_dense" else cls
        if key in fl:
            e["tops"] = round(fl[key] / t / 1e12, 1)
            e["flops_e12"] = round(fl[key] / 1e12, 1)
        out["classes"][cls] = e
    out["top_kernels"] = [{"name": n, "count": c, "seconds": round(t, 3)} for n, (c, t) in sorted(names.items(), key=lambda kv: -kv[1][1])[:15]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--step-joules", type=float, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    kernels, launch, ranges, step = load(a.sqlite)
    res = summarize(classify(kernels, launch, ranges), step, a.rows, a.step_joules)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))

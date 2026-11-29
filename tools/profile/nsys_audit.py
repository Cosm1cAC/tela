#!/usr/bin/env python3
"""Parse nsys .sqlite export: per-kernel summary, GEMM shape breakdown, inter-kernel launch gaps, and GPU idle %."""
import json, os, sqlite3, sys
from collections import defaultdict

def load_strings(conn):
    return {row[0]: row[1] for row in conn.execute("SELECT id, value FROM StringIds")}

def short_name(name):
    if "GemmUniversal" in name or "cutlass::Kernel" in name or "cutlass::device_kernel" in name:
        if "VisitorGateGather" in name or "AuxLoad" in name:
            return "cutlass_int8_gemm_gate"
        if "Sm80EVT" in name or "Visitor" in name:
            return "cutlass_int8_gemm_evt"
        return "cutlass_gemm"
    if "attend_dense" in name:
        return "attn_dense"
    if "exact_kernel" in name:
        return "spark_exact"
    if "quantize_norm_rows" in name:
        return "quantize_norm_rows"
    if "quantize_rows" in name:
        return "quantize_rows"
    if "quantize_q" in name:
        return "spark_quantize_q"
    if "quantize_summarize_kv" in name:
        return "spark_summarize_kv"
    if "reduce_kv" in name:
        return "spark_reduce_kv"
    if "reduce_pool" in name:
        return "spark_reduce_pool"
    if "quantize_pool" in name:
        return "spark_quantize_pool"
    if "score" in name and "spark" in name:
        return "spark_route_score"
    if "select_keys" in name:
        return "spark_select_keys"
    if any(k in name for k in ("factor_kernel", "project_kernel", "root_kernel", "level_kernel", "route_kernel", "root_score_kernel")):
        return "spark_reblock"
    if "prepare" in name and "attn" in name:
        return "attn_prepare"
    if "prepare_kernel" in name and "flash" in name:
        return "flash_prepare"
    if "flash" in name and "attend" in name:
        return "flash_attend"
    if "add_scaled_rms_norm_quant" in name:
        return "vae_norm_quant"
    if "embed_and_norm0_quant" in name:
        return "vae_embed_norm0"
    if "norm" in name and "gate" in name:
        return "norm_gate"
    if "adaln" in name:
        return "adaln"
    if any(k in name for k in ("nvjet", "ampere_", "cutlass_80")) or "gemm" in name.lower():
        return "cublas_gemm"
    base = name.split("(")[0].split("::")[-1]
    return base[:48]

def analyze(sqlite_path, json_out=None):
    conn = sqlite3.connect(sqlite_path)
    strings = load_strings(conn)
    rows = conn.execute("""
        SELECT start, end, demangledName, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        ORDER BY start ASC
    """).fetchall()
    memcpys = conn.execute("""
        SELECT start, end, bytes, copyKind, streamId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        ORDER BY start ASC
    """).fetchall()

    total_kern_ns = 0
    by_tag = defaultdict(lambda: {"count": 0, "ns": 0})
    by_tag_grid = defaultdict(lambda: {"count": 0, "ns": 0})

    for start, end, d_id, s_id, gx, gy, gz, bx, by, bz, sid in rows:
        dur = end - start
        total_kern_ns += dur
        dname = strings.get(d_id, strings.get(s_id, str(d_id)))
        tag = short_name(dname)
        by_tag[tag]["count"] += 1
        by_tag[tag]["ns"] += dur
        gkey = "%s [%dx%dx%d]" % (tag, gx, gy, gz)
        by_tag_grid[gkey]["count"] += 1
        by_tag_grid[gkey]["ns"] += dur

    windows = []
    if rows:
        cur_start, cur_end = rows[0][0], rows[0][1]
        cur_events = [(rows[0][0], rows[0][1], short_name(strings.get(rows[0][2], "")), rows[0][4], rows[0][5], rows[0][6])]
        for r in rows[1:]:
            s, e = r[0], r[1]
            t = short_name(strings.get(r[2], ""))
            if s - cur_end > 50_000_000:
                windows.append((cur_start, cur_end, cur_events))
                cur_start, cur_end = s, e
                cur_events = [(s, e, t, r[4], r[5], r[6])]
            else:
                if e > cur_end: cur_end = e
                cur_events.append((s, e, t, r[4], r[5], r[6]))
        windows.append((cur_start, cur_end, cur_events))

    win_summaries = []
    for wi, (ws, we, evs) in enumerate(windows):
        span_ns = we - ws
        merged = []
        gaps = []
        ms_s, ms_e = evs[0][0], evs[0][1]
        for s, e, _, _, _, _ in evs[1:]:
            if s > ms_e:
                gaps.append(s - ms_e)
                merged.append((ms_s, ms_e))
                ms_s, ms_e = s, e
            else:
                if e > ms_e: ms_e = e
        merged.append((ms_s, ms_e))
        active_ns = sum(e - s for s, e in merged)
        idle_ns = span_ns - active_ns
        small_gaps = [g for g in gaps if g <= 1_000_000]
        big_gaps = [g for g in gaps if g > 1_000_000]
        w_tags = defaultdict(lambda: {"count": 0, "ns": 0})
        w_grid = defaultdict(lambda: {"count": 0, "ns": 0})
        for s, e, t, gx, gy, gz in evs:
            w_tags[t]["count"] += 1
            w_tags[t]["ns"] += (e - s)
            gk = "%s [%dx%dx%d]" % (t, gx, gy, gz)
            w_grid[gk]["count"] += 1
            w_grid[gk]["ns"] += (e - s)
        win_summaries.append({
            "window": wi,
            "kernels": len(evs),
            "span_ms": span_ns / 1e6,
            "active_ms": active_ns / 1e6,
            "idle_ms": idle_ns / 1e6,
            "idle_pct": 100.0 * idle_ns / max(1, span_ns),
            "launch_gap_count": len(small_gaps),
            "launch_gap_total_ms": sum(small_gaps) / 1e6,
            "launch_gap_mean_us": (sum(small_gaps) / len(small_gaps) / 1e3) if small_gaps else 0.0,
            "big_gap_count": len(big_gaps),
            "big_gap_total_ms": sum(big_gaps) / 1e6,
            "top_tags_ms": sorted([(k, v["count"], round(v["ns"]/1e6, 2)) for k, v in w_tags.items()], key=lambda x: -x[2])[:25],
            "top_grids_ms": sorted([(k, v["count"], round(v["ns"]/1e6, 2)) for k, v in w_grid.items()], key=lambda x: -x[2])[:25],
        })

    mc_by_kind = defaultdict(lambda: {"count": 0, "ns": 0, "bytes": 0})
    kind_map = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
    for s, e, b, ck, sid in memcpys:
        k = kind_map.get(ck, str(ck))
        mc_by_kind[k]["count"] += 1
        mc_by_kind[k]["ns"] += (e - s)
        mc_by_kind[k]["bytes"] += b

    print("=== NSYS AUDIT: %s ===" % sqlite_path)
    print("Total kernels: %d, Sum kernel time: %.2f ms" % (len(rows), total_kern_ns/1e6))
    print("\n--- Active Windows (separated by >50ms) ---")
    for w in win_summaries:
        if w["span_ms"] < 50.0: continue
        print("  Win %d: span=%.1fms active=%.1fms idle=%.1fms (%.2f%%) kernels=%d launch_gaps=%d(%.1fms, avg %.1fus) big_gaps=%d(%.1fms)" % (
            w["window"], w["span_ms"], w["active_ms"], w["idle_ms"], w["idle_pct"],
            w["kernels"], w["launch_gap_count"], w["launch_gap_total_ms"], w["launch_gap_mean_us"],
            w["big_gap_count"], w["big_gap_total_ms"]))
        print("   By Tag:")
        for tag, cnt, ms in w["top_tags_ms"][:18]:
            print("    %-28s: %6dx  %9.2f ms (%5.2f%%)" % (tag, cnt, ms, 100.0*ms/max(1e-6, w["span_ms"])))
        print("   By Grid:")
        for gk, cnt, ms in w["top_grids_ms"][:18]:
            print("    %-46s: %6dx  %9.2f ms (avg %7.1f us)" % (gk, cnt, ms, 1000.0*ms/max(1, cnt)))

    print("\n--- Memcpy Summary ---")
    for k, v in mc_by_kind.items():
        print("  %-6s: %6dx  %8.2f ms  %7.3f GB" % (k, v["count"], v["ns"]/1e6, v["bytes"]/1e9))

    out = {
        "sqlite": sqlite_path,
        "total_kernels": len(rows),
        "total_kernel_ms": total_kern_ns / 1e6,
        "windows": win_summaries,
        "by_tag": {k: {"count": v["count"], "ms": v["ns"]/1e6, "avg_us": v["ns"]/v["count"]/1e3} for k, v in sorted(by_tag.items(), key=lambda x: -x[1]["ns"])},
        "by_tag_grid": {k: {"count": v["count"], "ms": v["ns"]/1e6, "avg_us": v["ns"]/v["count"]/1e3} for k, v in sorted(by_tag_grid.items(), key=lambda x: -x[1]["ns"])[:40]},
        "memcpy": {k: {"count": v["count"], "ms": v["ns"]/1e6, "gb": v["bytes"]/1e9} for k, v in mc_by_kind.items()},
    }
    if json_out:
        with open(json_out, "w") as f:
            json.dump(out, f, indent=2)

if __name__ == "__main__":
    analyze(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

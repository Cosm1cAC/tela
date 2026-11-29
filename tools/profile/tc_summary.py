"""Joins tc_rates.json and tc_gemm.json with the 10 Hz card samples and writes one summary (JSON + a markdown table).

  python3 tools/profile/tc_summary.py ~/h3-engine-data/S2-04/tc --out results/S2-04/tensor-core-rates-4090
"""
import argparse, csv, json, statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def samples(path):
    rows = []
    for r in csv.reader(open(path)):
        if len(r) < 5:
            continue
        try:
            rows.append((datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(r[1]), float(r[2]), float(r[3]), r[4].strip()))
        except ValueError:
            continue
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    mma = json.load(open(d / "tc_rates.json"))
    by = defaultdict(list)
    for r in mma["runs"]:
        by[r["mode"]].append(r)
    out = {"gpu": mma["gpu"], "limit_w": mma["enforced_limit_w"], "mma_sync": {}, "gemm": {}}
    for mode, rs in by.items():
        t = [r["tops_mean"] for r in rs]
        out["mma_sync"][mode] = {"tops_mean": round(statistics.mean(t), 1), "tops_range": [min(t), max(t)], "tops_burst": round(statistics.mean(r["tops_burst"] for r in rs), 1),
                                 "sm_mhz": round(statistics.mean(r["sm_mhz_settled"] for r in rs)), "watts": round(statistics.mean(r["watts_settled"] for r in rs), 1),
                                 "tops_per_watt": round(statistics.mean(r["tops_per_watt"] for r in rs), 3), "max_temp_c": max(r["max_temp_c"] for r in rs),
                                 "joules_per_run": round(statistics.mean(r["joules"] for r in rs)), "throttle_reasons": sorted({r["throttle_reasons_or"] for r in rs})}
    g = json.load(open(d / "tc_gemm.json"))
    smi = samples(d / "tc_gemm.json.smi.csv")
    cell = defaultdict(list)
    for r in g["runs"]:
        if "tops" not in r:
            continue
        w = [s for s in smi if r["t_start"] <= s[0] <= r["t_end"]]
        cell[(r["shape"], r["arm"])].append((r["tops"], r["seconds"], statistics.mean(s[1] for s in w) if w else None, statistics.mean(s[2] for s in w) if w else None))
    for (shape, arm), v in cell.items():
        tops = [x[0] for x in v]
        out["gemm"].setdefault(arm, {})[shape] = {"tops": round(statistics.mean(tops), 1), "range": [round(min(tops), 1), round(max(tops), 1)], "ms": round(1e3 * statistics.mean(x[1] for x in v), 2),
                                                  "sm_mhz": round(statistics.mean(x[2] for x in v)) if v[0][2] else None, "watts": round(statistics.mean(x[3] for x in v), 1) if v[0][3] else None}
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    lines = ["| mma.sync (register operands) | TOPS | range | burst (1st launch) | SM MHz | W | TOPS/W | throttle |", "|---|---:|---|---:|---:|---:|---:|---|"]
    for m, v in out["mma_sync"].items():
        lines.append(f"| {m} | {v['tops_mean']} | {v['tops_range'][0]}-{v['tops_range'][1]} | {v['tops_burst']} | {v['sm_mhz']} | {v['watts']} | {v['tops_per_watt']} | {','.join(v['throttle_reasons'])} |")
    shapes = list(next(iter(out["gemm"].values())))
    lines += ["", "| GEMM at 30,310 rows (TOPS) | " + " | ".join(shapes) + " | clock MHz / W |", "|---|" + "---:|" * len(shapes) + "---|"]
    for arm, v in out["gemm"].items():
        clk = statistics.mean(x["sm_mhz"] for x in v.values()); w = statistics.mean(x["watts"] for x in v.values())
        lines.append(f"| {arm} | " + " | ".join(f"{v[s]['tops']:.0f}" for s in shapes) + f" | {clk:.0f} / {w:.0f} |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Turns one hold's raw files (events.jsonl, render.json per render, smi.csv) into per-render stage tables, card state and bit-identity checks.

  python3 tools/profile/analyze.py <hold dir> --out results/S1-01/<name>.json
"""
import argparse, csv, json, statistics, sys
from datetime import datetime
from pathlib import Path


def load_events(hold):
    return [json.loads(l) for l in open(hold / "events.jsonl") if l.strip()]


def load_smi(hold):
    rows = []
    for r in csv.reader(open(hold / "smi.csv")):
        if len(r) < 8:
            continue
        try:
            t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append({"t": t, "sm_mhz": float(r[1]), "mem_mhz": float(r[2]), "watts": float(r[3]), "temp": float(r[4]), "mem_mib": float(r[5]), "util": float(r[6]), "throttle": r[7].strip()})
        except ValueError:
            continue
    return rows


def window(rows, a, b):
    w = [r for r in rows if a <= r["t"] <= b]
    if not w:
        return None
    return {"samples": len(w), "sm_mhz_mean": round(statistics.mean(r["sm_mhz"] for r in w), 1), "sm_mhz_min": min(r["sm_mhz"] for r in w), "watts_mean": round(statistics.mean(r["watts"] for r in w), 1),
            "watts_max": max(r["watts"] for r in w), "temp_max": max(r["temp"] for r in w), "mem_mib_max": max(r["mem_mib"] for r in w), "throttle_codes": sorted({r["throttle"] for r in w})}


def analyze(hold):
    ev, smi = load_events(hold), load_smi(hold)
    starts = [e for e in ev if e["ev"] == "render_start"]
    ends = {e["label"]: e for e in ev if e["ev"] == "render_end"}
    out = []
    for s in starts:
        label = s["label"]
        if label not in ends:
            continue
        a, b = s["wall"], ends[label]["wall"]
        mine = [e for e in ev if a <= e["wall"] <= b]
        render = json.load(open(hold / label / "render.json"))
        stages, steps = {}, []
        for e in mine:
            if e["ev"] == "stage":
                key = e["name"] + (":" + e["model"] if "model" in e else "")
                if e["name"] == "load_models":
                    key = "load_models"
                d = stages.setdefault(key, {"calls": 0, "seconds": 0.0, "joules": 0.0})
                d["calls"] += 1; d["seconds"] += e["dt"]; d["joules"] += e["joules"]
            elif e["ev"] == "step":
                steps.append(e)
        latent = next((e for e in mine if e["ev"] == "latent"), {})
        frames = next((e for e in mine if e["ev"] == "frames"), {})
        step_rows = [{"step": e["step"], "sigma": round(e["sigma"], 4), "seconds": round(e["dt"], 3), "joules": round(e["joules"], 1), "watts_avg": round(e["joules"] / e["dt"], 1),
                      "card": window(smi, a if False else e["wall"] - e["dt"], e["wall"]), "mem": e.get("mem"), "blocks_on_gpu": e.get("blocks_on_gpu"), "seq_len": e.get("seq_len"), "rows": e.get("rows")} for e in steps]
        out.append({"label": label, "wall_s": round(render["wall_s"], 2), "nodes": render["nodes"], "stages": {k: {"calls": v["calls"], "seconds": round(v["seconds"], 3), "joules": round(v["joules"], 1)} for k, v in stages.items()},
                    "steps": step_rows, "dit_seconds": round(sum(e["dt"] for e in steps), 3), "dit_joules": round(sum(e["joules"] for e in steps), 1),
                    "final_latent_sha256": latent.get("sha256"), "frames_float_sha256": frames.get("float_sha256"), "frames_file_sha256": frames.get("file_sha256"),
                    "frame_sha256": frames.get("frame_sha256"), "card_whole_render": window(smi, a, b)})
    return out


def spread(values):
    m = statistics.mean(values)
    return {"mean": round(m, 3), "min": round(min(values), 3), "max": round(max(values), 3), "range_pct": round(100 * (max(values) - min(values)) / m, 2) if m else None,
            "std_pct": round(100 * statistics.pstdev(values) / m, 2) if m and len(values) > 1 else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hold")
    ap.add_argument("--out")
    ap.add_argument("--warm", nargs="*", help="labels used for the A/A spread (default: every render but the first)")
    a = ap.parse_args()
    runs = analyze(Path(a.hold))
    warm = [r for r in runs if (r["label"] in a.warm if a.warm else r is not runs[0])]
    res = {"runs": runs}
    if len(warm) >= 2:
        keys = sorted({k for r in warm for k in r["stages"]})
        res["aa_spread_stages"] = {k: spread([r["stages"][k]["seconds"] for r in warm if k in r["stages"]]) for k in keys}
        res["aa_spread_wall"] = spread([r["wall_s"] for r in warm])
        res["aa_spread_dit"] = spread([r["dit_seconds"] for r in warm])
        res["aa_spread_step"] = {str(i): spread([r["steps"][i]["seconds"] for r in warm if len(r["steps"]) > i]) for i in range(len(warm[0]["steps"]))}
        res["aa_spread_dit_joules"] = spread([r["dit_joules"] for r in warm])
    hashes = {r["label"]: (r["final_latent_sha256"], r["frames_float_sha256"], r["frames_file_sha256"]) for r in runs}
    res["bit_identity"] = {"final_latent_all_equal": len({h[0] for h in hashes.values()}) == 1, "frames_float_all_equal": len({h[1] for h in hashes.values()}) == 1,
                           "frames_file_all_equal": len({h[2] for h in hashes.values()}) == 1, "hashes": hashes}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    for r in runs:
        print(r["label"], "wall", r["wall_s"], "dit", r["dit_seconds"], "J", r["dit_joules"], {k: v["seconds"] for k, v in r["stages"].items()})
    print(json.dumps(res.get("bit_identity", {}).get("final_latent_all_equal")), json.dumps(res["bit_identity"]["frames_float_all_equal"]))

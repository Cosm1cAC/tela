"""Stage table of the default render from one hold's analysis (analyze.py output) - the S1-01 recipe.

  python3 tools/profile/stage_table.py results/S2-04/stage-table-4090.json --warm05 c05-r2 c05-r3 c05-r4 --r092 c092-r1 --plain092 c092-plain --out results/S2-04/stage-table-4090-rows.json

0.92 MP: the plain render gives the totals (node times from the server, no lab timers), the instrumented render gives the splits (text encoder, video VAE encode, the DiT steps).
0.5 MP: the mean of the warm renders with the lab's two dump nodes taken out. Rows sum to the wall time; the check is written in the file.
"""
import argparse, json, statistics

BIG = {"21": "refs", "72": "forced", "27": "main", "30": "dec", "32": "save"}
LAB = {"900", "901", "902"}


def node_seconds(run):
    out = {"loaders": 0.0, "refs": 0.0, "forced": 0.0, "main": 0.0, "dec": 0.0, "save": 0.0, "lab": 0.0}
    for n in run["nodes"]:
        if n["node"] in LAB:
            out["lab"] += n["seconds"]
        else:
            out[BIG.get(n["node"], "loaders")] += n["seconds"]
    return out


def split(run):
    st = run["stages"]
    return {"te": st["text_encode"]["seconds"], "venc": st["vae_encode:MiniMaxH3VideoVAE"]["seconds"], "te_j": st["text_encode"]["joules"], "venc_j": st["vae_encode:MiniMaxH3VideoVAE"]["joules"],
            "dec_j": st["vae_decode_tiled:MiniMaxH3VideoVAE"]["joules"], "steps": [s["seconds"] for s in run["steps"]], "steps_j": [s["joules"] for s in run["steps"]]}


def table(nodes, sp, wall):
    refs_other = nodes["refs"] - sp["te"] - sp["venc"]
    dit = sum(sp["steps"])
    rows = {"loaders": nodes["loaders"], "text encoder": sp["te"], "video VAE encode": sp["venc"], "references, other": refs_other, "forced audio": nodes["forced"],
            "DiT step 1 (dense)": sp["steps"][0], "DiT step 2 (dense)": sp["steps"][1], "DiT steps 3-6 (Spark)": sum(sp["steps"][2:]), "sampler, other": nodes["main"] - dit,
            "video VAE decode": nodes["dec"], "save": nodes["save"]}
    total = sum(rows.values())
    return {"rows_s": {k: round(v, 2) for k, v in rows.items()}, "sum_s": round(total, 2), "wall_s": round(wall, 2), "sum_vs_wall_pct": round(100 * (total - wall) / wall, 2),
            "dit_s": round(dit, 2), "dit_share_pct": round(100 * dit / wall, 1), "steps_s": [round(s, 3) for s in sp["steps"]], "steps_j": [round(j) for j in sp["steps_j"]],
            "te_j": round(sp["te_j"]), "venc_j": round(sp["venc_j"]), "dec_j": round(sp["dec_j"]), "dit_j": round(sum(sp["steps_j"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("--warm05", nargs="+", required=True)
    ap.add_argument("--r092", required=True)
    ap.add_argument("--plain092", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {r["label"]: r for r in json.load(open(a.analysis))["runs"]}
    out = {}
    # [Agent] 0.92 MP: totals from the plain render, splits from the instrumented one; the plain render's DiT is the instrumented render's steps (the two main-pass node times differ by < 1 %).
    plain, inst = runs[a.plain092], runs[a.r092]
    out["0.92 MP"] = table(node_seconds(plain), split(inst), plain["wall_s"])
    out["0.92 MP"]["main_pass_plain_s"] = round(node_seconds(plain)["main"], 2)
    out["0.92 MP"]["main_pass_instrumented_s"] = round(node_seconds(inst)["main"], 2)
    each = []
    for label in a.warm05:
        r = runs[label]
        nodes = node_seconds(r)
        each.append(table(nodes, split(r), r["wall_s"] - nodes["lab"]))
    mean = lambda f: statistics.mean(f(t) for t in each)
    out["0.5 MP"] = {"renders": a.warm05, "rows_s": {k: round(mean(lambda t: t["rows_s"][k]), 2) for k in each[0]["rows_s"]}, "wall_s_without_dump_nodes": round(mean(lambda t: t["wall_s"]), 2),
                     "sum_s": round(mean(lambda t: t["sum_s"]), 2), "sum_vs_wall_pct": round(mean(lambda t: t["sum_vs_wall_pct"]), 2), "dit_s": round(mean(lambda t: t["dit_s"]), 2),
                     "steps_s": [round(mean(lambda t, i=i: t["steps_s"][i]), 3) for i in range(6)], "steps_j": [round(mean(lambda t, i=i: t["steps_j"][i])) for i in range(6)]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

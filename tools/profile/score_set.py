"""Scores the renders of a hold with eval/score (L4) and, for seed sets, the seed band: relative L2 of the final video latent between baseline seeds.

  python3 tools/profile/score_set.py <hold dir> --out results/S2-04/<name>.json [--clips crush,aqm] [--seeds 1001,1002,1003]

A render dir is <hold>/<clip>-s<seed>/ (frames.mkv, final_latent.safetensors). Sources and the picture come from the 4090's input folders.
"""
import argparse, itertools, json, os, sys
from pathlib import Path
import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval" / "score"))
import score as sc

DATA = Path(os.environ.get("H3_DATA", str(Path.home() / "h3-engine-data"))) / os.environ.get("H3_ID", "S2-04")


def video(path):
    with safe_open(path, "pt") as f:
        return f.get_tensor("video").float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", default="crush,aqm")
    ap.add_argument("--seeds", default="1001,1002,1003")
    a = ap.parse_args()
    hold, seeds, out = Path(a.hold), [int(s) for s in a.seeds.split(",")], {}
    for clip in a.clips.split(","):
        scores, lat = {}, {}
        for s in seeds:
            d = hold / f"{clip}-s{s}"
            # [Agent] The scorer caches each video's face track next to the video; the source clip's track is shared by every render of the clip.
            scores[s] = sc.score(str(d / "frames.mkv"), str(DATA / "sources" / f"{clip}-source.mp4"), str(DATA / "input" / "soi-face.png"))
            lat[s] = video(d / "final_latent.safetensors")
        rel = lambda x, y: float((x - y).norm() / y.norm())
        out[clip] = {"scores": scores, "seed_band": {f"{x}-{y}": rel(lat[x], lat[y]) for x, y in itertools.combinations(seeds, 2)}}
        print(clip, json.dumps(out[clip]["seed_band"]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

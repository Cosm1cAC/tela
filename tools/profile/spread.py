"""The "same quality" spread between two renders of one clip that differ in one accepted numeric change.

  python3 spread.py --a <render dir A> --b <render dir B> [--b2 <rerun of B>] --out results/S1-01/spread-3090 --source clip-source.mp4 --picture soi-face.png

A render dir holds dump/step<i>/block<b>.safetensors, dump/step<i>/inputs.safetensors, final_latent.safetensors and frames.mkv (hold.py's layout).
Reports, in this order of the eval ladder:
- L1: relative L2 of each dumped block's output between the runs, per block and step (step 0 starts from identical inputs, so it is the kernel effect alone);
- L2: relative L2 of the latent entering each step and of the final latent;
- L3: per-frame PSNR and SSIM of the decoded frames, and whether B reproduces itself;
- L4: the identity, sharpness, pose, facing and mouth scores of both renders;
- a contact sheet (A, B, and their difference times 8) at six moments.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "eval" / "score"))


def tensors(path, keys=None):
    with safe_open(path, "pt") as f:
        return {k: f.get_tensor(k) for k in (keys or f.keys())}


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / a.norm().clamp(min=1e-30))


def row_types(x_a, x_b, segments):
    return {kind: rel_l2(x_a[s:e], x_b[s:e]) for s, e, kind in segments}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--b2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--picture", required=True)
    ap.add_argument("--segments-key", default="crush-05mp")
    ap.add_argument("--segments", help="json of [start, stop, kind] segments of the packed rows (rows.json entry)")
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)
    seg_json = json.load(open(a.segments)) if a.segments else None
    if seg_json is not None and "segments" not in seg_json:
        seg_json = seg_json[a.segments_key]
    segs = [(s["start"], s["stop"], s["kind"]) for s in seg_json["segments"]] if seg_json else None
    res = {"a": str(A), "b": str(B)}

    l1 = {}
    for block_file in sorted((A / "dump").glob("step*/block*.safetensors")):
        step, block = block_file.parent.name, block_file.stem
        other = B / "dump" / step / block_file.name
        if not other.exists():
            continue
        xa, xb = tensors(block_file, ["x_in", "x_out"]), tensors(other, ["x_in", "x_out"])
        entry = {"x_in_rel_l2": rel_l2(xa["x_in"], xb["x_in"]), "x_out_rel_l2": rel_l2(xa["x_out"], xb["x_out"]), "x_out_bit_equal_pct": float((xa["x_out"] == xb["x_out"]).float().mean() * 100)}
        if segs and block == "block49":
            entry["x_out_rel_l2_by_row_type"] = row_types(xa["x_out"], xb["x_out"], segs)
        l1[f"{step}/{block}"] = entry
    res["L1_blocks"] = l1

    l2 = {}
    for inp in sorted((A / "dump").glob("step*/inputs.safetensors")):
        other = B / "dump" / inp.parent.name / "inputs.safetensors"
        ta, tb = tensors(inp, ["video", "audio"]), tensors(other, ["video", "audio"])
        l2[f"latent entering {inp.parent.name}"] = {"video_rel_l2": rel_l2(ta["video"], tb["video"]), "audio_rel_l2": rel_l2(ta["audio"], tb["audio"])}
    fa, fb = tensors(A / "final_latent.safetensors"), tensors(B / "final_latent.safetensors")
    l2["final latent (after step 6)"] = {"video_rel_l2": rel_l2(fa["video"], fb["video"]), "audio_rel_l2": rel_l2(fa["audio"], fb["audio"])}
    res["L2_latents"] = l2

    import l3
    fr_a, fr_b = l3.frames(str(A / "frames.mkv")), l3.frames(str(B / "frames.mkv"))
    res["L3_pixels"] = l3.compare(fr_a, fr_b)
    n = res["L3_pixels"]["frames"]
    mse = np.array([np.mean((fr_a[i].astype(np.float64) - fr_b[i].astype(np.float64)) ** 2) for i in range(n)])
    res["L3_pixels"]["psnr_per_frame"] = [round(float(10 * np.log10(255.0 ** 2 / max(m, 1e-12))), 2) for m in mse]
    if a.b2:
        fr_b2 = l3.frames(str(Path(a.b2) / "frames.mkv"))
        res["B_reproduces_itself"] = {"frames_identical": bool(all(np.array_equal(x, y) for x, y in zip(fr_b, fr_b2))),
                                      "final_latent_identical": all(torch.equal(x, y) for x, y in zip(tensors(B / "final_latent.safetensors").values(), tensors(Path(a.b2) / "final_latent.safetensors").values()))}

    import score
    res["L4"] = {"A": score.score(str(A / "frames.mkv"), a.source, a.picture), "B": score.score(str(B / "frames.mkv"), a.source, a.picture)}

    import cv2
    times = [0.4, 1.0, 1.6, 2.2, 2.8]
    idx = [min(int(t * 24), n - 1) for t in times]
    w = 270
    def thumb(f):
        return cv2.resize(f, (w, int(f.shape[0] * w / f.shape[1])), interpolation=cv2.INTER_AREA)
    rows = []
    for name, fr in (("A: today (Sage dense + Spark)", fr_a), ("B: dense steps on PyTorch SDPA", fr_b)):
        rows.append(np.hstack([thumb(fr[i]) for i in idx]))
    diff = [np.clip(np.abs(fr_a[i].astype(np.int16) - fr_b[i].astype(np.int16)) * 8, 0, 255).astype(np.uint8) for i in idx]
    rows.append(np.hstack([thumb(d) for d in diff]))
    sheet = np.vstack(rows)
    cv2.imwrite(a.out + "-contact.png", sheet)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps({"L2": res["L2_latents"], "L3": {k: res["L3_pixels"][k] for k in ("psnr_min", "psnr_mean", "ssim_min", "ssim_mean")}}, indent=1))


if __name__ == "__main__":
    main()

"""Writes a manifest of a dump folder: every file with its size, sha256, and for safetensors the tensors' names, shapes and dtypes.

  python3 dump_manifest.py <dir> [<dir> ...] --out results/S1-01/dumps.json
"""
import argparse, hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from safetensors import safe_open


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path):
    e = {"path": str(path), "bytes": os.path.getsize(path), "sha256": sha(path)}
    if path.suffix == ".safetensors":
        with safe_open(path, "pt") as f:
            e["tensors"] = {k: {"shape": list(f.get_slice(k).get_shape()), "dtype": f.get_slice(k).get_dtype()} for k in f.keys()}
            e["meta"] = {k: json.loads(v) for k, v in (f.metadata() or {}).items() if k != "mod_segments"}
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(p for d in a.dirs for p in Path(d).rglob("*") if p.is_file() and not p.name.endswith(".off"))
    with ThreadPoolExecutor(8) as ex:
        entries = list(ex.map(entry, files))
    out = {"total_bytes": sum(e["bytes"] for e in entries), "files": entries}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(entries)} files, {out['total_bytes'] / 2**30:.1f} GiB")

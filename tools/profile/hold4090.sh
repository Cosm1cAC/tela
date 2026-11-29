#!/usr/bin/env bash
# One hold on the 4090: takes the machine lock, pins the server to cores 0-7,16-23, runs the plan (our own server on :8194, stopped inside hold.py).
#   bash tools/profile/hold4090.sh tools/profile/plans/a1.json
set -u
export H3_COMFY=$HOME/ComfyUI H3_DATA=$HOME/h3-engine-data H3_ID=S2-04 H3_PORT=8194 TMPDIR=$HOME/h3-engine-data/tmp ARCFACE_ONNX=$HOME/h3-engine-data/S2-04/insightface/w600k_r50.onnx
export PATH=/usr/local/cuda/bin:$PATH
cd "$(dirname "$0")/../.."
exec flock $HOME/inkling-lab/gpu.lock taskset -c 0-7,16-23 $HOME/ComfyUI/.venv/bin/python tools/profile/hold.py "$1"

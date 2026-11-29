#!/usr/bin/env bash
# Tensor-core rates of the 4090 in one hold: mma.sync microbenchmark, then GEMMs at the DiT shapes. Output in ~/h3-engine-data/S2-04/tc/.
set -eu
export PATH=/usr/local/cuda/bin:$PATH TMPDIR=$HOME/h3-engine-data/tmp
cd "$(dirname "$0")/../.."
OUT=$HOME/h3-engine-data/S2-04/tc; mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw.instant,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 100 > "$OUT/rates.smi.csv" &
SMI=$!
flock $HOME/inkling-lab/gpu.lock taskset -c 0-7,16-23 bash -c "$HOME/h3-engine-data/tmp/tc_rates 3 > $OUT/tc_rates.json 2> $OUT/tc_rates.err; $HOME/ComfyUI/.venv/bin/python tools/profile/tc_gemm.py --out $OUT/tc_gemm.json > $OUT/tc_gemm.log 2>&1"
kill $SMI

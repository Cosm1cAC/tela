"""GEMM-level rates of one card at the DiT's real shapes: INT8 (torch._int_mm), FP8 e4m3 with FP32 accumulate and with fast accumulate (torch._scaled_mm), BF16.

  flock ~/inkling-lab/gpu.lock <ComfyUI venv python> tools/profile/tc_gemm.py --out tc_gemm.json

Rows are the 0.92 MP layout (30,310). Each GEMM runs `--iters` times back to back after a warm-up; the clock, power and temperature are sampled by nvidia-smi
at 10 Hz into the file beside the output (the runs carry their wall-clock start and end for the join).
"""
import argparse, json, subprocess, time
import torch

SHAPES = {"qkv 5376->21504": (5376, 21504), "out 7168->5376": (7168, 5376), "fc1 5376->28672": (5376, 28672), "fc2 14336->5376": (14336, 5376)}


def timed(fn, iters):
    fn(); fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.time(); e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters / 1e3, t0, time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=30310)
    ap.add_argument("--iters", type=int, default=60)
    a = ap.parse_args()
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw.instant,temperature.gpu,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                           stdout=open(a.out + ".smi.csv", "w"))
    torch.manual_seed(0)
    results = []
    # [Agent] Every kernel type runs on every shape in two passes, the second in reverse order, so thermal drift touches each type on both sides.
    plan = [(name, shape) for name, shape in SHAPES.items()]
    for pas, order in enumerate([plan, plan[::-1]]):
        for name, (k, n) in order:
            m = a.rows
            x8 = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
            w8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
            xf = (torch.randn(m, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
            wf = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
            xb, wb = torch.randn(m, k, device="cuda", dtype=torch.bfloat16), torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
            one = torch.tensor(1.0, device="cuda")
            arms = {"int8 (torch._int_mm)": lambda: torch._int_mm(x8, w8.t()),
                    "fp8 e4m3, fp32 accumulate (_scaled_mm)": lambda: torch._scaled_mm(xf, wf.t(), one, one, out_dtype=torch.bfloat16, use_fast_accum=False),
                    "fp8 e4m3, fast accumulate (_scaled_mm)": lambda: torch._scaled_mm(xf, wf.t(), one, one, out_dtype=torch.bfloat16, use_fast_accum=True),
                    "bf16 (torch matmul)": lambda: xb @ wb.t()}
            for label, fn in arms.items():
                try:
                    sec, t0, t1 = timed(fn, a.iters)
                except Exception as error:
                    results.append({"shape": name, "arm": label, "pass": pas, "error": str(error)[:200]}); continue
                results.append({"shape": name, "arm": label, "pass": pas, "rows": m, "seconds": sec, "tops": 2 * m * k * n / sec / 1e12, "t_start": t0, "t_end": t1})
                print(name, label, f"{sec * 1e3:.2f} ms {2 * m * k * n / sec / 1e12:.0f} TOPS", flush=True)
            del x8, w8, xf, wf, xb, wb
            torch.cuda.empty_cache()
    smi.terminate(); smi.wait()
    json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

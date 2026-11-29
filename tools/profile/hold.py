"""One GPU hold: starts our own ComfyUI, runs the renders of a plan in order, stops the server. Run it only inside gpu-run:

  gpu-run S1-01 <label> -- python3 tools/profile/hold.py plans/<name>.json

A plan is JSON: {"hold": "h1", "server_args": [...], "renders": [{"label": ..., "graph": "crush-05mp", "trace": {...}, "dump_frames": true, "env": {...}}]}.
Every number a render makes lands in /media/zuppif/Cancro/h3-engine-data/S1-01/<hold>/<label>/ (events.jsonl, render.json, dumps) next to the
card's clocks, power and temperature sampled at 10 Hz (smi.csv). The server is started and stopped by this script and nothing else.
"""
import asyncio, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
import render as rr

# [Agent] Paths, port and student id come from the environment so the same script runs on the 3090 (defaults, S1-01) and on the 4090 (S2-04 sets all four).
COMFY = Path(os.environ.get("H3_COMFY", "/media/zuppif/Cancro/ComfyUI"))
DATA = Path(os.environ.get("H3_DATA", "/media/zuppif/Cancro/h3-engine-data"))
PORT = int(os.environ.get("H3_PORT", "8189"))
ID = os.environ.get("H3_ID", "S1-01")
# [Agent] Port of a renderer someone else keeps running on this card. The hold needs its queue empty, then asks it to give its weights back (/free) and records what it still holds.
RESIDENT_PORT = os.environ.get("H3_RESIDENT_PORT")
MIN_AVAILABLE_GB = float(os.environ.get("H3_MIN_AVAILABLE_GB", "0"))


def wait_ready(server, proc, limit=420):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://{server}/system_stats", timeout=2).read()
            return time.time() - t0
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not come up")


def main():
    plan = json.load(open(sys.argv[1]))
    hold = plan["hold"]
    out = DATA / ID / hold
    out.mkdir(parents=True, exist_ok=True)
    server = f"127.0.0.1:{PORT}"
    yaml = DATA / ID / "extra_paths.yaml"
    yaml.write_text(f"h3lab:\n  custom_nodes: {REPO / 'comfy' / 'lab'}\n")
    env = dict(os.environ, TMPDIR=str(DATA / "tmp"), H3LAB_EVENTS=str(out / "events.jsonl"), PYTHONUNBUFFERED="1", **plan.get("server_env", {}))
    cmd = [str(COMFY / ".venv/bin/python"), "main.py", "--use-sage-attention", "--reserve-vram", "0.5", "--enable-triton-backend", "--port", str(PORT),
           "--listen", "127.0.0.1", "--dont-print-server", "--disable-auto-launch", "--input-directory", str(DATA / ID / "input"),
           "--output-directory", str(out / "outputs"), "--temp-directory", str(DATA / "tmp" / "comfy-temp"), "--extra-model-paths-config", str(yaml),
           *plan.get("server_args", [])]
    if plan.get("nsys"):
        # [Agent] The server runs under nsys, but only the DiT steps the trace node brackets with cudaProfilerStart/Stop are recorded, one report per bracket.
        (out / "nsys").mkdir(exist_ok=True)
        cmd = ["nsys", "profile", "-t", "cuda,nvtx", "--capture-range=cudaProfilerApi", f"--capture-range-end=repeat:{plan['nsys']}", "--cuda-memory-usage=false",
               "--force-overwrite=true", "-o", str(out / "nsys" / "trace"), *cmd]
    # [Agent] The queue and the card are checked first: if another job is on the card, the hold stops before it loads a single weight.
    if RESIDENT_PORT:
        resident = f"http://127.0.0.1:{RESIDENT_PORT}"
        queue = json.load(urllib.request.urlopen(f"{resident}/queue", timeout=10))
        if queue["queue_running"] or queue["queue_pending"]:
            raise SystemExit(f"the renderer on :{RESIDENT_PORT} has jobs: {len(queue['queue_running'])} running, {len(queue['queue_pending'])} pending")
        urllib.request.urlopen(urllib.request.Request(f"{resident}/free", json.dumps({"unload_models": True, "free_memory": True}).encode(), {"Content-Type": "application/json"}), timeout=60).read()
        time.sleep(5)
    # [Agent] The driver frees a stopped server's memory a few seconds after the process is gone, so a hold that starts right after another one waits up to 40 s for the card to empty before it calls it busy.
    for _ in range(40):
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        if not apps or RESIDENT_PORT:
            break
        time.sleep(1)
    (out / "gpu_apps_before.txt").write_text(apps + "\n")
    meminfo = dict(line.split(":") for line in open("/proc/meminfo"))
    available_gb = int(meminfo["MemAvailable"].split()[0]) / 1048576
    (out / "ram_before.txt").write_text(f"MemAvailable {available_gb:.1f} GB\n")
    print(f"card apps after /free: {apps or 'none'}; RAM available {available_gb:.1f} GB", flush=True)
    if apps and not RESIDENT_PORT:
        raise SystemExit(f"card is in use: {apps}")
    # [Agent] The 32B text encoder is staged in RAM, so a server that starts with too little free memory would push the other renderer's pages out or get a process killed. Stop first.
    if available_gb < MIN_AVAILABLE_GB:
        raise SystemExit(f"only {available_gb:.1f} GB of RAM available, the hold needs {MIN_AVAILABLE_GB:.0f}")
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw.instant,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active",
                            "--format=csv,noheader,nounits", "-lms", "100"], stdout=open(out / "smi.csv", "w"))
    # [Agent] PCIe traffic per second (dmon): weight streaming and the model swaps between stages show up as bursts here.
    dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "tum", "-o", "T", "-d", "1"], stdout=open(out / "dmon.txt", "w"))
    log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, cwd=COMFY, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    results = []
    try:
        print(f"server up after {wait_ready(server, proc):.0f} s", flush=True)
        for r in plan["renders"]:
            run_dir = out / r["label"]
            run_dir.mkdir(parents=True, exist_ok=True)
            api = json.load(open(REPO / "eval" / "workflow-api" / f"{r['graph']}.json"))
            # [Agent] A render may change graph inputs by node id ("patch": {"66": {"dense_backend": "sdpa"}}), the one-line way to run an A/B arm on the same server.
            for node_id, changes in r.get("patch", {}).items():
                api[node_id]["inputs"].update(changes)
            off = Path(str(out / "events.jsonl") + ".off")
            if r.get("plain"):
                # [Agent] A plain render is the saved graph as is, with the lab timers switched off by a flag file: the A/B for what the instruments cost.
                off.write_text("off")
                api[rr.SAVE]["inputs"]["filename_prefix"] = f"h3-engine/{hold}-{r['label']}"
            else:
                off.unlink(missing_ok=True)
                api = rr.instrument(api, str(run_dir), r.get("trace"), r.get("dump_latent", True), r.get("dump_frames", True), prefix=f"h3-engine/{hold}-{r['label']}")
            # [Agent] ComfyUI's default cache would skip every node of a repeated graph. /free with free_memory and no unload clears that cache and keeps the models resident: the "warm" state of a render whose inputs are new.
            urllib.request.urlopen(urllib.request.Request(f"http://{server}/free", json.dumps({"free_memory": True, "unload_models": False}).encode(), {"Content-Type": "application/json"})).read()
            time.sleep(3)
            t0 = time.time()
            try:
                res = asyncio.run(rr.render(server, api, str(out / "events.jsonl"), r["label"]))
            except RuntimeError as error:
                # [Agent] A failing arm is written down and the hold goes on with the next render: the hold's other renders are still worth their minutes.
                print(f"{r['label']}: FAILED {str(error)[:1500]}", flush=True)
                continue
            res["t_start_wall"], res["hold"], res["graph"] = t0, hold, r["graph"]
            json.dump(res, open(run_dir / "render.json", "w"), indent=1)
            results.append(res)
            print(f"{r['label']}: wall {res['wall_s']:.1f} s", flush=True)
    finally:
        # [Agent] The server is this script's own child; stopping it by its own PID leaves anyone else's process alone.
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        smi.send_signal(signal.SIGINT)
        smi.wait()
        dmon.send_signal(signal.SIGINT)
        dmon.wait()
        (out / "gpu_apps_after.txt").write_text(subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout)
    json.dump([{k: v for k, v in r.items() if k != "progress"} for r in results], open(out / "summary.json", "w"), indent=1)
    # [Agent] Short GPU jobs that need the dumps and not the server (the block replay) run here, after the server has released the card, inside the same hold.
    for cmd in plan.get("post", []):
        print("post:", " ".join(cmd), flush=True)
        subprocess.run([str(COMFY / ".venv/bin/python"), *[c.replace("$HOLD", str(out)) for c in cmd]], cwd=REPO, check=False)


if __name__ == "__main__":
    main()

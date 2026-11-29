"""CPU check: the instrumented graphs (trace, latent dump, frame dump) pass ComfyUI's validator with our lab nodes loaded. No GPU, nothing queued."""
import asyncio, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
import run_workflow as rw
import render as rr
NAMES = sys.argv[1:]
# [Agent] Same environment variables as hold.py, so the check sees the machine's own ComfyUI and input folder.
COMFY = os.environ.get("H3_COMFY", "/media/zuppif/Cancro/ComfyUI")
DATA = os.environ.get("H3_DATA", "/media/zuppif/Cancro/h3-engine-data") + "/" + os.environ.get("H3_ID", "S1-01")
oi, validate = rw.boot(COMFY)
import folder_paths, nodes
folder_paths.set_input_directory(DATA + "/input")
asyncio.get_event_loop().run_until_complete(nodes.load_custom_node(str(REPO / "comfy/lab/dump_trace.py")))
for name in NAMES:
    api = rr.instrument(json.load(open(REPO / "eval/workflow-api" / f"{name}.json")), DATA + "/check",
                        {"dump_io_steps": "0,1", "dump_full_steps": "0,2", "nsys_steps": "0"})
    ok, err, ne = validate(api)
    print(name, "VALID" if ok else "INVALID", err if not ok else "", rw.errors_text(api, ne))

"""Spark-H3's row order for a clip and size, computed on the CPU from ComfyUI's layout and Spark's own function.

  cpu-run <comfyui python> spark_layout.py <api.json> <out.safetensors>

The Q, K, V and attention-output tensors of a Spark step are in this order: `permutation` lists, for each row of the Spark layout, the row of
the native packed sequence it came from. The first `video_tokens` rows are Spark's sparse domain (guide video and target video rows, sorted
on one grid); the rest are the exact rows (text, sheet, sound), in native order.
"""
import json, sys
sys.path.insert(0, "/media/zuppif/Cancro/h3-engine/work/S1-01/tools/profile")
sys.path.insert(0, "/media/zuppif/Cancro/ComfyUI/custom_nodes/ComfyUI-Spark-H3")
graph, out = sys.argv[1], sys.argv[2]
import rows as R
import torch
from safetensors.torch import save_file
import comfyui_nodes as spark

api = json.load(open(graph))
r = R.rows(api)
lay = R.rows.last_layout
sl = spark._make_ref_target_spark_layout(lay, lay.seq_len, torch.device("cpu"))
save_file({"permutation": sl.permutation.to(torch.int32), "inverse_permutation": sl.inverse_permutation.to(torch.int32)}, out,
          metadata={"video_tokens": str(sl.video_tokens), "sequence_length": str(sl.sequence_length), "grid": json.dumps(list(sl.grid)), "segments": json.dumps(r["segments"])})
print(out, "rows", lay.seq_len, "sparse rows", sl.video_tokens, "grid", sl.grid)

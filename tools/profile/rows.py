"""Row counts per segment of the packed sequence for the default render, from ComfyUI's own node code and tokenizer (CPU, no weights).

  cpu-run /media/zuppif/Cancro/ComfyUI/.venv/bin/python rows.py <api.json>... --out rows.json

Reads each API graph, builds the references the way MiniMaxH3ReferenceToVideo does (the VAE and the text model are stubs that only
return the right shapes), and prints the PackedLayout's segment table. The text segment is the real token count: the prompt's
tokens, the picture and video labels, and the vision pads of the sheet and of the guide's 2 fps frame pairs.
"""
import json, math, sys
from pathlib import Path

COMFY = "/media/zuppif/Cancro/ComfyUI"
sys.path.insert(0, COMFY)
sys.argv, argv = [sys.argv[0], "--cpu"], sys.argv[1:]
import torch
import comfy.options
comfy.options.enable_args_parsing()
from comfy_extras import nodes_minimax_h3 as h3
from comfy.ldm.minimax.model import PackedLayout
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from comfy.text_encoders.qwen_vl import smart_resize


class StubVae:
    # [Agent] The real encoder maps (t, H, W) pixels to (1 + (t - 1) / 4 packed as 5 per 17 frames, H/16, W/16) latents; only the shape matters for row counts.
    def encode(self, x):
        t, h, w = x.shape[0], x.shape[1], x.shape[2]
        return torch.zeros(1, 24, h3.video_latent_t(t) if t > 1 else 1, h // 16, w // 16)


class StubAudioVae:
    audio_sample_rate = 32000

    def encode(self, wave):
        # [Agent] Calibrated on a real run: a 97,600-sample clip gave 121 latent frames, one fewer than length / 800.
        return torch.zeros(1, 32, 2, wave.shape[1] // 800 - 1)


class StubClip:
    def __init__(self):
        self.tok = MiniMaxH3Tokenizer()

    def tokenize(self, prompt, minimax_ref_items=None):
        return self.tok.tokenize_with_weights(prompt, minimax_ref_items=minimax_ref_items)

    def encode_from_tokens_scheduled(self, tokens):
        entries = tokens["qwen3vl_32b"][0]
        n, vision = 0, []
        for e, _ in entries:
            if isinstance(e, dict):
                d = e["data"]
                if e.get("minimax_video_block"):
                    hb, wb = smart_resize(d.shape[1], d.shape[2], 32, 3136, 12845056)
                else:
                    hb, wb = smart_resize(d.shape[1], d.shape[2], 32, 3136, 12845056)
                vision.append((hb // 32) * (wb // 32))
                n += vision[-1]
            else:
                n += 1
        return [[torch.zeros(1, n, 4), {"vision_rows": vision, "text_len": n}]]


def rows(api, clip_len_frames=73, clip_audio_s=73 / 24):
    node = lambda t: next(n for n in api.values() if n["class_type"] == t)
    ref = node("MiniMaxH3ReferenceToVideo")["inputs"]
    out = next(n for n in api.values() if n["_meta"]["title"] == "Output size")["inputs"]
    gfeed = next(n for n in api.values() if n["_meta"]["title"] == "Guide feed")
    gsize = next(n for n in api.values() if n["_meta"]["title"] == "Guide feed size (half)")["inputs"]
    import subprocess
    guide_name = api[next(n for n in api if api[n]["class_type"] == "VHS_LoadVideo")]["inputs"]["video"]
    src_w, src_h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
                                                     f"/media/zuppif/Cancro/h3-engine-data/S1-01/input/{guide_name}"], text=True).strip().split("x"))
    ow, oh = h3.__dict__.get("_x", None) or fit(src_w, src_h, out["megapixels"], out["multiple"])
    gw, gh = fit(src_w, src_h, gsize["megapixels"], gsize["multiple"])
    prompt = api[ref["prompt"][0]]["inputs"]["value"]
    sheet = torch.zeros(1, 3544, 2836, 3)
    guide = torch.zeros(clip_len_frames, gh, gw, 3)
    audio = {"waveform": torch.zeros(1, 2, 146400), "sample_rate": 48000}
    ex = h3.MiniMaxH3ReferenceToVideo.execute
    h3.node_helpers.conditioning_set_values = lambda cond, vals: [[cond[0][0], dict(cond[0][1], **vals)]]
    res = ex(StubClip(), prompt, ow, oh, clip_len_frames, "match", StubVae(), StubAudioVae(),
             ref_images={"ref_image_0": sheet}, ref_videos={"ref_video_0": guide}, ref_video_audios={"ref_video_audio_0": audio})
    cond = res.args[0] if hasattr(res, "args") else res[0]
    meta = cond[0][1]
    blocks = meta["minimax_refs"]
    lat = res.args[1]["samples"].tensors if hasattr(res.args[1]["samples"], "tensors") else res.args[1]["samples"]
    vt, vh, vw = lat[0].shape[2], lat[0].shape[3], lat[0].shape[4]
    audio_t = lat[1].shape[-1]
    text_len = cond[0][0].shape[1]
    lay = PackedLayout(text_len, vt, vh, vw, audio_t, refs=blocks)
    rows.last_layout = lay
    return {"output_wh": [ow, oh], "guide_feed_wh": [gw, gh], "latent_t": vt, "audio_t": audio_t,
            "seq_len": lay.seq_len, "segments": [{"kind": k, "start": a, "stop": b, "rows": b - a} for a, b, k in lay.segments],
            "text_len": text_len, "vision_rows_in_text": meta.get("vision_rows") if isinstance(meta, dict) else None,
            "refs": [{k: v for k, v in b.items() if not torch.is_tensor(v)} for b in blocks]}


def fit(w, h, mp, mult):
    s = math.sqrt(mp * 1024 * 1024 / (w * h))
    return round(w * s / mult) * mult, round(h * s / mult) * mult


if __name__ == "__main__":
    outp = argv[argv.index("--out") + 1] if "--out" in argv else None
    files = [a for a in argv if a.endswith(".json") and a != outp]
    res = {}
    for f in files:
        api = json.load(open(f))
        res[Path(f).stem] = r = rows(api)
        seg = " | ".join(f"{s['kind']} {s['rows']}" for s in r["segments"])
        print(f"{Path(f).stem}: out {r['output_wh']} guide {r['guide_feed_wh']} latent_t {r['latent_t']} audio_t {r['audio_t']} total {r['seq_len']}\n   {seg}", flush=True)
    if outp:
        json.dump(res, open(outp, "w"), indent=1)

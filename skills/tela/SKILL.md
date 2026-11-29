---
name: tela
description: Run bare-metal MiniMax-H3 video and image generation with the sfumato-ai/tela C++20/CUDA engine (Ref2VA, Multi-Ref, T2I, T2V, I2V, Euler+CFG, pi-H3 DWD, 6-24 GB VRAM streaming, 60s+ MultiDiffusion, tela quantize, and persistent tela serve HTTP daemon). Use whenever installing tela, running tela doctor, pulling sfumato-ai/MiniMax-H3-INT4 weights, choosing W4A4 vs W4A8 vs INT8 precision, composing CLI renders, or driving tela serve over HTTP.
---

# `tela` — Bare-Metal MiniMax-H3 Inference Skill

`tela` (`https://github.com/sfumato-ai/tela`) is a zero-Python, zero-PyTorch C++20/CUDA inference engine for **MiniMax-H3** on consumer NVIDIA GPUs (**6–24 GB VRAM**, `sm_86` / `sm_89` / `sm_120`, Linux & Windows).

---

## 1. Install, Inspect & Fetch Weights

### Check Existing Installation First

```bash
tela --version          # expected: sfumato tela 0.1.0 (abi v2)
tela doctor --json      # checks GPU, sm_arch, VRAM, 6-24 GB residency, models, cache, ffmpeg
```

### Install Prebuilt Binary (Fastest)

Download the platform release from `https://github.com/sfumato-ai/tela/releases`:
- Linux: `tela-linux-x86_64.tar.gz` → extract to `~/.local` (`bin/tela`, `bin/h3`, `lib/`, `assets/`, `presets/`)
- Windows: `tela-windows-x86_64.zip`

Or build from source (requires CUDA 12.8+, CMake 3.28+, Ninja, `g++-13`/`g++-15` or MSVC 2022):

```bash
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build --parallel
cmake --install build --prefix ~/.local
```

### Pull Flagship Pre-Quantized Weights (`11.77 GB`)

One self-contained checkpoint from `https://huggingface.co/sfumato-ai/MiniMax-H3-INT4` loads in **`1.02–1.24 s`** (`0 s` calibration) and drives **both** `--quant dit=int4` (W4A4 fast) and `--quant dit=w4a8` (W4A8 high quality):

```bash
export H3_MODELS="${H3_MODELS:-$HOME/ComfyUI/models}"
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-v1.3-int4.safetensors \
  --local-dir "$H3_MODELS/diffusion_models" --local-dir-use-symlinks False
```

For ComfyUI users who only want the quantized DiT inside ComfyUI without the CLI, point them to `https://github.com/sfumato-ai/ComfyUI-Tela`.

---

## 2. Decision Matrix: Precision, LoRAs & VRAM Budget

### Choosing `--quant dit=...`

| Need | Flag | Checkpoint | VRAM | Tradeoff |
|---|---|---|---:|---|
| **Fastest default** (drafts, batch, low VRAM) | `--quant dit=int4` | `minimax-h3-ref2va-v1.3-int4.safetensors` | `11.9 GB` | Fastest DiT (`26.7 s` warm 3 s `0.92 MP` on 4090) |
| **Best skin / fine detail / lowest flicker** | `--quant dit=w4a8` | **Same** `minimax-h3-ref2va-v1.3-int4.safetensors` | `11.9 GB` | Closes 73–74% of Step 5–6 detail gap; `−31.6%` flicker; ~`1.25–1.35×` DiT time |
| **Exact INT8 oracle reference** | `--quant dit=int8` | Base INT8 checkpoint (`21 GB`) | `21.0 GB` | Requires 24 GB GPU or streaming |

### Critical LoRA Rule for Self-Contained INT4 Checkpoints

- On **`minimax-h3-ref2va-v1.3-int4.safetensors`** (pre-quantized self-contained INT4): you **MUST** use **`:branch`** LoRAs (`:fold` is rejected with an actionable error):
  ```bash
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch
  ```
- On base INT8/BF16 checkpoints: `:fold` (default) folds LoRAs into weights before auto-calibrating W4A4 (`~22 s` first run, hash-cached in `$H3_CACHE/w4a4`), or bake once with `tela quantize`.
- Pass `--lora none` to clear all preset LoRAs.

### Choosing `--vram-budget`

| Free VRAM | Flag | Behavior |
|---|---|---|
| `>= 16 GB` | `--vram-budget auto` | `50/50` blocks resident, full speed |
| `12 GB` | `--vram-budget 12gb` | `36/50` resident, async 2 MiB hugepage Ring |
| `8 GB` | `--vram-budget 8gb` | `17–20/50` resident (`+0.5%` DiT overhead) |
| `6 GB` | `--vram-budget 6gb` | `7–9/50` resident, micro-batched VAE (`+0.6%` DiT overhead, 0 OOM) |

Use `tela doctor --json` first if GPU VRAM is unknown.

---

## 3. Exact CLI Recipes (Always Use `--prompt-neg` / `prompt_neg`)

> **Negative Prompt Flag:** Strictly use **`--prompt-neg`** on the CLI and **`prompt_neg`** in `tela serve` JSON.

### Ref2VA (Portrait/Character Swap with Guide Video + Audio)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch \
  --ref /abs/face.png \
  --ref /abs/guide.mp4 \
  --prompt @/abs/prompt.txt \
  --quant dit=w4a8 \
  --audio forced \
  --size 0.92mp \
  --seed 1001 \
  -o /abs/out.mp4
```

### Multi-Ref (Multiple Images `<Picture 1..N>` + Guide `<Video 1>`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/face.png --ref /abs/outfit.png --ref /abs/guide.mp4 \
  --prompt "<Picture 1> wearing <Picture 2> moving like <Video 1>" \
  -o /abs/multiref.mp4
```

### Text-to-Image (T2I, `0.54 s` on 4090)

Image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`) automatically set `--frames 1` and `--audio none`:

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora none --frames 1 --size 768x768 \
  --prompt "editorial monochrome portrait, soft north window light" \
  -o /abs/out.png
```

### FlowMatch Euler + CFG (`--sampler euler --cfg 3.0 --prompt-neg ...`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora none --sampler euler --cfg 3.0 \
  --knots 1.0,0.94,0.86,0.75,0.60,0.42,0.22,0.08,0.0 \
  --size 768x768 \
  --prompt "macro ceramic espresso cup on basalt stone, morning sunlight" \
  --prompt-neg "blurry, flat lighting, low detail, plastic texture" \
  -o /abs/euler_cfg.png
```

### Text-to-Video + Generated Audio (`T2V`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora none --size 768x448 --frames 22 --audio generate \
  --prompt "golden morning sunlight filtering through misty pine forest, gentle breeze" \
  -o /abs/t2v.mp4
```

### Image-to-Video (`I2V`, No Guide Video)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora none --ref /abs/subject.png --frames 22 --audio none \
  --prompt "subtle natural smile and gentle hair movement in warm studio light" \
  -o /abs/i2v.mp4
```

### Stanford `pi-H3` Decoding Without a Decoder (0 Video VAE Decoder)

```bash
tela render \
  --sampler piflow \
  --dwd-adapter pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --knots 0.993767,0.865340,0.0 \
  --size 1280x736 --frames 73 --audio none \
  --prompt "misty dawn over an alpine mountain lake, mirror reflection" \
  -o /abs/pih3.mp4
```

### Long-Video Flat-VRAM MultiDiffusion (`20 s–60 s+`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --window-frames 73 --window-overlap 22 --window-rope local \
  --ref /abs/face.png --ref /abs/long_guide.mp4 --prompt @/abs/prompt.txt \
  -o /abs/long_out.mp4
```

### Bake a Custom Self-Contained INT4 Checkpoint (`tela quantize`)

```bash
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --lora MMH3-RealismSlider-V1.safetensors:1.5 \
  -o /abs/custom-int4.safetensors
```

---

## 4. Driving Persistent `tela serve` (Preferred for Multi-Render Batches)

When running 2 or more renders, start `tela serve` once to eliminate cold-start weight/codec loads and reuse the Qwen3-VL sheet KV prefix cache (`0 MiB` VRAM leak across renders):

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --quant dit=w4a8 \
  --listen 127.0.0.1:8765
```

### Health Check

```bash
curl -fsS http://127.0.0.1:8765/health
# {"ok":true,"ready":true,"abi_version":2,"gpu":"RTX 4090","vram_free_mb":...,"vram_total_mb":...,"preload_codecs":true,"renders":0}
```

### Submit Render (`POST /render`)

All paths must be absolute. Omit `refs` (or pass `[]`) for T2I/T2V:

```bash
curl -fsS -X POST http://127.0.0.1:8765/render \
  -H "Content-Type: application/json" \
  -d '{
    "refs": ["/abs/face.png", "/abs/guide.mp4"],
    "prompt": "@/abs/prompt.txt",
    "prompt_neg": "blurry, flat lighting",
    "cfg": 1.0,
    "sampler": "lcm",
    "size": "0.92mp",
    "seed": 1001,
    "audio": "forced",
    "vram_budget": "auto",
    "out": "/abs/out.mp4"
  }'
```

Optional JSON fields: `dwd_adapter`, `width`, `height`, `frames`, `ref_mask`, `window_frames`, `window_overlap`, `window_rope` (`"local"` | `"global"`), and `options` (`["quant=dit=int4", "spark=on"]`).

### Reclaim VRAM Without Stopping the Daemon (`POST /free`)

When another GPU process needs VRAM temporarily, call `POST /free` (reclaims `~12.7–13.4 GiB`; the next `/render` restores weights automatically in `~0.5 s`):

```bash
curl -fsS -X POST http://127.0.0.1:8765/free
```

---

## 5. Agent Operational Tips & Guardrails

- **Non-interactive runs:** Pass `--preview off` (or let non-TTY auto-disable it) when parsing structured log lines from CLI `tela render`.
- **Dimensions:** Explicit `WxH` dimensions must be multiples of 32 (prefer `--size 0.92mp` or `--size 0.5mp` to preserve input aspect ratio automatically).
- **Frame counts:** Valid video frame counts are `1` (T2I) or `17k + 5` (e.g., `22`, `39`, `56`, `73`, `90`, `141`).
- **Interrupts:** `SIGINT` / `SIGTERM` exits `tela render` cleanly in `< 100 ms` with exit code `130` and restores terminal cursor state; `tela serve` drains cleanly on `SIGINT` / `SIGTERM`.
- **Fast failure diagnosis:** If a render fails, run `tela doctor --json` first to verify `$H3_MODELS`, free VRAM, and `ffmpeg` availability.

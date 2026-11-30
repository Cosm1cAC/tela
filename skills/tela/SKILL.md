---
name: tela
description: Run bare-metal MiniMax-H3 video and image generation with the sfumato-ai/tela C++20/CUDA engine (Ref2VA, Multi-Ref, 1.5-16.15 MP Zero-Shot Ref-to-Image, T2I, FL2VA T2V+Audio, I2V+Audio, Euler+CFG, native 544-tensor pi-H3 DWD 2/4/8-step+Audio, 6-24 GB VRAM streaming, 60s+ MultiDiffusion, tela quantize, and persistent tela serve HTTP daemon). Use whenever installing tela, running tela doctor, pulling sfumato-ai/MiniMax-H3-INT4 weights, choosing W4A4 vs W4A8 vs INT8 precision, composing CLI renders, or driving tela serve over HTTP.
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
mkdir -p "$H3_MODELS/diffusion_models"
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-v1.3-int4.safetensors \
  --local-dir /tmp/h3-dl --local-dir-use-symlinks False
mv /tmp/h3-dl/dit/minimax-h3-ref2va-v1.3-int4.safetensors "$H3_MODELS/diffusion_models/"
```

For ComfyUI users who only want the 11.77 GB quantized DiT inside ComfyUI without the CLI, point them to `https://github.com/sfumato-ai/ComfyUI-Tela`.

---

## 2. Decision Matrix: Precision, LoRAs & VRAM Budget

### Choosing `--quant dit=...`

| Need | Flag | Checkpoint | VRAM | Tradeoff |
|---|---|---|---:|---|
| **Fastest video (`W4A4`)** | `--quant dit=int4` | `minimax-h3-ref2va-v1.3-int4.safetensors` | `11.9 GB` | Fastest DiT (`26.7 s` warm 3 s `0.92 MP` on 4090, `1.81×` vs ComfyUI) |
| **★ Best skin / lowest flicker (`W4A8`)** | `--quant dit=w4a8 --quant vae-dec=int8` | **Same** `minimax-h3-ref2va-v1.3-int4.safetensors` | `11.9 GB` | Closes 73–74% of Step 5–6 detail gap; `−31.6%` flicker; ~`1.25–1.35×` DiT time |
| **INT8 oracle / 25-step 4–16 MP stills** | `--quant dit=int8 --quant vae-dec=int8` | `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `21.0 GB` | Reference quality; best for undistilled 25-step Euler 4–16 MP photography |
| **Pure T2V & `pi-H3` DWD** | `--quant dit=int8` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `21.0 GB` | Required base checkpoint for FL2VA 8-step T2V and Stanford `pi-H3` DWD |

### Critical LoRA & Sampler Rules

- **NEVER run the default 6-step `lcm` sampler with `--lora none`!** 6-step `lcm` requires a distilled 6-step LoRA (`pika_h3_flex_ref2va_v1_bf16.safetensors:1.0`). When running `--lora none` (undistilled base model), ALWAYS switch to `--sampler euler` with 25-step knots!
- **Always pass `--lora none` FIRST** before adding explicit `--lora` flags to clear any preset LoRAs cleanly.
- On **`minimax-h3-ref2va-v1.3-int4.safetensors`** (pre-quantized self-contained INT4): you **MUST** use **`:branch`** LoRAs (`:fold` is rejected with an actionable error):
  ```bash
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch
  ```
- On base INT8/BF16 checkpoints: `:fold` (default) folds LoRAs into weights at `0 ms` runtime cost, or bake once with `tela quantize`.
- Optional skin-detail LoRA: if using `MMH3-RealismSlider-V1.safetensors`, keep strength at **`:1.0`** (never `:2.0`, which collapses skin texture).

### Choosing `--image-vae` (Stills Only · `--frames 1`)

Both **`ostris_h3_image_vae_fp16.safetensors`** and **`minimax_h3_image_vae_fp16.safetensors`** (`1.11 GB` FP16, 24-layer 1024-dim 2D ViT) are **100% bit-for-bit latent-compatible** (`0 / 118` encoder diffs) with MiniMax-H3 Video DiT for single-frame stills (`--frames 1`), running in **native lossless FP16** (`60.05–61.74 dB` vs PyTorch FP16; `0.38 s` at 8.09 MP, `0.73 s` at 16.15 MP on 4090 — **`8.2–8.7×` faster** than 3D Video VAE and **`−68%` 16 px grid** with Ostris!):

- **`--image-vae auto` (default):** Automatically picks `$H3_MODELS/vae/ostris_h3_image_vae_fp16.safetensors` → `minimax_h3_image_vae_fp16.safetensors` **only when `--frames 1`**, falling back silently to the 3D Video VAE if absent.
- **`--image-vae minimax_h3_image_vae_fp16.safetensors`** (max sharpness) or **`ostris_h3_image_vae_fp16.safetensors`** (lowest 16 px grid) or **`--image-vae off`** (force 3D Video VAE).
- **STRICTLY STILLS-ONLY — NEVER USED FOR VIDEO (`--frames > 1`):** H3 video latents alternate keyframes every 5th slot with compressed temporal inter-frames that only the 3D `ViT3DDecoder` can expand. `tela` enforces this automatically and logs the exact loaded VAE (`decode image_vae: <file> (MiniMaxH3ImageVAE 24L 1024d 2D)` vs `decode video_vae: ...`).

### Choosing `--vram-budget`

| Free VRAM | Flag | Behavior |
|---|---|---|
| `>= 16 GB` | `--vram-budget auto` | `50/50` blocks resident, full speed |
| `12 GB` | `--vram-budget 12gb` | `36/50` resident, async 2 MiB hugepage Ring |
| `8 GB` | `--vram-budget 8gb` | `17–20/50` resident (`+0.5%` DiT overhead) |
| `6 GB` | `--vram-budget 6gb` | `0–9/50` resident, micro-batched VAE (`+0.0–0.6%` DiT overhead, 0 OOM) |

Use `tela doctor --json` first if GPU VRAM is unknown.

---

## 3. Exact Verified CLI Recipes

> **Flags:** Use **`--prompt-neg`** on the CLI (`prompt_neg` in `tela serve` JSON). Omit `-o` to auto-save into `$TELA_OUTPUT_DIR` (`~/tela-output/`); pass `--seed -1` for a random seed; add `--preview on` for the live HUD + Kitty Graphics final photo.

### 1. Ref2VA Character Swap (Video + Guide Audio · `W4A8 HQ` or `W4A4 Fast`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp \
  --ref /abs/guide.mp4 \
  --prompt @/abs/prompt.txt \
  --audio forced --size 0.92mp --seed 1489 \
  -o /abs/swap.mp4
```

### 2. Multi-Ref Compositional Video (`<Picture 1..N>` + Generated Stereo Audio)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/character.png:0.92mp --ref /abs/prop.png:512x512 \
  --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> holds the prop from <Picture 2> at a sunlit cafe." \
  -o /abs/multiref.mp4
```

### 3. Image-to-Video (`I2V` + 32 kHz Stereo BigVGAN Audio · `14.5–15.7 s` warm in `W4A4` on 4090)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=int4 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/start_frame.png:736x1024 \
  --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: subtle natural smile and gentle breeze in her hair, soft street ambience." \
  -o /abs/i2v.mp4
```

### 4. Pure Text-to-Video + Audio (`FL2VA` + LightX2V 8-Step · Cinema Texture)

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/t2v_fl2va.mp4
```

### 5. Stanford `pi-H3` Decoding Without a Decoder (`2 / 4 / 8 Steps` + 32 kHz Audio · `0 Video VAE Decoder`)

`--dwd-adapter` automatically loads all 544 adapter tensors (97 full DiT overrides + 276 rank-64 LoRAs + 171 `SolH3DWDHead` pixel-refiner weights) on top of `minimax_h3_fl2va_pruned_int8_convrot.safetensors`:
- **4-step (recommended, `1.73×` faster than PyTorch `ComfyUI-piFlow`):** `--steps 4` with `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
- **8-step (sharpest micro-detail):** `--steps 8` with `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
- **2-step (fastest draft):** `--steps 2` with `pi_h3_2step_dwd_adapter_int8_convrot.safetensors`

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/pih3_4step.mp4
```

### 6. Native `4 MP / 8.09 MP / 16.15 MP` Photography (Undistilled 25-Step Base Euler · `--image-vae auto` · Zero Upscaler)

Image extensions (`.png`, `.jpg`, `.webp`) auto-set `--frames 1 --audio none` and automatically use `MiniMaxH3ImageVAE` FP16 if present in `$H3_MODELS/vae/`. Omit `--ref` for pure T2I, or pass `--ref face.png:640x768` for zero-shot identity lock (`1728x2368` = 4 MP in `15.1 s`, `2432x3328` = 8.09 MP in `29.6 s` with `0.38 s` decode, `3456x4672` = 16.15 MP in `54.8 s` with `0.73 s` decode & Spark auto-ON on RTX 4090):

```bash
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --image-vae auto --lora none --sampler euler --cfg 1.0 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --ref /abs/face.png:640x768 --size 2432x3328 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> at a Milanese sidewalk cafe." \
  -o /abs/portrait_8mp.png
```

### 7. Fast 6-Step Text-to-Image (`4.6 s` at 2 MP / `7.1 s` at 4 MP on 4090)

```bash
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1216x1664 --seed -1 \
  --prompt "Editorial monochrome portrait, soft north window light, 50mm f/1.8" \
  -o /abs/fast_2mp.png
```

### 8. Long-Video Flat-VRAM MultiDiffusion (`10 s–60 s+` · Constant O(1) VRAM)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --window-frames 141 --window-overlap 39 --window-rope local \
  --ref /abs/sheet.png:0.92mp --ref /abs/long_guide.mp4 --audio forced \
  --prompt @/abs/prompt.txt -o /abs/long_out.mp4
```

### 9. 6 GB VRAM Zero-OOM Streaming

Add `--vram-budget 6gb` to any command above (uses 2 MiB hugepage async double-buffered streaming from host RAM; `5.44–5.56 GiB` net peak VRAM on 3 s 0.92 MP Ref2VA):

```bash
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced \
  --prompt @/abs/prompt.txt -o /abs/swap_6gb.mp4
```

### 10. Bake a Custom Self-Contained INT4 Checkpoint (`tela quantize`)

```bash
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  -o /abs/custom-int4.safetensors
```

---

## 4. Driving Persistent `tela serve` (Preferred for Multi-Render Batches)

When running 2 or more renders, start `tela serve` once to keep weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm (`0 MiB` VRAM drift across 10 consecutive renders):

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765
```

### Health Check, Render & Instant VRAM Reclaim

```bash
curl -fsS http://127.0.0.1:8765/health

curl -fsS -X POST http://127.0.0.1:8765/render \
  -H "Content-Type: application/json" \
  -d '{
    "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
    "prompt": "@/abs/prompt.txt",
    "prompt_neg": "",
    "cfg": 1.0,
    "sampler": "lcm",
    "size": "0.92mp",
    "seed": 1489,
    "audio": "forced",
    "vram_budget": "auto",
    "out": "/abs/out.mp4"
  }'

# Reclaim ~12.7 GiB VRAM on demand without stopping the daemon (restores in ~0.5 s on next render)
curl -fsS -X POST http://127.0.0.1:8765/free
```

Optional JSON fields: `image_vae` (`"auto"` | `"off"` | path, stills only), `dwd_adapter`, `steps`, `width`, `height`, `frames`, `ref_mask`, `window_frames`, `window_overlap`, `window_rope` (`"local"` | `"global"`), and `options` (`["quant=dit=int4", "spark=on"]`).

---

## 5. Agent Operational Tips & Guardrails

- **Non-interactive runs:** Pass `--preview off` (or let non-TTY auto-disable it) when parsing structured logs from `tela render`.
- **Dimensions:** Explicit `WxH` dimensions must be multiples of 32 (prefer `--size 0.92mp` to preserve input aspect ratio automatically).
- **Frame counts:** Valid video frame counts are `1` (stills) or `17k + 5` (e.g., `22`, `39`, `56`, `73`, `90`, `124`, `141`, `243`).
- **Interrupts:** `SIGINT` / `SIGTERM` exits `tela render` cleanly in `< 100 ms` (exit `130`) and restores terminal cursor state; `tela serve` drains cleanly on `SIGINT` / `SIGTERM`.
- **Fast failure diagnosis:** Run `tela doctor --json` first to verify `$H3_MODELS`, free VRAM, and `ffmpeg`.

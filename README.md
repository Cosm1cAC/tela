<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="sfumato · tela — Bare-metal C++20/CUDA inference engine for MiniMax-H3" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sfumato-ai/tela/releases"><strong>Release v0.1.0</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><strong>Weights: sfumato-ai/MiniMax-H3-INT4</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/sfumato-ai/ComfyUI-Tela"><strong>ComfyUI-Tela Node</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/calibration.md"><strong>Calibration Docs</strong></a>
  &nbsp;·&nbsp;
  <a href="skills/tela/SKILL.md"><strong>Agent Skill</strong></a>
</p>

<p align="center">
  <code>C++20 / CUDA</code> · <code>Zero Python</code> · <code>Zero PyTorch / libtorch</code> · <code>Linux &amp; Windows (sm_86 / sm_89 / sm_120)</code> · <code>6–24 GB VRAM</code>
</p>

---

**`tela`** is a bare-metal **C++20/CUDA** inference engine for **MiniMax-H3** (Ref2VA, Multi-Ref, T2V, I2V, T2I, and Stanford `pi-H3` DWD). It compiles into a single self-contained native binary with **zero Python, zero PyTorch, and zero `libtorch`**, running full 50-block MiniMax-H3 + Qwen3-VL 32B + ViT3D Video VAE + BigVGAN Audio VAE on consumer NVIDIA GPUs from **6 GB to 24 GB VRAM** on Linux and Windows.

One single **`11.77 GB`** quantized checkpoint ([`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)) loads directly in **`1.02 s`** (`0 s` calibration) and drives **both** native **`W4A4`** (`--quant dit=int4`, fastest) and **`W4A8`** (`--quant dit=w4a8`, high-detail skin & `−31.6%` lower temporal flicker) Tensor Core paths.

<p align="center">
  <img src="docs/assets/cli-hud.png" alt="tela monochrome Sfumato startup banner and live half-block preview HUD" width="100%">
</p>

---

## Benchmarks

All numbers below are measured end-to-end on real hardware (**RTX 4090 `sm_89` 400 W** and **RTX 3090 `sm_86` 300 W**), using the production MiniMax-H3 Ref2VA stack (`Minimax-h3_Singularity_ref2va_Pruned_v1.3` + `pika_h3_flex_ref2va_v1:1.0` + `MMH3-RealismSlider-V1:1.5`, 6 steps, Spark `2 dense / 20%`, `--audio forced`, zero step-cache cheat).

### Headline Throughput & Memory (`3 s · 0.92 MP · 736×1312 · 73 frames`)

| Workload / Mode | RTX 4090 (`sm_89`) | RTX 3090 (`sm_86`) | VRAM / Notes |
|---|---:|---:|---|
| **ComfyUI Baseline (INT8)** | `48.3 s` (`1.00×`) | `117.4 s` (`1.00×`) | `21.0 GB` DiT (`23.3 GB` peak) |
| **`tela` Warm Steady-State (`W4A4 + Spark`)** | **`26.67 s`** (**`1.81×`**) | **`67.19 s`** (**`1.75×`**) | `11.9 GB` DiT (`50/50` res) · `23.92 s` / `61.47 s` DiT · `1.29 s` / `3.27 s` TileShare VAE |
| **`tela` `6 GB` Real VRAM Cap (`vram_balloon`)** | **`24.07 s` DiT** (`+0.6%`) | **`61.38 s` DiT** (`~0%`) | `9/50` res / `41` streamed (`16,808 MiB` locked on 4090) · `1.39 s` / `3.39 s` dec · **0 OOM** |
| **`tela` `8 GB` Real VRAM Cap (`vram_balloon`)** | **`24.05 s` DiT** (`+0.5%`) | **`61.58 s` DiT** (`+0.2%`) | `20/50` res / `30` streamed (`14,760 MiB` locked on 4090) · **0 OOM** |
| **`tela` `60 s` Long Video (MultiDiffusion)** | **`1.001×` linear time** | **flat `O(1)` VRAM** | `17.4 GiB` peak (`−0.01%` vs `6 s` clip) · `ΔY_seam / ΔY_intra = 0.959×` |

### Precision Matrix (Single `11.77 GB` INT4 File Runs Both `W4A4` & `W4A8`)

| Mode (`--quant`) | DiT VRAM | `crush-092mp` DiT (`3 s · 0.92 MP`) | `crush-092mp` Free-Run `rel_l2` ↓ | `swap_00270` DiT (`8.71 s · 209 f`) | Static Wall Flicker ↓ | Load Time (4090 / 3090) |
|---|---:|---:|---:|---:|---:|---:|
| **`dit=int4`** (`W4A4` Fast) | **`11.9 GB`** | `24.23 s` *(folded)* / `30.63 s` *(`:branch`)* | `0.2855` *(folded)* / `0.2935` *(`:branch`)* | **`107.0 s`** | `0.687` | **`1.02 s`** / **`1.24 s`** |
| **`dit=w4a8`** (`W4A8` HQ) | **`11.9 GB`** | `33.43 s` *(folded)* / `39.97 s` *(`:branch`)* | **`0.2772`** *(folded)* / **`0.2819`** *(`:branch`)* | `132.5 s` | **`0.470`** (**`−31.6%`**) | **`1.13 s`** / **`1.24 s`** |
| **`dit=int8`** (`INT8` Oracle) | `21.0 GB` | `28.06 s` | `0.1795` | `116.6 s` | `0.599` | `~4 s` |

> **Why `W4A8` matters:** Using the exact same `g=256, r=32` INT4 checkpoint, `--quant dit=w4a8` runs native `s8×s4→s32` Tensor Core GEMMs (`408–424 TOPS` on 4090, `146–158 TOPS` on 3090, `0` spills), closing **73–74%** of the remaining Step 5–6 fine-detail gap between `W4A4` and `INT8`, cutting background temporal flicker by **`−31.6%`**, and running bit-exact in `6 GB` streaming mode (`+0.75%` overhead).

<p align="center">
  <img src="docs/assets/swap-precision-strip.png" alt="4-way precision comparison on swap_00270: ComfyUI INT8 vs tela INT8 vs tela W4A8 vs tela W4A4" width="100%">
</p>

### Modalities & Samplers Matrix (Zero-Boilerplate Single Binary)

| Modality / Sampler | Resolution / Frames | Audio | RTX 4090 | RTX 3090 | Highlights |
|---|---|---|---:|---:|---|
| **T2I Pure** (`--frames 1 -o out.png`) | `768×768`, `1 f` | `none` | **`0.54 s`** (`0.37 s` DiT) | **`1.31 s`** (`0.97 s` DiT) | Skips Vision Encoder & Video VAE Enc |
| **Euler + CFG** (`--sampler euler --cfg 3.0 --prompt-neg ...`) | `768×768`, `1 f` (8 steps) | `none` | **`1.11 s`** (`0.94 s` DiT) | **`2.62 s`** (`2.28 s` DiT) | Compact `~18 MiB` CFG arena (`0 B` when `cfg<=1`) |
| **T2V + BigVGAN Audio** (`--audio generate`) | `768×448`, `22 f` | `generate` | **`2.00 s`** (`1.18 s` DiT) | **`3.97 s`** (`2.79 s` DiT) | Joint DiT video+audio + BigVGAN decode |
| **I2V** (`--ref face.png`) | `576×704`, `22 f` | `none` | **`1.97 s`** (`1.78 s` DiT) | **`4.80 s`** (`4.42 s` DiT) | Exact subject identity without guide video |
| **Multi-Ref Ref2VA** (`3× --ref img + guide.mp4`) | `576×704`, `22 f` | `forced` | **`3.34 s`** (`3.16 s` DiT) | **`8.36 s`** (`7.96 s` DiT) | Unlimited `<Picture 1..N>` + `<Video 1>` |
| **Stanford `pi-H3` DWD (2-step)** (`--sampler piflow`) | `1280×736`, `73 f` | `none` | **`6.87 s`** (`4.60 s` + `2.27 s` DWD) | **`16.78 s`** (`11.77 s` + `5.01 s`) | **`51.72 dB` PSNR** vs PyTorch · **0 Video VAE Decoder** |
| **Stanford `pi-H3` DWD (4-step)** (`--sampler piflow`) | `1280×736`, `73 f` | `none` | **`10.18 s`** (`8.09 s` + `2.10 s` DWD) | **`25.50 s`** (`20.69 s` + `4.81 s`) | Sharper fine reflections · `612.9 MiB` DWD head |

<p align="center">
  <img src="docs/assets/modalities-strip.png" alt="tela modalities showcase: T2I, Euler+CFG, T2V+BigVGAN Audio, and pi-H3 DWD" width="100%">
</p>

---

## Quickstart

### 1. Install `tela`

**Option A — Prebuilt Release Binary (Linux & Windows, fatbin `sm_86;sm_89;sm_120`):**

Download `tela-linux-x86_64.tar.gz` or `tela-windows-x86_64.zip` from [**Releases**](https://github.com/sfumato-ai/tela/releases):

```bash
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela --version   # sfumato tela 0.1.0 (abi v2)
```

**Option B — Build from Source (CUDA 12.8+, CMake 3.28+, Ninja, C++20 `g++-13`/`g++-15` or MSVC 2022):**

```bash
git clone https://github.com/sfumato-ai/tela.git
cd tela
cmake -S native -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build --parallel
cmake --install build --prefix ~/.local
```

### 2. Download Weights

Point `H3_MODELS` to your model root (or `tela` auto-detects `~/ComfyUI/models` if present):

```bash
export H3_MODELS=~/ComfyUI/models

# Full-Hessian HSVDQuant + Hadamard-GPTQ self-contained INT4 DiT (11.77 GB)
# Drives BOTH --quant dit=int4 (W4A4 fast) AND --quant dit=w4a8 (W4A8 HQ) with 0 s calibration!
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-v1.3-int4.safetensors \
  --local-dir "$H3_MODELS/diffusion_models" --local-dir-use-symlinks False
```

Standard ComfyUI companion files (`text_encoders/`, `vae/`, optional `loras/`) live in the exact same `$H3_MODELS` directory tree — zero duplication if you already use ComfyUI.

### 3. Verify Your Environment

```bash
tela doctor          # checks GPU, sm_arch, 6/8/12/16/24 GB block residency, models, cache, ffmpeg
tela doctor --json   # machine-readable JSON output for scripts and agents
```

### 4. Render Everything

```bash
# Ref2VA (fast W4A4 default — 1.02 s load, 11.9 GB VRAM)
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch \
  --ref face.png --ref guide.mp4 \
  --prompt @prompt.txt \
  --quant dit=int4 -o out_w4a4.mp4

# Ref2VA High-Quality Skin & Low Flicker (W4A8 on the exact same INT4 checkpoint!)
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch \
  --ref face.png --ref guide.mp4 \
  --prompt @prompt.txt \
  --quant dit=w4a8 -o out_w4a8.mp4

# Ref2VA INT8 Oracle (21 GB VRAM, requires base INT8 checkpoint)
tela render --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --ref face.png --ref guide.mp4 --prompt @prompt.txt --quant dit=int8 -o out_int8.mp4

# Text-to-Image (0.54 s on 4090 — image extension auto-sets --frames 1)
tela render --frames 1 --size 768x768 \
  --prompt "monochrome studio portrait, rim lighting, 85mm film grain" \
  -o portrait.png

# FlowMatch Euler + Classifier-Free Guidance (--prompt-neg + --cfg)
tela render --sampler euler --cfg 3.0 \
  --knots 1.0,0.94,0.86,0.75,0.60,0.42,0.22,0.08,0.0 \
  --prompt "macro ceramic espresso cup on basalt stone, morning sunlight" \
  --prompt-neg "blurry, flat lighting, plastic texture, oversaturated" \
  -o espresso.png

# Multi-Ref (multiple character/prop sheets <Picture 1..N> + motion guide <Video 1>)
tela render \
  --ref face.png --ref glasses.png --ref motion.mp4 \
  --prompt "<Picture 1> wearing <Picture 2> performing the motion in <Video 1>" \
  -o multiref.mp4

# Stanford pi-H3 Decoding Without a Decoder (2-step, 6.87 s for 73f 1280x736, 0 Video VAE Decoder!)
tela render --sampler piflow \
  --dwd-adapter pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --knots 0.993767,0.865340,0.0 --size 1280x736 --frames 73 --audio none \
  --prompt "misty dawn over an alpine mountain lake, mirror reflection" \
  -o dawn_pih3.mp4

# 6 GB GPU Streaming (9/50 resident blocks, 2 MiB hugepage async Ring, +0.5% overhead)
tela render --vram-budget 6gb \
  --ref face.png --ref guide.mp4 --prompt @prompt.txt -o out_6gb.mp4

# 60 s+ Flat-VRAM Long Video (MultiDiffusion overlapping context windows)
tela render --window-frames 73 --window-overlap 22 --window-rope local \
  --ref face.png --ref long_60s_guide.mp4 --prompt @prompt.txt -o out_60s.mp4

# Bake Your Own Self-Contained INT4 Checkpoint (with optional folded LoRAs, ~22 s on 4090)
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --lora MMH3-RealismSlider-V1.safetensors:1.5 \
  -o my-custom-h3-int4.safetensors
```

### 5. Persistent HTTP Daemon (`tela serve`)

Keep DiT weights, codecs, and the Qwen3-VL sheet KV prefix cache warm in memory for zero cold-start renders (`0 MiB` VRAM leak across 10 consecutive renders; `POST /free` reclaims `12.69 GiB` on demand):

```bash
# Start daemon
tela serve --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

# Check health & live VRAM
curl -s http://127.0.0.1:8765/health

# Submit render job (supports prompt_neg, cfg, sampler, dwd_adapter, vram_budget, windows)
curl -s -X POST http://127.0.0.1:8765/render \
  -H "Content-Type: application/json" \
  -d '{
    "refs": ["/abs/path/face.png", "/abs/path/guide.mp4"],
    "prompt": "@/abs/path/prompt.txt",
    "prompt_neg": "blurry, flat lighting",
    "cfg": 1.0,
    "sampler": "lcm",
    "size": "0.92mp",
    "seed": 1001,
    "audio": "forced",
    "out": "/abs/path/out.mp4"
  }'

# Evict weights & codecs to reclaim ~13 GiB VRAM without stopping the server
curl -s -X POST http://127.0.0.1:8765/free
```

---

## ComfyUI Integration (`ComfyUI-Tela`)

Want **`11.77 GB`** MiniMax-H3 `W4A4` / `W4A8` inference directly inside ComfyUI without installing the `tela` CLI or `nvcc`?

Install the standalone companion node pack: [**`sfumato-ai/ComfyUI-Tela`**](https://github.com/sfumato-ai/ComfyUI-Tela).

- Drop-in **`Load MiniMax-H3 INT4 (Tela)`** node with a **`W4A4 (Fast)` / `W4A8 (High Quality)`** precision dropdown.
- Loads the exact same [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) checkpoint (`11.77 GB`).
- Ships prebuilt pure-CUDA **`libtela_w4a4.so`** (Linux) and **`tela_w4a4.dll`** (Windows) exporting 8 C ABI symbols (`tela_w4a4_*` + `tela_w4a8_*`, zero `libtorch`, zero `nvcc`, zero register spills across all 161 kernels).
- Native ComfyUI LoRA support (`LoraLoader` / `rgthree` — verified `208/208` keys bit-exact on Pika + RealismSlider, `0 B` VRAM leak across consecutive renders & unloads).

| ComfyUI Loader (`RTX 4090` · `3 s 73f 0.50 MP` + Pika LoRA) | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 (`Singularity v1.3`) | `20.97 GB` | `23.76 GB` | baseline | — |
| **`ComfyUI-Tela` `W4A4 (Fast)`** | **`11.77 GB` (`−43.9%`)** | **`17.49 GB` (`−6.27 GB`)** | **`26.80 dB`** | **`0 B`** |
| **`ComfyUI-Tela` `W4A8 (High Quality)`** | **`11.77 GB` (`−43.9%`)** | **`17.48 GB` (`−6.29 GB`)** | **`28.55 dB`** | **`0 B`** |

---

## Features & Engineering Foundations

- **Full-Hessian HSVDQuant + Hadamard-Domain GPTQ (`--quant dit=int4`):** Combines **HSVDQuant** ([`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315)), **SVDQuant** ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007)), **GPTQ** ([`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323)), and Walsh-Hadamard `H_256` / ConvRot rotations (`g=256, r=32, T=3` coupled alternating deflation with Group-ActOrder). Cuts 200-layer Hessian error by **`−56.69%`**, `crush-092mp` free-run `rel_l2` from `0.4055 → 0.2855` (**`−29.6%`**), and boosts 3-clip held-out OOD PSNR by **`+3.13 dB`** (`+0.096` SSIM). Hand-tuned PTX `mma.m16n8k64.s32.s4.s4` achieves **`1,003.8 TOPS`** isolated on RTX 4090 with **0 register spills**. See [`docs/calibration.md`](docs/calibration.md).
- **Drop-In `W4A8` High-Quality Kernel (`--quant dit=w4a8`):** Native `mma.m16n8k32.s32.s8.s8` (`s8×s4→s32`) with 9-instruction SWAR signed `s4→s8` unpack and fused BF16 rank-32 SVD residual (`408–424 TOPS` on 4090, `146–158 TOPS` on 3090, `0` spills). Shares the exact same `11.77 GB` INT4 checkpoint, closing **73–74%** of the Step 5–6 `W4A4→INT8` detail gap and reducing temporal flicker by **`−31.6%`**.
- **Spark-H3 Sparse Attention + SageAttention FP8/INT8:** `2d/20%` block-sparse attention with `<48 KB` SMEM `reblock`, fused QKV→Attn HBM elision, pinned-host `ReblockCache` prefetch, Stage-2 Online Softmax PV-Skip, full-rate `mma.m16n8k32.f16.e4m3` **SageAttention** ([`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)) on Ada (`sm_89`), and tile-median-centered INT8 P·V on Ampere (`sm_86`).
- **TileShare ViT3D Video VAE Decode:** Implements **TileShare** ([`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233), `k=6`) inside the resident `1.22 GB` W4A4/INT8 ViT3D decoder — **`1.4×` faster** (`1.29 s` 4090 / `3.27 s` 3090 for 73f `0.92 MP`), `−334 MiB` scratch, `41.7–42.5 dB` PSNR.
- **Decoding Without a Decoder (`pi-H3` DWD):** Native C++/CUDA `SolH3DWDHead` implementing **Decoding Without a Decoder / `pi-H3`** ([`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287), [`Lakonik/pi-H3`](https://github.com/Lakonik/ComfyUI-piFlow)) — 8-block `NonCausalViT3DDecoder` (`612.9 MiB` INT8 ConvRot, **`51.72 dB` PSNR** vs PyTorch oracle) that bypasses the 2.4B 36-block Video VAE Decoder completely (`6.87 s` total 2-step `1280×736` 73f on 4090).
- **MultiDiffusion Flat-VRAM Long Video:** Overlapping temporal context windows ([`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113)) with pyramid blending on MiniMax-H3's `5k+2` latent grid for `60 s+` generation at constant `O(1)` VRAM and `1.001×` linear runtime.
- **Opt-In Ref-Token Pruning & KV Reuse (`--ref-tokens`, `--step-cache`):** Supports H.264 MV/residual **CodecOPSD** pruning (`--ref-tokens codec:0.5`), training-free 3-tier **PCRG** pruning (`--ref-tokens pcrg`), custom keep masks (`--ref-mask`), and LCM-safe DiT reference-row KV reuse (`--step-cache reuse`).
- **2 MiB Hugepage Async `Ring` Streaming (`6–16 GB` GPUs):** Double-buffered pinned hugepage streaming (`0/50` to `50/50` resident blocks), offloaded `token_refiner`, micro-batched VAE decode, and chunked BigVGAN Audio VAE — full `0.92 MP` MiniMax-H3 inside `6 GB` VRAM at **`+0.5%`** DiT overhead.
- **Qwen3-VL 32B Streaming + Sheet KV Prefix Cache:** Streams 32B text/vision weights via hugepage `Ring` (`26.9 GB/s` 4090 / `24.0 GB/s` 3090), caches encoded `<Picture 1..N>` KV prefixes automatically across prompts/renders, and overlaps Video VAE encode asynchronously with Qwen decoding.
- **Clean Native ABIs (`libh3` / `libtela` ABI v2 + `libtela_w4a4`):** 14-symbol `libh3.so` / `libtela.so` engine C ABI + 8-symbol standalone pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` (`-fvisibility=hidden`, version-scripted, `$ORIGIN` RPATH).
- **Production Hardening Verified:** **27/27** CPU unit tests PASS under **ASan + UBSan + LSan** (`0` leaks), **`compute-sanitizer`** (`memcheck` + `racecheck`) **0 errors / 0 hazards**, **0 compiler warnings** (`g++-13`, `g++-15`, MSVC 2022), **0 register spills** across all 161 kernels in `libtela_w4a4.so`, **0 MiB** leak over 10 consecutive `tela serve` renders, and **`77 ms`** clean `SIGINT` exit with terminal cursor restoration.

---

## Repository Structure

```text
tela/
├── README.md
├── .github/workflows/release.yml   # Linux + Windows CI matrix (fatbin sm_86;89;120)
├── docs/
│   ├── calibration.md              # Full-Hessian HSVDQuant + Hadamard-GPTQ methodology & gates
│   ├── attention.md                # Dense & Spark-H3 attention kernel design
│   ├── text_encoder.md             # Qwen3-VL streaming & KV prefix cache architecture
│   └── assets/                     # Dark/light banners & editorial showcase strips
├── skills/
│   └── tela/SKILL.md               # Built-in Agent Skill for autonomous CLI/daemon operation
├── tools/
│   ├── calibrate_full_hessian.py   # Offline Full-Hessian Coupled HSVDQuant + Hadamard-GPTQ calibrator
│   ├── vram_balloon.cu             # Real CUDA VRAM pressure harness (6 GB / 8 GB verification)
│   └── {fuse,profile,quant}/       # Kernel microbenchmarks & Nsight profiling utilities
└── native/
    ├── CMakeLists.txt              # Portable builds: tela, h3, libh3, libtela, libtela_w4a4
    ├── include/h3/
    │   ├── engine.h                # C ABI v2 (14 symbols: h3_open_ex, h3_render, h3_free_vram, ...)
    │   └── w4a4_c.h                # Standalone pure-CUDA ABI (8 symbols: tela_w4a4_*, tela_w4a8_*)
    ├── apps/
    │   ├── h3/                     # CLI entrypoint (main.cpp, doctor.h, serve.{h,cpp}, preview.{h,cpp})
    │   ├── bench/                  # Steady-state & energy benchmark runner (h3-bench)
    │   └── validate/               # Teacher-forced + free-run oracle gate (h3-validate)
    ├── assets/
    │   ├── h3-act-scales.safetensors   # 18-clip diverse-v2 FP64 activation RMS (3.24 MB)
    │   └── qwen2-tokenizer/            # Bundled BPE tokenizer (vocab + merges)
    ├── presets/default.txt         # Auto-resolved default Ref2VA preset
    ├── src/
    │   ├── core/                   # Cross-platform OS layer (os.cpp), CUDA VMM heap, Ring, safetensors
    │   ├── engine/                 # Engine orchestration, C ABI (c_api.cpp), options, geometry, pack, cache, banner
    │   ├── gpu/                    # GPU capability detection & auto-residency profiles
    │   ├── kernels/                # Pure-CUDA kernels: linear (W4A4, W4A8, INT8, BF16, w4a4_c), attn (dense/Spark), flash, conv, norm, embed
    │   ├── layout/                 # Token grid packing & regrouping
    │   ├── lora/                   # LoRA stack, fold, runtime :branch & :ref branches
    │   ├── models/                 # DiT (weights, weights_w4a4, block, sampler, windowed, dwd_head), Qwen3-VL text, Video & Audio VAEs
    │   └── plan/                   # Dense/Spark routing & step-cache scheduling
    └── tests/                      # 27 CPU tests (ASan/UBSan/LSan) + L0/L1 GPU oracle tests
```

---

## CLI Flags & `tela serve` API Reference

### Subcommands

| Command | Usage |
|---|---|
| `tela render` | Render video (`.mp4`) or still image (`.png`/`.jpg`/`.webp`), or a raw `--request request.safetensors` latent |
| `tela serve` | Launch persistent HTTP/JSON render daemon (`GET /health`, `POST /render`, `POST /free`) |
| `tela doctor` | Inspect GPU, compute capability, `6–24 GB` residency, RAM, models, W4A4 cache, and `ffmpeg` (`--json` supported) |
| `tela quantize` | Export a self-contained `11.77 GB` INT4 checkpoint (`--in <ckpt> -o <out.safetensors> [--lora ...]`) |
| `tela --version` | Print `sfumato tela 0.1.0 (abi v2)` |

### `tela render` Flags

| Flag | Values / Default | Purpose |
|---|---|---|
| `--checkpoint <file>` | auto-discovered in `$H3_MODELS/diffusion_models` | Base INT8/BF16 or self-contained INT4 `.safetensors` |
| `--models <dir>` | `$H3_MODELS` or `~/ComfyUI/models` | Model root (`diffusion_models/`, `loras/`, `text_encoders/`, `vae/`) |
| `--preset <file>` | auto-resolved `presets/default.txt` | Optional `key=value` defaults file (explicit CLI flags override) |
| `--ref <path[:size]>` | repeatable (0 or more) | Image sheet(s) `<Picture 1..N>`, guide video `<Video 1>`, or audio file |
| `--prompt <text\|@file>` | required | Positive scene/swap prompt (literal text or `@path.txt`) |
| `--prompt-neg <text\|@file>` | optional | Negative prompt for CFG (literal text or `@path.txt`) |
| `--cfg <float>` | `0` (`<= 1.0` disables CFG) | Classifier-Free Guidance scale (e.g. `3.0` with `--sampler euler`) |
| `--sampler <name>` | `lcm` (default) \| `euler` \| `piflow` | Denoising step rule |
| `--knots <csv>` | auto (6-step LCM or 4-step `piflow`) | Strictly decreasing sigma schedule in `[0, 1]` |
| `--dwd-adapter <path>` | optional (`off` / `none` to clear) | `pi-H3` `SolH3DWDHead` `.safetensors` (bypasses Video VAE Decoder) |
| `-o` / `--output <path>` | required | Output `.mp4`, `.png`/`.jpg`/`.webp` (auto `--frames 1`), or batch dir |
| `--size <spec>` | `0.92mp` (default), `0.5mp`, or `WxH` | Target resolution (`--width` / `--height` also supported) |
| `--frames <n>` / `--seed <n>` | guide length (`1` for image out, `73` T2V) / `0` | Output frame count (`1` or `17k+5`) and RNG seed |
| `--quant <part>=<type>` | repeatable | `dit=bf16\|int8\|int4\|w4a8`, `dense=f16\|fp8\|int8`, `sparse=fp8\|int8`, `vae-enc=int8\|fp16`, `vae-dec=int4\|int8`, `text=int8\|int4`, `audio=fp32` |
| `--w4a4-weights <path>` | optional | Load a pre-calibrated W4A4 sidecar `.safetensors` directly |
| `--lora <spec>` | repeatable (`file[:strength[:fold\|branch\|ref]]` or `none`) | LoRA stack (use `:branch` on self-contained INT4 checkpoints) |
| `--audio <mode\|path>` | `forced` (default) \| `generate` \| `none` | Pin ref audio, generate via DiT+BigVGAN, omit audio, or pass audio path |
| `--spark <on\|off>` | `on` (`--spark-warmup 2`, `--spark-topk 0.20`, `--spark-tau`, `--spark-min-rows`) | Toggle or tune Spark-H3 sparse attention |
| `--ref-tokens <spec>` | `full` (default) \| `codec[:drop]` \| `pcrg[:drop[:sigma]]` | Opt-in reference-token pruning (H.264 CodecOPSD or training-free PCRG) |
| `--ref-mask <path>` | optional (`off` / `none`) | Custom foreground/keep mask video or image |
| `--step-cache <mode>` | `off` (default) \| `reuse` \| `tea` \| `taylor` | Optional step caching (`--reuse-blocks`, `--reuse-anchor`, `--step-cache-thresh`) |
| `--vram-budget <spec>` | `auto` (default) \| `6gb` \| `8gb` \| `12gb` \| `16gb` \| `<MiB>mb` | Explicit VRAM ceiling controlling block residency, VAE batch & Qwen ring |
| `--window-frames <n>` | `0` (auto) or `17k+5` | MultiDiffusion temporal window length for long-video `O(1)` VRAM |
| `--window-overlap <n>` | `0` (auto) or frames | Overlap between adjacent MultiDiffusion windows |
| `--window-rope <mode>` | `local` (default) \| `global` | Temporal RoPE coordinate mode across windows |
| `--encode-cache <on\|off>` | `on` (default) | Reuse ref/prompt encodings across seeds & daemon renders |
| `--preload-codecs <on\|off>` | `off` (`on` in `tela serve`) | Keep encoders/decoders resident across consecutive renders |
| `--preview <auto\|on\|off>` | `auto` (TTY stderr) | Monochrome Sfumato live half-block preview HUD |
| `--device <n>` | `0` | CUDA device index |

**Environment variables:** `H3_MODELS` (model directory root; fallback `~/ComfyUI/models`), `H3_CACHE` (W4A4 auto-calibration cache; default `~/.cache/h3`), `NO_COLOR` (forces 7-bit ASCII banner/HUD).

### `tela serve` HTTP/JSON API

| Endpoint | Request / Parameters | Response (`200 OK`, JSON) |
|---|---|---|
| `GET /health` | — | `{"ok":true,"ready":true,"abi_version":2,"gpu":"RTX 4090","vram_free_mb":...,"vram_total_mb":...,"preload_codecs":true,"renders":...}` |
| `POST /free` | Empty body (`Content-Length` optional) | Parks DiT & releases codecs/arena → `{"ok":true,"vram_free_mb":...,"vram_total_mb":...}` |
| `POST /render` | JSON object: `prompt` (required), `out` (required), `refs` (`string[]`, optional), `prompt_neg`, `cfg`, `sampler` (`lcm\|euler\|piflow`), `dwd_adapter`, `size`, `width`, `height`, `frames`, `seed`, `audio` (`forced\|generate\|none`), `ref_mask`, `vram_budget`, `window_frames`, `window_overlap`, `window_rope`, `options` (`"key=value"[]`) | `{"ok":true,"out":"...","wall_ms":...,"dit_ms":...,"encode_ms":...,"pack_ms":...,"restore_ms":...,"sample_ms":...,"decode_ms":...,"io_ms":...,"cache_hit":false,"frames":73,"width":736,"height":1312,"audio_samples":...,"audio_rate":...}` |

Malformed requests return structured `400 Bad Request` (`{"ok":false,"error":"..."}`) without mutating server state.

---

## License & Acknowledgments

Built by **Sfumato AI** ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)). MiniMax-H3 base model weights are subject to MiniMax's model license; pre-quantized INT4 weights are published at [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4).

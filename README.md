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
  <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><strong>Weights (11.77 GB INT4)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/sfumato-ai/tela-showcase"><strong>Full-HD Showcase &amp; Metrics</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/sfumato-ai/ComfyUI-Tela"><strong>ComfyUI-Tela Node</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/calibration.md"><strong>Calibration</strong></a>
  &nbsp;·&nbsp;
  <a href="skills/tela/SKILL.md"><strong>Agent Skill</strong></a>
</p>

# tela

**One bare-metal C++20/CUDA binary for MiniMax-H3 — +81% faster than ComfyUI with zero Python, zero PyTorch, and zero libtorch.**
It runs the entire ~54B multimodal stack (20B DiT + Qwen3-VL 32B + 2.4B ViT3D Video VAE + BigVGAN Audio) on consumer GPUs down to **6 GB VRAM** with **+0.0–0.6% streaming overhead** and zero OOMs.

- **+81% faster than ComfyUI (apples-to-apples):** 26.7 s vs 48.3 s on RTX 4090 (1.81×), and 67.2 s vs 117.4 s on RTX 3090 (1.75×) on identical 6-step 0.92 MP Ref2VA — with zero step-cache tricks.
- **6 GB VRAM zero-OOM streaming:** Hardware-verified under real driver VRAM caps (5.44–5.51 GiB peak) via 2 MiB hugepage double-buffered streaming from host RAM (32–64 GB host RAM recommended).
- **One 11.77 GB INT4 checkpoint, two Tensor Core precisions:** Loads in 1.02 s (0 s calibration) and runs both **W4A4** (1,004 TOPS isolated) and **W4A8** (8-bit activations, −31.6% flicker, closes 73–74% of Step-5/6 detail gap).
- **All modalities in one binary:** Ref2VA character swap, Multi-Ref, I2V, FL2VA T2V + stereo audio, native 4 MP stills (**15.1 s** 25-step base — faster and +43% sharper than 8-step ComfyUI Krea 2 Turbo at 17.5 s), and decoder-free **Stanford pi-H3 DWD** (**6.9 s** for 3 s 736p, 0 Video VAE Decoder).
- **60 s+ flat-VRAM long video:** MultiDiffusion overlapping temporal windows hold constant O(1) VRAM (−0.01% delta from 6 s to 60 s) with 1.001× linear runtime.
- **Zero-leak production hardened:** 27/27 ASan+UBSan+LSan PASS, `compute-sanitizer` 0 errors / 0 hazards, 0 register spills across all 161 CUDA kernels, 0 MiB drift across 10-render server soak, and sharp inline **Kitty Graphics Protocol** final preview inside Ghostty / Kitty / WezTerm.

<p align="center">
  <img src="docs/assets/fig_speedup_vs_comfyui.png" alt="Speedup and Wall-Clock Render Time vs ComfyUI on RTX 4090 and RTX 3090" width="100%">
</p>

<p align="center">
  <img src="docs/assets/cli-hud-live.gif" alt="Live RTX 3090 PTY capture of tela CLI HUD with Kitty Graphics Protocol sharp final preview" width="100%">
  <br>
  <sub><em>Live RTX 3090 PTY capture (<code>tela render --preview on</code>): steps 1–6 denoise live in TrueColor half-blocks, then snap instantaneously from in-memory decoded RGB into a razor-sharp inline photo via Kitty Graphics Protocol (&lt;3 ms CPU, 0 disk reads; automatic half-block fallback on SSH/tmux).</em></sub>
</p>

---

## Visual Proof of Work — Every Modality

> **Why *La Dama con l'Ermellino*?** *Sfumato* ("in the manner of smoke") is Leonardo da Vinci's painting technique. To test zero-shot identity preservation, Renaissance costume detail, lip-sync, low-light relighting, and cross-domain transfer with **zero subject LoRA training**, we bring Leonardo's public-domain *Lady with an Ermine* (c. 1489) out of her painting into a studio character sheet (alongside *Giulia*, a modern Milanese editorial sheet) and run every modality `tela` supports.
>
> **Click any GIF or preview** to open the full **HD MP4 (with audio)** or **lossless 4 MP PNG** on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) (raw logs: [4090 JSON](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/metrics_4090.json) · [3090 JSON](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/metrics_3090.json)).

### 1 · Ref2VA Character Swap — Precision & 6 GB Streaming
**RTX 4090 · 3 s (73 f) · 736×1312 · Forced Audio · Seed 1489 · ComfyUI INT8 baseline: 48.3 s (4090) / 117.4 s (3090) · ComfyUI at 6 GB: OOM**

| Guide (3 s) | INT8 Oracle (23.4 GB) | ★ W4A8 (15.7 GB) | W4A4 (15.7 GB) | 6 GB Streaming (5.5 GB) |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-3s.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a4.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_6gb.mp4) |
| Motion + 48 kHz audio<br>[Final Sheet](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) | DiT **27.5 s** · Dec 2.7 s<br>Reference oracle | DiT **33.6 s** · Dec 2.7 s<br>**20.85 dB** · 0.858 SSIM | DiT **24.1 s** · Dec **1.4 s**<br>19.47 dB · 0.837 SSIM | DiT **33.6 s (+0.0%)**<br>**5,513 MiB** peak · 20.56 dB |

*Need even faster Ref2VA?* Opt-in [CodecOPSD](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_codecopsd.mp4) prunes reference tokens down to **18.9 s DiT / 25.0 s wall** (1.94× vs ComfyUI).

### 2 · Ref2VA Multi-Scene Showcase — *La Dama* Everywhere (W4A8 · 11.9 GB DiT · RTX 4090)
**Zero subject LoRA · Forced 48 kHz audio (guides) & generated 32 kHz BigVGAN audio (pure Ref2VA) · ComfyUI INT8 baseline: ~48–60 s (4090)**

| Night Car (Low-Light · 39.9 s) | Alpine Mountain (50.4 s) | Night Car Hands (59.7 s) | Candlelit Palazzo + Ermine (24.5 s) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crash_car_w4a8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crash_car_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_palazzo_ermine_w4a8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_palazzo_ermine_w4a8.mp4) |
| **26.16 dB · 0.927 SSIM**<br>[Guide](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/drive-car-night-3s.mp4) · [W4A4 29.2 s](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a4.mp4) | **41.7 s DiT** · 1280×736<br>Forced audio · [Guide](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-mountain-3s.mp4) | **48.7 s DiT** · 1120×864<br>Forced audio · [Guide](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crash-3s.mp4) | **18.6 s DiT** · 736×1024<br>Pure Ref2VA + BigVGAN audio |

Also rendered in pure Ref2VA: [*La Dama* Rainy Tokyo Shinjuku Walk (26.4 s wall, 22.3 s DiT, BigVGAN audio)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_tokyo_walk_w4a8.mp4) · [*Giulia* Night Car Swap (39.1 s wall, W4A8)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/giulia_car_w4a8.mp4).

### 3 · Zero-Shot Ref-to-Image at Native 1.5 MP & 4 MP (No LoRA · 25 Steps · RTX 4090)
**10.4 s warm at 1.5 MP (1088×1472) · 18.5–19.1 s warm at 4 MP (1728×2368) · Zero upscaler, zero subject LoRA**

| Painting (1489) → Final Sheet | Milan Sidewalk Café (4 MP · 19.1 s) | Tokyo Shinjuku Neon (4 MP · 18.5 s) | Milan Art Gallery Flash (4 MP · 18.6 s) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_con_ermellino.jpg" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_con_ermellino.jpg) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash.png) |
| Leonardo da Vinci<br>[Final Sheet](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) | **4 MP PNG** (14.1 s DiT)<br>[1.5 MP (10.5 s)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_15mp_milan_cafe.png) | **4 MP PNG** (13.6 s DiT)<br>[1.5 MP (10.5 s)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_15mp_tokyo_neon.png) | **4 MP PNG** (13.6 s DiT)<br>[1.5 MP (10.4 s)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_15mp_gallery_flash.png) |

### 4 · Image-to-Video (I2V + BigVGAN Stereo Audio · 736×1024 · 73 f · RTX 4090)
**ComfyUI INT8 baseline: ~27.3 s est. (4090) → `tela` W4A4: 15.1 s wall (~1.8× faster)**

| Input 4 MP Frame | I2V · INT8 (22.3 GB) | ★ I2V · W4A8 (17.2 GB) | I2V · W4A4 (16.5 GB) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="190">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="190">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="190">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a4.gif" width="190">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a4.mp4) |
| From Section 3 | Wall **19.6 s** · DiT 13.4 s<br>32 kHz BigVGAN audio | Wall **22.0 s** · DiT 17.2 s<br>**21.64 dB** · 0.743 SSIM | Wall **15.1 s** · DiT **11.5 s**<br>21.40 dB · Dec **1.12 s** |

### 5 · Multi-Ref Compositional Video (736×1024 · 73 f · W4A8 · BigVGAN Audio · RTX 4090)

| Character Ref (`<Picture 1>`) | Prop Ref (`<Picture 2>`) | Multi-Ref Output · W4A8 (23.3 s Wall) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/giulia_sheet_final.jpg" width="290">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/giulia_sheet_final.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/prop_sunglasses_espresso.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/prop_sunglasses_espresso.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/giulia_multiref_milan.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/giulia_multiref_milan.mp4) |
| Giulia Final Sheet (3776×2021) | Tortoiseshell glasses + espresso cup | DiT **18.9 s** · Dec 2.2 s · 17.4 GB<br>Transfers rivets, cup, outfit & 32 kHz audio |

### 6 · Text-to-Video + Synchronized BigVGAN Audio (FL2VA + LightX2V 8-Step · 1280×704 · 73 f · RTX 3090)
**FL2VA INT8 + LightX2V 8-step Turbo (`euler`, `shift=6/3`, `CFG=1.0`, `vae-dec=int8`) — zero Bayer/VAE grid, organic 35mm cinema texture**

| Tokyo Lantern Alley (Audio) | Macro Espresso Extraction (Audio) | Amalfi Coastal Cliffs (Audio) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_fl2va.gif" width="265">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_tokyo_neon_fl2va.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_fl2va.gif" width="265">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_espresso_macro_fl2va.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_fl2va.gif" width="265">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_amalfi_cliffs_fl2va.mp4) |
| RTX 3090 · DiT **65.9 s** · Dec 5.2 s<br>Stereo 32 kHz rain & izakaya hum | RTX 3090 · DiT **65.9 s** · Dec 5.2 s<br>Stereo 32 kHz espresso hiss & pour | RTX 3090 · DiT **65.9 s** · Dec 5.1 s<br>Stereo 32 kHz ocean surf & breeze |

### 7 · Stanford pi-H3 Decoding Without a Decoder (1280×736 · 73 f · 0 Video VAE Decoder)
**Bypasses the 2.4B Video VAE Decoder via native 8-block `SolH3DWDHead` (51.72 dB vs PyTorch) · ComfyUI 6-step T2V baseline: ~44.5 s est. (4090)**

| pi-H3 2-Step DWD (6.9 s on 4090 · 16.8 s on 3090) | pi-H3 4-Step DWD (10.2 s on 4090 · 25.5 s on 3090) |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/pih3_2step_dwd.gif" width="380">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/pih3_2step_dwd.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/pih3_4step_dwd.gif" width="380">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/pih3_4step_dwd.mp4) |
| 3090: DiT **11.8 s** + DWD 5.0 s (14.6 GB) · 4090: **6.87 s total** | 3090: DiT **20.4 s** + DWD 5.0 s (14.6 GB) · 4090: **10.18 s total** |

### 8 · Native 4 MP Still Showdown: `tela` Base H3 (25 Steps) vs ComfyUI Krea 2 Turbo (8 Steps)
**1728×2368 · RTX 4090 warm · Exact same prompts & seeds · `tela` 25-step base averages 15.1 s vs ComfyUI Krea 2 Turbo 17.5 s avg (18.3 s on shown scenes) with +43.3% higher Laplacian detail**

| tela Base 25-Step (15.1 s) | ComfyUI Krea 2 (18.3 s) | tela Base 25-Step (15.0 s) | ComfyUI Krea 2 (18.3 s) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_noturbo_25step_cfg1_sparkoff_4mp.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_noturbo_25step_cfg1_sparkoff_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_krea2_4mp.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_krea2_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_noturbo_25step_cfg1_sparkoff_4mp.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_noturbo_25step_cfg1_sparkoff_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_krea2_4mp.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_krea2_4mp.png) |
| **15.1 s** warm · **+43.3%** detail (Lap var 433) | 18.3 s warm (Lap var 302) | **15.0 s** warm · DiT 10.6 s · Dec 1.6 s | 18.3 s warm (ComfyUI INT8) |

---

## Installation

### 1. Install the Binary

**Prebuilt release** (Linux & Windows · fatbin `sm_86;sm_89;sm_120` · requires NVIDIA driver supporting CUDA 12.8+ and `ffmpeg` in `PATH`):

```bash
# Download tela-linux-x86_64.tar.gz (or tela-windows-x86_64.zip) from GitHub Releases
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela --version   # sfumato tela 0.1.0 (abi v2)
```

**Or build from source** (CUDA 12.8+, CMake 3.28+, Ninja, `g++-13`/`g++-15` or MSVC 2022):

```bash
git clone https://github.com/sfumato-ai/tela.git && cd tela
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build --parallel && cmake --install build --prefix ~/.local
```

### 2. Model Directory & Weights

`tela` shares your existing ComfyUI folder (`export H3_MODELS=~/ComfyUI/models`) so you never duplicate Qwen3-VL or VAE weights:

```text
$H3_MODELS/
├── diffusion_models/
│   ├── minimax-h3-ref2va-v1.3-int4.safetensors          # 11.77 GB Sfumato INT4 (W4A4 + W4A8)
│   └── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors  # optional INT8 oracle
├── text_encoders/
│   └── qwen3-vl-32b-instruct-int8/                      # Qwen3-VL 32B multimodal encoder
├── vae/
│   ├── minimax_h3_video_vae_bf16.safetensors            # 2.4B ViT3D Video VAE
│   └── minimax_h3_audio_vae_bf16.safetensors            # BigVGAN Audio VAE
└── loras/
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors          # 6-step Ref2VA LoRA
    └── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors  # optional 8-step T2V LoRA
```

Download the self-contained **11.77 GB** INT4 checkpoint (`0 s` calibration, `1.02 s` load) and verify your setup:

```bash
export H3_MODELS=~/ComfyUI/models
mkdir -p "$H3_MODELS/diffusion_models"
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-v1.3-int4.safetensors \
  --local-dir /tmp/h3-dl --local-dir-use-symlinks False
mv /tmp/h3-dl/dit/minimax-h3-ref2va-v1.3-int4.safetensors "$H3_MODELS/diffusion_models/"

tela doctor   # checks GPU, sm_arch, 6–24 GB residency plan, models, cache, and ffmpeg
```

---

## How to use it

### CLI

One copy-paste command per task. Omit `-o` to auto-save timestamped files into `$TELA_OUTPUT_DIR` (`~/tela-output/`); pass `--seed -1` for a random seed; add `--preview on` for the live HUD + sharp Kitty Graphics final photo.

```bash
# 1. Ref2VA Character Swap (W4A8 HQ · 11.9 GB DiT · forced guide audio)
#    Reference images map to <Picture 1>, <Picture 2>, ...; reference video maps to <Video 1>.
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching exact camera motion, lighting, and lip-sync." \
  -o swap.mp4

# 2. Multi-Ref Compositional Video (<Picture 1> character + <Picture 2> prop + generated stereo audio)
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref character.png:0.92mp --ref prop.png:512x512 --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> wears the sunglasses and lifts the espresso cup from <Picture 2> at a sunlit Milanese cafe." \
  -o multiref.mp4

# 3. Image-to-Video (I2V + BigVGAN stereo audio · 15.1 s warm in W4A4 on RTX 4090)
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=int4 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: gentle breeze moves her hair as she takes a slow sip of espresso, soft street chatter and porcelain clink." \
  -o i2v.mp4

# 4. Text-to-Video + BigVGAN Stereo Audio (FL2VA + LightX2V 8-step · clean cinema texture)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --option shift=6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt @t2v_prompt.txt -o t2v.mp4

# 5. Zero-Shot Ref-to-Image at Native 4 MP (zero LoRA · 25 steps · 18.3 s warm on 4090)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-dec=int8 --lora none --sampler euler --cfg 1.0 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --ref face.png:640x768 --size 1728x2368 --frames 1 --seed -1 \
  --prompt "Candid 35mm street portrait of the woman from <Picture 1> in Milan, natural afternoon sun." \
  -o portrait_4mp.png

# 6. Fast Text-to-Image (auto --frames 1 on .png/.jpg/.webp · 4.6 s at 2 MP / 7.1 s at 4 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1216x1664 --seed -1 --prompt "Candid sunlit Milanese sidewalk cafe portrait, 24mm f/1.8" -o cafe.png

# 7. Stanford pi-H3 Decoding Without a Decoder (2-step · 6.87 s on 4090 · 0 Video VAE Decoder!)
tela render \
  --sampler piflow --dwd-adapter pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --knots 0.993767,0.865340,0.0 --size 1280x736 --frames 73 --audio none \
  --prompt "Golden-hour Venice Grand Canal gondolas gliding beneath a stone bridge" -o venice_dwd.mp4

# 8. 6 GB GPU Zero-OOM Streaming (5.5 GiB peak VRAM · +0.0% DiT overhead vs resident W4A8)
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --prompt @prompt.txt -o swap_6gb.mp4

# 9. 60 s+ Flat-VRAM Long Video (MultiDiffusion overlapping windows · O(1) VRAM)
tela render --window-frames 141 --window-overlap 39 --window-rope local \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=int4 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref long_60s_guide.mp4 --audio forced --prompt @prompt.txt -o long_60s.mp4
```

<details>
<summary><strong>FlowMatch Euler + Classifier-Free Guidance (<code>--cfg</code> + <code>--prompt-neg</code>)</strong></summary>

```bash
# Note: Official MiniMax-H3 is CFG-distilled (use --cfg 1.0 by default);
# explicit --cfg > 1.0 + --prompt-neg is supported for custom fine-tunes / negative steering:
tela render --sampler euler --cfg 3.0 --lora none \
  --knots 1.0,0.94,0.86,0.75,0.60,0.42,0.22,0.08,0.0 --size 1024x1024 --frames 1 \
  --prompt "Macro ceramic espresso cup on basalt stone, morning raking light" \
  --prompt-neg "blurry, flat lighting, plastic texture, oversaturated" -o espresso_cfg.png
```

</details>

### Swapping Weights, Precision & LoRAs

| Goal | Exact Flags | Notes |
|---|---|---|
| **Fastest INT4 (`W4A4`)** | `--checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=int4` | 11.9 GB DiT · 1.02 s load · 0 s calib |
| **HQ Skin / Low Flicker (`W4A8`)** | `--checkpoint minimax-h3-ref2va-v1.3-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8` | Same 11.77 GB file · −31.6% flicker |
| **Full INT8 Oracle** | `--checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors --quant dit=int8 --quant vae-dec=int8` | 21.0 GB DiT · best for 25-step base stills |
| **LoRA on INT4 (`:branch`)** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch` | Runtime BF16 branch — no re-quantization |
| **LoRA on INT8 (`:fold`)** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0` | 0 ms runtime cost (`--lora none` clears preset) |
| **Ref-Only CodecOPSD LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Prunes reference tokens (18.9 s DiT on 4090) |
| **Bake Custom Folded INT4** | `tela quantize --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_int4.safetensors` | ~22 s on 4090 → 0 ms LoRA cost + 1.02 s load |

### Server (`tela serve`)

Keep DiT weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm across requests (**0 MiB VRAM drift** over 10 renders; `POST /free` reclaims **12.69 GiB** on demand and restores in 473 ms). Requests execute serially on the bound GPU and return synchronous JSON on completion.

```bash
# Start persistent HTTP/JSON daemon
tela serve \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

# 1. Readiness & live VRAM
curl -s http://127.0.0.1:8765/health
# -> {"ok":true,"device":0,"gpu":"NVIDIA GeForce RTX 4090","vram_used_mib":12185,"vram_total_mib":24564,"resident_blocks":50}

# 2. Submit synchronous render job
curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  "prompt": "@/abs/prompt.txt",
  "size": "0.92mp",
  "seed": -1,
  "audio": "forced",
  "out": "/abs/out.mp4"
}'
# -> {"ok":true,"out":"/abs/out.mp4","frames":73,"width":736,"height":1312,"encode_ms":1820,"dit_ms":33560,"decode_ms":2730,"total_ms":38940}

# 3. Evict weights & codecs to reclaim ~13 GiB VRAM without stopping the server
curl -s -X POST http://127.0.0.1:8765/free
# -> {"ok":true,"freed_mib":12994}
```

---

## Quantitative Benchmarks & Systems Plates

All metrics are real wall-clock measurements on **RTX 4090 (`sm_89`, 400 W)** and **RTX 3090 (`sm_86`, 300 W)** with zero step-cache cheat.

<p align="center">
  <img src="docs/assets/fig1_pareto_ref2va.png" alt="Figure 1: Ref2VA Speed-VRAM Pareto Frontier and Single-File Precision Retention" width="100%">
</p>

| Mode (`--quant`) | DiT VRAM | `crush-092mp` DiT (3 s · 0.92 MP) | Free-Run `rel_l2` ↓ | `swap_00270` DiT (8.71 s · 209 f) | Wall Flicker ↓ | Cold Load (4090 / 3090) |
|---|---:|---:|---:|---:|---:|---:|
| **ComfyUI Baseline (INT8)** | 21.0 GB (23.3 GB peak) | 34.6 s (48.3 s E2E) | — | ~165 s est. | — | ~18 s |
| **`tela` `dit=int4` (W4A4 Fast)** | **11.9 GB (−43.9%)** | **23.92 s** (26.67 s E2E, **1.81×**) | 0.2855 | **107.0 s** | 0.687 | **1.02 s** / **1.24 s** |
| **★ `tela` `dit=w4a8` (W4A8 HQ)** | **11.9 GB (−43.9%)** | 33.43 s *(folded)* / 39.97 s *(`:branch`)* | **0.2772** | 132.5 s | **0.470 (−31.6%)** | **1.13 s** / **1.24 s** |
| **`tela` `dit=int8` (INT8 Oracle)** | 21.0 GB | 27.89 s (34.60 s E2E, 1.40×) | 0.1795 | 116.6 s | 0.599 | ~4 s |

<p align="center">
  <img src="docs/assets/fig2_memory_streaming.png" alt="Figure 2: Zero-OOM VRAM Budget Streaming (6-24 GB), 10-Render 0 MiB Soak, and Cold-Load Breakdown" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig3_kernels_architecture.png" alt="Figure 3: Custom W4A4/W4A8 CUDA Tensor Core GEMM Throughput and End-to-End Stage Breakdown" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig4_still_4mp_benchmark.png" alt="Figure 4: Native 2 MP and 4 MP Still-Image Latency, Detail Sharpness, and 8px ViT3D VAE Grid 2D FFT Analysis" width="100%">
</p>

---

## ComfyUI Drop-In Node (`sfumato-ai/ComfyUI-Tela`)

Want **11.77 GB** MiniMax-H3 `W4A4` & `W4A8` inside ComfyUI with **zero `nvcc` and zero `libtorch`**? Install [**`sfumato-ai/ComfyUI-Tela`**](https://github.com/sfumato-ai/ComfyUI-Tela) — ships prebuilt pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` (8 C ABI symbols, 0 register spills across 161 kernels) with a drop-in **`Load MiniMax-H3 INT4 (Tela)`** node and full native `LoraLoader` / `rgthree` support (208/208 LoRA keys bit-exact).

| ComfyUI Loader (RTX 4090 · 3 s 73 f 0.50 MP + Pika LoRA) | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 (`Singularity v1.3`) | 20.97 GB | 23.76 GB | baseline | — |
| **`ComfyUI-Tela` `W4A4 (Fast)`** | **11.77 GB (−43.9%)** | **17.49 GB (−6.27 GB)** | **26.80 dB** | **0 B** |
| **★ `ComfyUI-Tela` `W4A8 (High Quality)`** | **11.77 GB (−43.9%)** | **17.48 GB (−6.29 GB)** | **28.55 dB** | **0 B** |

---

## Complete Feature Inventory

Everything engineered from scratch in C++20/CUDA inside `tela`:

### 1. Quantization & Calibration
- **Full-Hessian Coupled HSVDQuant + Hadamard-Domain GPTQ (`tools/calibrate_full_hessian.py`):** 200 empirical `[K, K]` Hessians `H = E[XᵀX]` across 18 multi-domain clips × 6 timesteps (295.3M token evaluations), coupled alternating deflation (`g=256, r=32, T=3`) with Group-ActOrder — cuts Hessian error by −56.69%, free-run `rel_l2` by −29.6%, and boosts held-out OOD PSNR by +3.13 dB (+0.096 SSIM).
- **Single Self-Contained 11.77 GB INT4 Format (`tela quantize`):** Packs quantized weights, per-group scales, Walsh-Hadamard `H_256` smooth vectors, and rank-32 BF16 SVD factors into one `.safetensors` file that loads in **1.02 s** (0 s calibration) and drives both `W4A4` and `W4A8`.
- **Dual-Mode LoRA Engine (`:fold`, `:branch`, `:ref`):** Zero-overhead weight folding on INT8/custom INT4 (`:fold`), runtime BF16 branch adapters on immutable INT4 checkpoints (`:branch`), and ref-row-only streamed branches for CodecOPSD (`:ref`).

### 2. Custom Zero-Spill CUDA Kernels (0 Spills across 161 Kernels on `sm_86` & `sm_89`)
- **Hand-Tuned PTX `W4A4` GEMM (`mma.m16n8k64.s32.s4.s4`):** Packed `__half2` epilogue accumulators, `cp.async` double-buffered shared-memory pipelines, fused rank-32 BF16 SVD residual & DualSwiGLU activation — **1,003.8 TOPS** isolated on RTX 4090.
- **Native `W4A8` Mixed-Precision GEMM (`mma.m16n8k32.s32.s8.s8`):** 9-instruction SWAR signed `s4→s8` register unpack reading the exact same INT4 weights with 8-bit dynamic activations (408–424 TOPS on 4090, 146–158 TOPS on 3090).
- **Fused Online Quantization + Walsh-Hadamard `H_256`:** Warp-shuffle butterfly Walsh-Hadamard transform fused directly with per-group absmax reduction and INT4/INT8 packing in a single kernel launch.
- **Fused QKV→Attention HBM Elision & DualSwiGLU:** Eliminates intermediate global-memory round-trips across all 50 DiT blocks.

### 3. Attention & Token Pruning
- **Spark-H3 Block-Sparse Attention (`2d/20%`):** `<48 KB` SMEM `reblock`, pinned-host `ReblockCache` prefetch, and Stage-2 Online Softmax PV-Skip for multi-frame video; automatically routes `--frames 1` stills to full dense FlashAttention (`MSE = 0.0`, 168 dB parity).
- **SageAttention FP8 (`sm_89`) & Tile-Median INT8 (`sm_86`):** Full-rate `mma.m16n8k32.f16.e4m3` P·V on Ada and tile-median-centered INT8 P·V on Ampere.
- **Opt-In Reference-Token Pruning (`--ref-tokens`, `--ref-mask`):** H.264 motion-vector & residual **CodecOPSD** (`--ref-tokens codec[:drop]`), training-free 3-tier **PCRG** (`--ref-tokens pcrg[:drop[:sigma]]`), and arbitrary foreground keep masks (`--ref-mask`).
- **Opt-In Step Caching (`--step-cache`):** Supports `reuse` (LCM-safe reference-row KV reuse), `tea`, and `taylor` (all off by default so benchmarks never cheat).

### 4. Video VAE, Audio VAE & Decoder-Free `pi-H3`
- **TileShare ViT3D Video VAE Decoder (`k=6`):** Resident 1.22 GB W4A4/INT8 ViT3D decoder with spatial tile token sharing — **1.41× faster** (1.29 s 4090 / 3.27 s 3090 for 73 f 0.92 MP), −334 MiB scratch, 41.7–42.5 dB PSNR; switchable `--quant vae-dec=int8` for zero-grid 2–4 MP photography and clean FL2VA T2V.
- **Native Stanford `pi-H3` `SolH3DWDHead` (`--sampler piflow --dwd-adapter`):** 8-block `NonCausalViT3DDecoder` (612.9 MiB INT8 ConvRot, **51.72 dB PSNR** vs PyTorch) bypassing the 2.4B Video VAE Decoder completely (6.87 s 2-step / 10.18 s 4-step on 4090).
- **Chunked BigVGAN Stereo Audio VAE:** Supports `--audio forced` (pin guide soundtrack), `--audio generate` (joint DiT + BigVGAN 32 kHz stereo AAC), `--audio <path>`, or `--audio none`.

### 5. Memory, Streaming & Long-Video Architecture
- **2 MiB Hugepage Async Double-Buffered `Ring` Streaming:** Streams DiT blocks (`0/50` to `50/50` resident) and 32B Qwen3-VL weights over PCIe (26.9 GB/s 4090 / 24.0 GB/s 3090), offloads `token_refiner`, and micro-batches VAE decode to fit inside **6 GB VRAM** (5.44 GiB peak, +0.0–0.6% DiT overhead, `R=0/50` floor at 3.61 GiB).
- **MultiDiffusion Flat-VRAM Long Video (`--window-frames`, `--window-overlap`, `--window-rope`):** Pyramid-blended overlapping temporal windows on MiniMax-H3's `5k+2` latent grid for 60 s+ clips at O(1) VRAM (−0.01% delta) and 1.001× linear scaling.
- **Qwen3-VL 32B Sheet KV Prefix Cache & Async Codec Overlap:** Automatically caches `<Picture 1..N>` vision+text KV prefixes across prompts/renders (0.0 ms sheet re-encode) and overlaps Video VAE encode asynchronously with Qwen decoding.
- **Virtual Memory Management (`cudaMallocAsync` / VMM Heap) & `POST /free`:** Zero fragmentation, 0 MiB drift across 10 consecutive renders, and 12.69 GiB instant VRAM eviction with 473 ms restore.

### 6. Modalities, Samplers, CLI UX & Cross-Platform Engineering
- **All Modalities in One Binary:** Ref2VA, Multi-Ref (`<Picture 1..N>` + `<Video 1>`), I2V, FL2VA T2V + Audio, 1.5–4 MP Zero-Shot Ref-to-Image, T2I, and `pi-H3` DWD; supports `lcm`, `euler` + `--cfg` + `--prompt-neg` + dual-clock `--option shift=V/A`, and `piflow` samplers with arbitrary `--knots`.
- **Ergonomic CLI, Live HUD & Kitty Graphics Sharp Preview:** Live 24-bit TrueColor half-block terminal denoising preview (`--preview auto|on|off`, `NO_COLOR` 7-bit fallback) that snaps instantaneously on decode completion from the in-memory RGB buffer into a **razor-sharp inline photo** (max 256 px long edge, ~145 KB payload, `<3 ms` CPU, 0 disk reads) via zero-dependency **Kitty Graphics Protocol** (`a=T,f=24`, auto-detected in Ghostty / Kitty / WezTerm / Konsole, override via `TELA_PREVIEW_PROTO=kitty|ansi`); optional `-o` auto-naming into `$TELA_OUTPUT_DIR`, `--seed -1` cryptographic RNG, `tela doctor [--json]`, 77 ms clean `SIGINT` exit restoring terminal cursor.
- **Portable Linux + Windows C++20 & Clean C ABIs:** Zero-dependency `core/os` layer, 14-symbol `libh3` / `libtela` ABI v2 + 8-symbol standalone `libtela_w4a4.so` / `tela_w4a4.dll` (`-fvisibility=hidden`, version-scripted, `$ORIGIN` RPATH), GitHub Actions fatbin CI (`sm_86;89;120`).
- **Verification Gates:** 27/27 CTest PASS under ASan+UBSan+LSan (0 leaks), `compute-sanitizer` (`memcheck` + `racecheck`) 0 errors / 0 hazards, 0 compiler warnings (`g++-13`, `g++-15`, MSVC 2022), 7/7 dual-GPU `h3-validate` PASS.

---

## CLI & HTTP Quick Reference

<details>
<summary><strong>Full CLI Subcommands, Flags, Defaults &amp; Environment Variables</strong></summary>

### Subcommands
- `tela render [flags]` — Run a single image or video render.
- `tela serve [--listen host:port] [flags]` — Persistent HTTP/JSON server keeping weights & Qwen KV prefix cache warm.
- `tela doctor [--json]` — Inspect GPU, `sm_arch`, 6–24 GB residency plan, model paths, W4A4 cache, and `ffmpeg`.
- `tela quantize --in <int8.safetensors> [--lora <spec>] -o <int4.safetensors>` — Bake a custom folded 11.77 GB INT4 checkpoint.

### Core Flags (One Per Row)

| Flag | Default | Values / Purpose |
|---|---|---|
| `--models <dir>` | `$H3_MODELS` or `~/ComfyUI/models` | Model root (`diffusion_models/`, `text_encoders/`, `vae/`, `loras/`) |
| `--checkpoint <file>` | preset default | DiT `.safetensors` checkpoint (INT4 or INT8) |
| `--ref <path[:size]>` | none (repeatable) | Reference image `<Picture 1..N>` (`:WxH` or `:Xmp`), guide `<Video 1>`, or audio |
| `--prompt <text\|@file>` | required | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt (used when `--cfg > 1.0`) |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--size <WxH\|Xmp>` | `0.92mp` | Output resolution (e.g. `1280x704`, `1728x2368`, `0.92mp`) |
| `--frames <N>` | auto (`1` for image ext, guide len for video) | Frame count (`1` for stills, `17k+5` e.g. `73`, `124`, `209` for video) |
| `--seed <N>` | `0` | Deterministic RNG seed (`-1` for cryptographic random seed) |
| `--sampler <name>` | `lcm` | `lcm`, `euler`, or `piflow` |
| `--knots <csv>` | Pika 6-step ladder | Comma-separated sigma schedule ending in `0.0` |
| `--cfg <float>` | `1.0` | Classifier-free guidance scale (`1.0` for distilled H3; `>1.0` enables `--prompt-neg`) |
| `--option shift=<V/A>` | `12/3` | Dual-clock video/audio flow shift (e.g. `6/3` for LightX2V 8-step FL2VA) |
| `--dwd-adapter <path>` | off | Stanford `pi-H3` `SolH3DWDHead` `.safetensors` (bypasses Video VAE Decoder) |
| `--quant <part>=<type>` | `dit=int4, vae-dec=int4, vae-enc=int8, text=int8` | Repeatable: `dit=bf16\|int8\|int4\|w4a8`, `dense=f16\|fp8\|int8`, `sparse=fp8\|int8`, `vae-enc=int8\|fp16`, `vae-dec=int4\|int8`, `text=int8\|int4` |
| `--lora <spec>` | preset default | Repeatable: `file[:strength[:fold\|branch\|ref]]`; pass `--lora none` first to clear preset |
| `--audio <mode\|path>` | `forced` (if guide) / `generate` | `forced`, `generate`, `none`, or path to external audio file |
| `--spark <on\|off>` | `on` (auto-dense on `--frames 1`) | Toggle Spark-H3 `2d/20%` block-sparse attention |
| `--ref-tokens <spec>` | `full` | `full`, `codec[:drop]`, or `pcrg[:drop[:sigma]]` reference-token pruning |
| `--ref-mask <path>` | off | Optional foreground keep-mask video/image for reference pruning |
| `--step-cache <mode>` | `off` | Opt-in step caching: `off`, `reuse`, `tea`, or `taylor` |
| `--vram-budget <tier>` | `auto` | Hard VRAM cap: `auto`, `6gb`, `8gb`, `12gb`, `16gb` |
| `--window-frames <N>` | `0` (off) | MultiDiffusion temporal window length (e.g. `141`) |
| `--window-overlap <N>` | `0` (off) | MultiDiffusion overlap frames (e.g. `39`) |
| `--window-rope <mode>` | `local` | Window RoPE mode (`local` or `global`) |
| `--preview <mode>` | `auto` | Live CLI HUD: `auto` (TTY only), `on`, or `off` |
| `--device <idx>` | `0` | CUDA GPU index |

### Environment Variables
- `H3_MODELS` — Model root directory (default `~/ComfyUI/models`).
- `H3_CACHE` — W4A4 quantized cache directory (default `~/.cache/h3`).
- `TELA_OUTPUT_DIR` — Auto-output directory when `-o` is omitted (default `~/tela-output`).
- `TELA_PREVIEW_PROTO` — Force inline preview protocol: `auto` (default), `kitty` (Kitty Graphics Protocol), or `ansi` (TrueColor half-blocks).
- `NO_COLOR` — Disable ANSI color & Kitty graphics (7-bit ASCII HUD fallback).

</details>

---

## Sources

Every paper, algorithm, model, and open-source reference implemented or used in `tela`:

| Paper / Project | Reference | What `tela` Implements / Uses |
|---|---|---|
| **MiniMax-H3** | [MiniMaxAI / MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 50-block 20B Ref2VA/FL2VA DiT, 2.4B ViT3D Video VAE, BigVGAN Audio VAE, `<Picture N>` / `<Video 1>` prompt spec |
| **HSVDQuant** | [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315) | Coupled Hadamard + low-rank SVD quantization (`g=256, r=32, T=3` alternating deflation) |
| **SVDQuant / Nunchaku** | [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) | Rank-32 BF16 residual branch absorbing activation outliers alongside INT4 Tensor Core GEMMs |
| **GPTQ** | [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) | Empirical Hessian `H = E[XᵀX]` Hadamard-domain block-wise error compensation with Group-ActOrder |
| **QuaRot & SpinQuant** | [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456) · [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Online Walsh-Hadamard `H_256` & ConvRot channel rotations suppressing outliers before INT4/INT8 quantization |
| **SageAttention & SageAttention2** | [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367) · [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958) | Full-rate FP8 `mma.m16n8k32.f16.e4m3` P·V on Ada (`sm_89`) and tile-median-centered INT8 P·V on Ampere (`sm_86`) |
| **FlashAttention-2** | [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691) | `<48 KB` SMEM online-softmax tiled dense attention and Spark-H3 block-sparse Stage-2 PV-Skip |
| **TileShare** | [`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233) | `k=6` spatial tile token sharing inside the resident ViT3D Video VAE Decoder (1.41× speedup, −334 MiB scratch) |
| **Decoding Without a Decoder (`pi-H3`)** | [`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287) · [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) | Native C++/CUDA 8-block `SolH3DWDHead` (51.72 dB vs PyTorch) + `piflow` schedule bypassing the 2.4B Video VAE |
| **MultiDiffusion** | [`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113) | Overlapping temporal context windows with pyramid blending for 60 s+ constant-VRAM video |
| **LCM & Rectified Flow / FlowMatch** | [`arXiv:2310.04378`](https://arxiv.org/abs/2310.04378) · [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003) | Distilled 6/8-step LCM sampler, 25-step FlowMatch Euler + CFG, dual-clock shifted sigma schedules |
| **Qwen3-VL 32B** | [Qwen / Qwen3-VL](https://huggingface.co/Qwen) | Bare-metal C++/CUDA streaming multimodal text/vision encoder with `<Picture 1..N>` KV prefix cache |
| **BigVGAN** | [`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658) | Chunked native C++/CUDA audio neural vocoder (32 kHz stereo AAC output) |
| **Kitty Graphics Protocol** | [sw.kovidgoyal.net/kitty/graphics-protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) | Zero-dependency inline RGB24 terminal rendering (`a=T,f=24`) for Ghostty, Kitty, WezTerm & Konsole |
| **Pika Flex & LightX2V Turbo LoRAs** | [Pika Flex](https://huggingface.co/pika-art) · [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 6-step Pika Ref2VA and 8-step LightX2V FL2VA distilled LoRAs evaluated in video & still benchmarks |
| **Sfumato INT4 Weights & Showcase** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) · [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) | Pre-calibrated Full-Hessian INT4 checkpoint (11.77 GB) and full-HD showcase dataset with raw JSON metrics |
| ***Lady with an Ermine* (c. 1489)** | Leonardo da Vinci (Public Domain · Wikimedia Commons) | Reference painting for zero-shot *Sfumato / Tela* multi-modality verification |

---

## License

Built by **Sfumato AI** ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)). MiniMax-H3 base weights remain subject to the MiniMax-H3 Community License Agreement.

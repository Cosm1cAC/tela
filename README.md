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
  <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><strong>Weights: MiniMax-H3-INT4</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/sfumato-ai/tela-showcase"><strong>Full-HD Showcase &amp; Metrics</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/sfumato-ai/ComfyUI-Tela"><strong>ComfyUI-Tela Node</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/calibration.md"><strong>Calibration</strong></a>
  &nbsp;·&nbsp;
  <a href="skills/tela/SKILL.md"><strong>Agent Skill</strong></a>
</p>

<p align="center">
  <code>C++20 / CUDA</code> · <code>Zero Python</code> · <code>Zero PyTorch / libtorch</code> · <code>Linux &amp; Windows (sm_86 / sm_89 / sm_120)</code> · <code>6–24 GB VRAM</code>
</p>

---

**`tela`** (*Italian for canvas*) is a bare-metal **C++20/CUDA** inference engine for **MiniMax-H3** supporting **Ref2VA character swap, Multi-Ref compositional video, Image-to-Video (I2V), Text-to-Video with synchronized BigVGAN audio (T2V), native 2–4 MP Text-to-Image & zero-shot Ref-to-Image, and Stanford `pi-H3` Decoding Without a Decoder (DWD)**. It compiles to a single self-contained native binary with **zero Python, zero PyTorch, and zero `libtorch`**, running the complete 50-block 20B DiT + Qwen3-VL 32B text/vision encoder + 2.4B ViT3D Video VAE + BigVGAN Audio VAE across **6 GB to 24 GB** consumer NVIDIA GPUs.

A single **`11.77 GB`** Full-Hessian HSVDQuant + Hadamard-GPTQ INT4 checkpoint ([`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)) loads in **`1.02 s`** (`0 s` online calibration) and drives **both** native **`W4A4`** (`--quant dit=int4`, **`1,004 TOPS`** isolated, **`1.81×`** end-to-end vs ComfyUI INT8) and **`W4A8`** (`--quant dit=w4a8`, `s8×s4→s32` Tensor Core MMA, closing **73–74%** of the Step-5/6 detail gap with **`−31.6%`** lower temporal flicker and **bit-exact `6 GB` streaming** at **`+0.0–0.75%`** DiT overhead). At native **4 MP (`1728×2368`)** still generation, **`tela`** running **25 undistilled base steps** (`--lora none`, `15.1 s` warm on RTX 4090) outperforms **ComfyUI Krea 2 Turbo (8 steps, `17.5 s`)** in both speed and fine detail (**`+43.3%`** Laplacian variance).

<p align="center">
  <img src="docs/assets/cli-hud-live.gif" alt="Live RTX 3090 PTY capture of tela monochrome Sfumato CLI banner and half-block preview HUD" width="100%">
  <br>
  <sub><em>Genuine live RTX 3090 PTY capture (<code>tela render --preview on</code>): 5-row Bayer Sfumato startup banner, streaming residency telemetry, and real-time 24-bit TrueColor half-block denoising preview.</em></sub>
</p>

---

## Visual Proof of Work — Every Modality, Precision & Memory Tier

> **Why *La Dama con l'Ermellino*?** *Sfumato* ("in the manner of smoke") is Leonardo da Vinci's signature technique. To stress-test zero-shot identity lock, costume fidelity, lip-sync, low-light relighting, and cross-domain generalization with **zero subject LoRA training**, we bring Leonardo's public-domain *Lady with an Ermine* (Cecilia Gallerani, c. 1489) out of her painting into a fully dressed studio character sheet (alongside *Giulia*, a modern Milanese editorial sheet) and run her across every modality `tela` supports.
>
> **Click any GIF or preview below** to open the full-resolution **HD `.mp4` (with synchronized audio)** or **lossless 4 MP `.png`** hosted on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase). Exact per-render wall times, DiT/decode timings, peak VRAM, and PSNR/SSIM logs are published verbatim in [`metrics_4090.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/metrics/metrics_4090.json) and [`metrics_3090.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/metrics/metrics_3090.json).

### Row 1 · `Ref2VA` Character Swap — Precision & 6 GB Streaming Matrix (`crush` · 3 s · 73 f · `736×1312` · Forced Audio · RTX 4090)

Exact same seed (`1489`), dressed 2× sheet (`dama_sheet_dressed_2x.png:0.92mp`), 3 s motion+audio guide (`guide-crush-3s.mp4`), and prompt across all five quantization & VRAM tiers. Note **`6 GB` streaming (`5.51 GiB` peak)** matches resident `W4A8` (`15.7 GB`) at **`33.56 s` DiT (`0.00%` overhead)**!

| Source Guide (`3 s`) | `INT8` Oracle (`23.4 GB`) | ★ `W4A8` (`15.7 GB`) | `W4A4` (`15.7 GB`) | `CodecOPSD` (`15.7 GB`) | `6 GB` Streaming (`5.5 GB`) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/guide-crush-3s.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_crush_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_crush_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a4.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_crush_w4a4.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_codecopsd.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_crush_codecopsd.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="145">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_crush_6gb.mp4) |
| Motion + 48 kHz audio · [Ref Sheet](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_sheet_dressed_2x.png) | DiT **`27.53 s`** · Dec `2.74 s`<br>Reference oracle | DiT **`33.56 s`** · Dec `2.73 s`<br>**`20.85 dB`** · `0.858` SSIM | DiT **`24.11 s`** · Dec **`1.40 s`**<br>`19.47 dB` · `0.837` SSIM | DiT **`18.88 s`** · Wall **`24.95 s`**<br>`18.29 dB` · `0.820` SSIM | DiT **`33.56 s`** (**`+0.0%`**)<br>**`5,513 MiB`** peak · `20.56 dB` |

### Row 2 · `Ref2VA` Low-Light Night Car Interior Swap (`drive-car-night-3s` · 3 s · 73 f · `1120×864` · Forced Audio · RTX 4090)

Extreme low-light night driving interior with wind-lit hair halo, dim ambient dashboard glow, and moving city skyline (`seed 1490`) — **`26.16–27.80 dB` PSNR** and **`0.927–0.939` SSIM** vs full `INT8`.

| Source Guide (`Night Car`) | `Dama` · `INT8` (`23.4 GB`) | ★ `Dama` · `W4A8` (`17.6 GB`) | `Dama` · `W4A4` (`16.5 GB`) | `Giulia` · `W4A8` (`17.5 GB`) |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/drive-car-night-3s.gif" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/drive-car-night-3s.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_int8.gif" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_car_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_car_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a4.gif" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_car_w4a4.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/giulia_car_w4a8.gif" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/giulia_car_w4a8.mp4) |
| Low-light motion + audio | Wall `35.33 s` · DiT `28.02 s`<br>Reference oracle | Wall `39.85 s` · DiT `34.42 s`<br>**`26.16 dB`** · **`0.927`** SSIM | Wall **`29.21 s`** · DiT **`24.72 s`**<br>**`27.80 dB`** · **`0.939`** SSIM | Wall `39.11 s` · DiT `34.47 s`<br>[Giulia 2× Sheet](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/giulia_sheet_dressed_2x.png) |

### Row 3 · Zero-Shot Ref-to-Image at Native `1.5 MP` & `4 MP` (`--lora none` · 25 Steps Euler · `--cfg 1.0` · `dit+vae=int8` · RTX 4090)

Zero character LoRA, zero upscaler (`--ref dama_sheet_dressed_2x.png:640x768`, `--frames 1`): **`10.4 s` warm at `1.5 MP` (`1088×1472`)** and **`18.5 s` warm at native `4 MP` (`1728×2368`)** — preserving exact facial structure, headband, black agate beads, gold-embroidered Renaissance sleeves, and live white ermine across three modern lighting regimes.

| Input Painting (1489) → 2× Sheet | Milan Sidewalk Café (`4 MP` · `19.1 s`) | Tokyo Shinjuku Neon (`4 MP` · `18.5 s`) | Milan Art Gallery Flash (`4 MP` · `18.6 s`) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_con_ermellino.jpg" width="175">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_con_ermellino.jpg) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_4mp_milan_cafe.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_4mp_tokyo_neon.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_4mp_gallery_flash.png) |
| Leonardo da Vinci (public domain) · [2× Sheet PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_sheet_dressed_2x.png) | **`4 MP` PNG** (`14.1 s` DiT) · [`1.5 MP` (`10.5 s`)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_15mp_milan_cafe.png) | **`4 MP` PNG** (`13.6 s` DiT) · [`1.5 MP` (`10.5 s`)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_15mp_tokyo_neon.png) | **`4 MP` PNG** (`13.6 s` DiT) · [`1.5 MP` (`10.4 s`)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_15mp_gallery_flash.png) |

### Row 4 · Image-to-Video (`I2V`) — Animating the `4 MP` Milan Café Frame (`736×1024` · 73 f · `--audio generate` · RTX 4090)

| Input `4 MP` Still | `I2V` · `INT8` (`22.3 GB`) | ★ `I2V` · `W4A8` (`17.2 GB`) | `I2V` · `W4A4` (`16.5 GB`) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_4mp_milan_cafe.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_i2v_milan_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_i2v_milan_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a4.gif" width="195">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/dama_i2v_milan_w4a4.mp4) |
| Zero-shot `4 MP` render from Row 3 | Wall `19.58 s` · DiT `13.44 s`<br>32 kHz BigVGAN café audio | Wall `22.00 s` · DiT `17.23 s`<br>**`21.64 dB`** · `0.743` SSIM | Wall **`15.11 s`** · DiT **`11.49 s`**<br>`21.40 dB` · Dec **`1.12 s`** |

### Row 5 · `Multi-Ref` Compositional Video (`<Picture 1>` Character + `<Picture 2>` Props · `736×1024` · 73 f · `W4A8` · BigVGAN Audio · RTX 4090)

| `<Picture 1>` · Giulia 2× Dressed Sheet | `<Picture 2>` · Studio Prop Ref (`5.7 s`) | `Multi-Ref` Output · `W4A8` (`23.3 s` Wall) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/giulia_sheet_dressed_2x.jpg" width="275">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/giulia_sheet_dressed_2x.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/prop_sunglasses_espresso.jpg" width="215">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/prop_sunglasses_espresso.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/giulia_multiref_milan.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/giulia_multiref_milan.mp4) |
| Full-body dressed sheet (`3328×2496`) | Tortoiseshell sunglasses + espresso cup (`1024×1024`) | DiT **`18.94 s`** · Dec `2.21 s` · `17.4 GB`<br>Preserves glasses rivets, cup, outfit & 32 kHz audio |

### Row 6 · Text-to-Video + Synchronized BigVGAN Audio (`T2V` · `1280×704` · 73 f · Pika 6-Step · RTX 3090 `sm_86`)

| Tokyo Lantern Alley (`INT8`) | Macro Espresso Extraction (`W4A8`) | Amalfi Coastal Cliffs (`W4A4`) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_int8.gif" width="285">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/t2v_tokyo_neon_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_w4a8.gif" width="285">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/t2v_espresso_macro_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_w4a4.gif" width="285">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/t2v_amalfi_cliffs_w4a4.mp4) |
| RTX 3090 · DiT `37.2 s` · `19.9 GB`<br>Stereo 32 kHz rain & city hum | RTX 3090 · DiT `46.2 s` · **`15.1 GB`** (`50/50` res)<br>Stereo 32 kHz espresso hiss & pour | RTX 3090 · DiT **`29.9 s`** · **`13.8 GB`** (`50/50` res)<br>Stereo 32 kHz ocean surf & coastal wind |

### Row 7 · Stanford `pi-H3` Decoding Without a Decoder (`1280×736` · 73 f · `SolH3DWDHead` · **0 Video VAE Decoder**)

Native C++/CUDA `SolH3DWDHead` (`612.9 MiB` INT8 ConvRot, **`51.72 dB` PSNR** vs PyTorch oracle) bypasses the 2.4B 36-block ViT3D Video VAE Decoder completely.

| `pi-H3` **2-Step DWD** (`6.87 s` on 4090 · `16.8 s` on 3090) | `pi-H3` **4-Step DWD** (`10.18 s` on 4090 · `25.5 s` on 3090) |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/pih3_2step_dwd.gif" width="380">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/pih3_2step_dwd.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/pih3_4step_dwd.gif" width="380">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/pih3_4step_dwd.mp4) |
| RTX 3090 render: DiT **`11.8 s`** + DWD `4.96 s` (`14.6 GB`, `7.0×` vs ComfyUI) | RTX 3090 render: DiT **`20.4 s`** + DWD `4.98 s` (`14.6 GB`, sharper water & stone) |

### Row 8 · Native `4 MP` Still-Image Showdown: `tela` Base H3 (25 Steps) vs ComfyUI Krea 2 Turbo (8 Steps) (`1728×2368` · RTX 4090)

Exact same detailed photography prompts & seeds (`101`, `202`), CFG 1, zero upscaler. Running **25 full undistilled steps** of 20B MiniMax-H3 in `tela` (`15.1 s` warm) is **faster than ComfyUI running 8-step Krea 2 Turbo (`17.5 s`)** with **`+43.3%`** sharper micro-detail (`Lap var 433.1` vs `302.3`).

| `tela` H3 Base 25-Step · `4 MP` (`15.1 s`) | ComfyUI Krea 2 Turbo 8-Step · `4 MP` (`18.3 s`) | `tela` H3 Base 25-Step · `4 MP` (`15.0 s`) | ComfyUI Krea 2 Turbo 8-Step · `4 MP` (`18.3 s`) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_noturbo_25step_cfg1_sparkoff_4mp.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/ig_01_diner_noturbo_25step_cfg1_sparkoff_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_krea2_4mp.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/ig_01_diner_krea2_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_noturbo_25step_cfg1_sparkoff_4mp.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/ig_02_matcha_cafe_noturbo_25step_cfg1_sparkoff_4mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_krea2_4mp.jpg" width="205">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/ig_02_matcha_cafe_krea2_4mp.png) |
| **`15.1 s`** warm · DiT `10.6 s` · Dec `1.7 s` | `18.3 s` warm (ComfyUI INT8) | **`15.0 s`** warm · DiT `10.6 s` · Dec `1.6 s` | `18.3 s` warm (ComfyUI INT8) |

---

## Quantitative Evaluation & Systems Analysis

All measurements are collected end-to-end on real hardware (**RTX 4090 `sm_89` 400 W** and **RTX 3090 `sm_86` 300 W**, CUDA 12.x/13.4, zero step-cache cheat).

### 1. Speed–VRAM Pareto Frontier & Single-File Precision Retention

<p align="center">
  <img src="docs/assets/fig1_pareto_ref2va.png" alt="Figure 1: Ref2VA Speed-VRAM Pareto Frontier and Single-File W4A4 vs W4A8 vs INT8 Precision Retention" width="100%">
</p>

| Mode (`--quant`) | DiT VRAM | `crush-092mp` DiT (`3 s · 0.92 MP`) | `crush-092mp` Free-Run `rel_l2` ↓ | `swap_00270` DiT (`8.71 s · 209 f`) | Static Wall Flicker ↓ | Cold Load (4090 / 3090) |
|---|---:|---:|---:|---:|---:|---:|
| **ComfyUI Baseline (`INT8`)** | `21.0 GB` (`23.3 GB` peak) | `34.6 s` (`48.3 s` E2E) | — | — | — | `~18 s` |
| **`tela` `dit=int4` (`W4A4` Fast)** | **`11.9 GB`** (`−43.9%`) | **`23.92 s`** (`26.67 s` E2E, **`1.81×`**) | `0.2855` *(folded)* / `0.2935` *(`:branch`)* | **`107.0 s`** | `0.687` | **`1.02 s`** / **`1.24 s`** |
| **★ `tela` `dit=w4a8` (`W4A8` HQ)** | **`11.9 GB`** (`−43.9%`) | `33.43 s` *(folded)* / `39.97 s` *(`:branch`)* | **`0.2772`** *(folded)* / **`0.2819`** *(`:branch`)* | `132.5 s` | **`0.470`** (**`−31.6%`**) | **`1.13 s`** / **`1.24 s`** |
| **`tela` `dit=int8` (`INT8` Oracle)** | `21.0 GB` | `27.89 s` (`34.60 s` E2E, `1.40×`) | `0.1795` | `116.6 s` | `0.599` | `~4 s` |

> **Single-file dual precision:** `--quant dit=w4a8` reads the exact same `g=256, r=32` `11.77 GB` INT4 checkpoint as `W4A4`, unpacking signed 4-bit weights into `s8×s4→s32` Tensor Core MMAs (`408–424 TOPS` on 4090, `146–158 TOPS` on 3090, `0` register spills). It closes **73–74%** of the Step 5–6 fine-detail gap vs `INT8`, reduces background temporal flicker by **`−31.6%`**, and executes bit-exact in `6 GB` streaming mode.

### 2. Zero-OOM VRAM Budget Streaming (`6–24 GB`), 10-Render Soak & Instant Loading

<p align="center">
  <img src="docs/assets/fig2_memory_streaming.png" alt="Figure 2: Zero-OOM VRAM Budget Scaling (6-24 GB), 10-Render 0 MiB Server Soak, and Cold-Load Breakdown" width="100%">
</p>

| VRAM Ceiling (`vram_balloon` Hardware Cap) | Resident Blocks | Peak VRAM (4090 / 3090) | `0.92 MP 3 s` DiT (4090 / 3090) | Overhead vs 24 GB | OOMs |
|---|---:|---:|---:|---:|---:|
| **`24 GB` (Resident)** | `50 / 50` | `14.61 GiB` / `14.48 GiB` | `23.92 s` / `61.47 s` | `0.0%` | `0` |
| **`12 GB` Cap** | `39–40 / 50` | `11.38 GiB` / `11.45 GiB` | `24.02 s` / `61.56 s` | `+0.4%` / `+0.15%` | `0` |
| **`8 GB` Cap** | `19–20 / 50` | `7.39 GiB` / `7.46 GiB` | `24.05 s` / `61.58 s` | `+0.5%` / `+0.2%` | `0` |
| **`6 GB` Cap** | `9 / 50` | **`5.44 GiB`** / **`5.44 GiB`** | **`24.07 s`** / **`61.38 s`** | **`+0.6%`** / **`~0.0%`** | **`0`** |
| **Long Video (`60 s` MultiDiffusion)** | `50 / 50` | `17.4 GiB` flat (`−0.01%` vs `6 s`) | `1.001×` linear time | `ΔY_seam / ΔY_intra = 0.959×` | `0` |

### 3. Custom Zero-Spill CUDA Tensor Core Kernels & Pipeline Stage Breakdown

<p align="center">
  <img src="docs/assets/fig3_kernels_architecture.png" alt="Figure 3: Custom W4A4/W4A8 CUDA Tensor Core GEMM Throughput and End-to-End Pipeline Stage Breakdown" width="100%">
</p>

### 4. Native `2 MP` & `4 MP` Still-Image Latency, Detail Sharpness & `2D FFT` Analysis

<p align="center">
  <img src="docs/assets/fig4_still_4mp_benchmark.png" alt="Figure 4: Native 2 MP and 4 MP Still-Image Latency, Detail Sharpness, and 8px ViT3D VAE Grid 2D FFT Analysis vs ComfyUI Krea 2 Turbo" width="100%">
</p>

| Still Setup (RTX 4090, warm, `CFG 1`, `dit+vae=int8`) | Resolution | Steps | DiT VRAM | Warm Wall | DiT / Decode | `8 px` FFT Grid (H / V) ↓ | Detail (`Lap var`) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`tela` Pika 6-Step** | `2 MP` (`1216×1664`) | 6 | `21.0 GB` | **`4.65 s`** (**`1.78×`**) | `1.21 s` / `0.95 s` | `7.0×` / `4.4×` | `376.0` |
| **`tela` Pika 6+2 Fine** (`0.33→0.22→0.11→0`) | `2 MP` (`1216×1664`) | 8 | `21.0 GB` | **`5.10 s`** | `1.62 s` / `0.95 s` | `6.9×` / **`3.6×`** | `441.2` |
| **ComfyUI Krea 2 Turbo** (`lustify-v10-int8`) | `2 MP` (`1216×1664`) | 8 | `~17 GB` | `8.28 s` | — | `5.3×` / `3.5×` | `286.3` |
| **★ `tela` Base H3 (`--lora none`, Euler)** | `2 MP` (`1216×1664`) | 25 | `21.0 GB` | `8.55 s` | `5.12 s` / `0.95 s` | **`4.8×`** / `3.8×` | **`771.7`** (`2.70×`) |
| **`tela` Pika 6-Step** | **`4 MP`** (`1728×2368`) | 6 | `21.0 GB` | **`7.06 s`** (**`2.47×`**) | `2.51 s` / `1.65 s` | **`4.8×`** / `5.3×` | `175.6` |
| **★ `tela` Base H3 (`--lora none`, Euler)** | **`4 MP`** (`1728×2368`) | **25** | `21.0 GB` | **`15.10 s`** (**`−13.5%`**) | `10.58 s` / `1.70 s` | `5.3×` / `4.8×` | **`433.1`** (**`+43.3%`**) |
| **ComfyUI Krea 2 Turbo** (`lustify-v10-int8`) | **`4 MP`** (`1728×2368`) | 8 | `~17 GB` | `17.45 s` `[16.6–18.3]` | — | `5.5×` / `3.5×` | `302.3` |
| **★ `tela` Zero-Shot Face Ref (`:640x768`)** | **`4 MP`** (`1728×2368`) | 25 | `21.0 GB` | **`18.28 s`** | `13.52 s` / `1.66 s` | — | Zero LoRA identity lock |
| **`tela` Zero-Shot Face Ref (`W4A8`)** | **`4 MP`** (`1728×2368`) | 25 | **`11.9 GB`** | `30.64 s` | `27.09 s` / `1.65 s` | — | **`−9.1 GB`** (fits 16 GB GPU) |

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

### 4. Reproducible CLI Commands (One per Modality)

```bash
# Row 1 · Ref2VA Character Swap — High-Quality W4A8 (11.9 GB VRAM, exact same INT4 file)
tela render \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref dama_sheet_dressed_2x.png:0.92mp --ref guide-crush-3s.mp4 \
  --prompt @prompt.txt --quant dit=w4a8 --quant vae-dec=int8 --seed 1489 -o dama_crush_w4a8.mp4

# Row 1 · Ref2VA on a 6 GB GPU (5.5 GiB peak VRAM, +0.0% DiT overhead vs resident W4A8)
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref dama_sheet_dressed_2x.png:0.92mp --ref guide-crush-3s.mp4 \
  --prompt @prompt.txt --quant dit=w4a8 --quant vae-dec=int8 --seed 1489 -o dama_crush_6gb.mp4

# Row 1 · Ref2VA Ultra-Fast W4A4 + CodecOPSD ref-token pruning (18.9 s DiT on 4090)
tela render \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec \
  --ref dama_sheet_dressed_2x.png:0.92mp --ref guide-crush-3s.mp4 \
  --prompt @prompt.txt --quant dit=int4 --quant vae-dec=int4 --seed 1489 -o dama_crush_codecopsd.mp4

# Row 3 · Zero-Shot Ref-to-Image at Native 4 MP (1728x2368, zero LoRA, 18.5 s warm on 4090)
tela render \
  --ref dama_sheet_dressed_2x.png:640x768 \
  --lora none --sampler euler --cfg 1.0 --spark off \
  --quant dit=int8 --quant vae-dec=int8 --size 1728x2368 --frames 1 --seed -1 \
  --prompt @milan_cafe.txt -o dama_4mp_milan_cafe.png

# Row 4 · Image-to-Video + Synchronized BigVGAN Audio (15.1 s wall in W4A4 on 4090)
tela render \
  --ref dama_4mp_milan_cafe.png:736x1024 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 736x1024 --frames 73 --audio generate --quant dit=int4 --seed 1494 \
  --prompt @i2v_milan.txt -o dama_i2v_milan_w4a4.mp4

# Row 5 · Multi-Ref Compositional Video (<Picture 1> Character + <Picture 2> Props)
tela render \
  --ref giulia_sheet_dressed_2x.png:0.92mp --ref prop_sunglasses_espresso.png:512x512 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 736x1024 --frames 73 --audio generate --quant dit=w4a8 --quant vae-dec=int8 \
  --prompt @multiref.txt -o giulia_multiref_milan.mp4

# Row 6 · Text-to-Video + BigVGAN Audio (1280x704, 73 f)
tela render \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1280x704 --frames 73 --audio generate --quant dit=w4a8 --quant vae-dec=int8 \
  --prompt "85mm macro cinema close-up of espresso extracting into a ceramic cup, steam, hiss & pour audio" \
  -o espresso_macro.mp4

# Row 7 · Stanford pi-H3 Decoding Without a Decoder (2-step, 6.87 s on 4090, 0 Video VAE Decoder!)
tela render --sampler piflow \
  --dwd-adapter pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --knots 0.993767,0.865340,0.0 --size 1280x736 --frames 73 --audio none \
  --prompt "Golden-hour Venice Grand Canal gondolas gliding beneath a stone bridge" \
  -o venice_pih3_2step.mp4

# Bake Your Own Self-Contained INT4 Checkpoint (~22 s on 4090, 0 s load-time calibration)
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  -o my-custom-h3-int4.safetensors
```

> **Tip:** Omit `-o` (or pass a directory) to auto-save timestamped files inside `$TELA_OUTPUT_DIR` (default `~/tela-output/`). Pass `--seed -1` (or `random`) for a cryptographic random seed.

### 5. Persistent HTTP Daemon (`tela serve`)

Keep DiT weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm in memory (**`0 MiB`** VRAM drift across 10 consecutive renders; `POST /free` reclaims **`12.69 GiB`** on demand and restores in `473 ms`):

```bash
tela serve --checkpoint minimax-h3-ref2va-v1.3-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -s http://127.0.0.1:8765/health
curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" \
  -d '{"refs":["/abs/dama_sheet.png:640x768"],"prompt":"@/abs/prompt.txt","width":1728,"height":2368,"frames":1,"seed":-1,"cfg":1.0,"out":"/abs/out.png"}'
curl -s -X POST http://127.0.0.1:8765/free
```

---

## ComfyUI Drop-In Node (`sfumato-ai/ComfyUI-Tela`)

Want **`11.77 GB`** MiniMax-H3 `W4A4` / `W4A8` directly inside ComfyUI with **zero `nvcc` and zero `libtorch`**? Install [**`sfumato-ai/ComfyUI-Tela`**](https://github.com/sfumato-ai/ComfyUI-Tela):

- Drop-in **`Load MiniMax-H3 INT4 (Tela)`** node with a **`W4A4 (Fast)` / `W4A8 (High Quality)`** selector loading the exact same [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) checkpoint.
- Ships prebuilt pure-CUDA **`libtela_w4a4.so`** / **`tela_w4a4.dll`** (8 C ABI symbols, `0` register spills across 161 kernels).
- Native `LoraLoader` / `rgthree` compatibility (`208/208` keys bit-exact on Pika + RealismSlider, `0 B` unload leak).

| ComfyUI Loader (`RTX 4090` · `3 s 73 f 0.50 MP` + Pika LoRA) | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 (`Singularity v1.3`) | `20.97 GB` | `23.76 GB` | baseline | — |
| **`ComfyUI-Tela` `W4A4 (Fast)`** | **`11.77 GB` (`−43.9%`)** | **`17.49 GB` (`−6.27 GB`)** | **`26.80 dB`** | **`0 B`** |
| **★ `ComfyUI-Tela` `W4A8 (High Quality)`** | **`11.77 GB` (`−43.9%`)** | **`17.48 GB` (`−6.29 GB`)** | **`28.55 dB`** | **`0 B`** |

---

## Engineering Foundations & Verification Appendix

### Core Techniques
- **Full-Hessian HSVDQuant + Hadamard-Domain GPTQ (`--quant dit=int4`):** Combines **HSVDQuant** ([`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315)), **SVDQuant** ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007)), **GPTQ** ([`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323)), and Walsh-Hadamard `H_256` / ConvRot rotations (`g=256, r=32, T=3` coupled alternating deflation with Group-ActOrder). Cuts 200-layer Hessian error by **`−56.69%`**, `crush-092mp` free-run `rel_l2` by **`−29.6%`** (`0.4055 → 0.2855`), and lifts held-out OOD PSNR by **`+3.13 dB`** (`+0.096` SSIM). Hand-tuned PTX `mma.m16n8k64.s32.s4.s4` achieves **`1,003.8 TOPS`** isolated on RTX 4090. See [`docs/calibration.md`](docs/calibration.md).
- **Drop-In `W4A8` Kernel (`--quant dit=w4a8`):** Native `mma.m16n8k32.s32.s8.s8` (`s8×s4→s32`) with 9-instruction SWAR signed `s4→s8` unpack + fused BF16 rank-32 SVD residual (`408–424 TOPS` on 4090, `146–158 TOPS` on 3090).
- **Spark-H3 Sparse Attention + SageAttention FP8/INT8:** `2d/20%` block-sparse attention with `<48 KB` SMEM `reblock`, fused QKV→Attn HBM elision, Stage-2 Online Softmax PV-Skip, full-rate FP8 **SageAttention** ([`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)) on Ada (`sm_89`), and tile-median-centered INT8 P·V on Ampere (`sm_86`). On `--frames 1` stills, the planner automatically routes to full dense FlashAttention (`MSE = 0.0`, `168 dB` parity).
- **TileShare ViT3D Video VAE Decode:** Implements **TileShare** ([`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233), `k=6`) inside the resident `1.22 GB` W4A4/INT8 ViT3D decoder — **`1.41×` faster** (`1.29 s` 4090 / `3.27 s` 3090 for 73 f `0.92 MP`), `−334 MiB` scratch, `41.7–42.5 dB` PSNR.
- **Decoding Without a Decoder (`pi-H3` DWD):** Native `SolH3DWDHead` ([`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287), [`Lakonik/pi-H3`](https://github.com/Lakonik/ComfyUI-piFlow)) — 8-block `NonCausalViT3DDecoder` (`612.9 MiB`, **`51.72 dB` PSNR** vs PyTorch) bypassing the 2.4B Video VAE Decoder.
- **MultiDiffusion Flat-VRAM Long Video:** Overlapping temporal context windows ([`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113)) with pyramid blending on H3's `5k+2` latent grid for `60 s+` generation at flat `O(1)` VRAM (`1.001×` linear time).
- **2 MiB Hugepage Async `Ring` Streaming & Qwen3-VL Prefix Cache:** Double-buffered pinned hugepage streaming (`26.9 GB/s` 4090 / `24.0 GB/s` 3090) for both DiT blocks (`0/50–50/50`) and 32B Qwen3-VL weights, caching `<Picture 1..N>` KV prefixes automatically across renders.

### Reproducibility & Hardening Checklist

| Verification Gate | Tool / Environment | Result |
|---|---|---|
| **CPU Unit & ABI Suite** | CTest + **ASan + UBSan + LSan** (`g++-13` & `g++-15`) | **27 / 27 PASS** · `0` leaks · `0` UB |
| **CUDA Memory & Race Audit** | **`compute-sanitizer`** (`memcheck` + `racecheck`) | **`0` errors · `0` leaks · `0` hazards** |
| **Register Spill Audit** | `nvcc --ptxas-options=-v` (`sm_86` & `sm_89`) | **`0` spills (`LOCAL:0 STACK:0`) across all 161 kernels** |
| **Compiler Hygiene** | `g++-13`, `g++-15`, MSVC 2022 (`-Wall -Wextra`) | **`0` warnings** |
| **Dual-GPU Numerical Oracle** | `h3-validate` (`W4A4` & `W4A8`, RTX 4090 + RTX 3090) | **7 / 7 PASS** on both GPUs |
| **Hardware VRAM Pressure** | Real `vram_balloon` (`6 GB` & `8 GB`, 4090 + 3090) | **PASS · `0` OOM · `+0.0–0.6%` DiT overhead** |
| **Daemon Long-Run Stability** | `tela serve` 10-render soak + `/free` + `SIGINT` | **`0 MiB` drift · `12.69 GiB` freed · `77 ms` clean exit** |

---

## CLI & HTTP Reference

### `tela render` Flags

| Flag | Default / Values | Description |
|---|---|---|
| `--models <dir>` | `$H3_MODELS` or `~/ComfyUI/models` | Root directory containing `diffusion_models/`, `text_encoders/`, `vae/`, `loras/` |
| `--checkpoint <file>` | preset default | DiT `.safetensors` (INT8 or self-contained INT4) |
| `--preset <file>` | `native/presets/default.txt` | Optional `key=value` defaults file (CLI flags override) |
| `--ref <path[:size]>` | repeatable (0+) | Image sheet(s) `<Picture 1..N>` (`:WxH` or `:Xmp`), guide video `<Video 1>`, or audio |
| `--prompt <text\|@file>` | required | Positive scene/swap prompt (literal text or `@path.txt`) |
| `--prompt-neg <text\|@file>` | optional | Negative prompt for CFG (`--cfg > 1.0`) |
| `--cfg <float>` | `0` (`<= 1.0` disables CFG) | Classifier-Free Guidance scale |
| `--sampler <name>` | `lcm` \| `euler` \| `piflow` | Denoising step rule |
| `--knots <csv>` | auto (6-step LCM / 4-step `piflow`) | Strictly decreasing sigma schedule in `[0, 1]` |
| `--dwd-adapter <path>` | optional (`off` / `none`) | `pi-H3` `SolH3DWDHead` `.safetensors` (bypasses Video VAE Decoder) |
| `-o` / `--output <path>` | optional (`$TELA_OUTPUT_DIR` / `~/tela-output/`) | Output `.mp4`, `.png`/`.jpg`/`.webp` (auto `--frames 1`), or directory |
| `--size <spec>` | `0.92mp`, `0.5mp`, or `WxH` | Target resolution (`--width` / `--height` also supported) |
| `--frames <n>` / `--seed <n>` | auto / `0` (`-1` or `random` for RNG) | Output frames (`1` or `17k+5`) and seed |
| `--quant <part>=<type>` | repeatable | `dit=bf16\|int8\|int4\|w4a8`, `dense=f16\|fp8\|int8`, `sparse=fp8\|int8`, `vae-enc=int8\|fp16`, `vae-dec=int4\|int8`, `text=int8\|int4`, `audio=fp32` |
| `--lora <spec>` | repeatable (`file[:s[:fold\|branch\|ref]]` or `none`) | LoRA stack (`:branch` on INT4 checkpoints, `:ref` for CodecOPSD) |
| `--audio <mode\|path>` | `forced` \| `generate` \| `none` | Pin ref audio, synthesize via BigVGAN, omit audio, or pass audio file |
| `--spark <on\|off>` | `on` (`--spark-warmup`, `--spark-topk`) | Toggle or tune Spark-H3 sparse attention (stills stay dense automatically) |
| `--ref-tokens <spec>` | `full` \| `codec[:drop]` \| `pcrg[:drop[:sigma]]` | Opt-in reference-token pruning (`CodecOPSD` or training-free `PCRG`) |
| `--vram-budget <spec>` | `auto` \| `6gb` \| `8gb` \| `12gb` \| `16gb` \| `<MiB>mb` | Explicit VRAM ceiling for block residency, VAE batch & Qwen ring |
| `--window-frames` / `--window-overlap` / `--window-rope` | `0` / `0` / `local` \| `global` | MultiDiffusion temporal windows for `60 s+` flat-VRAM video |
| `--preview <auto\|on\|off>` | `auto` (TTY stderr) | Live monochrome Sfumato half-block preview HUD |
| `--device <n>` | `0` | CUDA device index |

**Environment variables:** `H3_MODELS` (model root), `H3_CACHE` (W4A4 cache; default `~/.cache/h3`), `TELA_OUTPUT_DIR` (default output directory when `-o` is omitted), `NO_COLOR` (7-bit ASCII HUD).

### `tela serve` HTTP/JSON API

| Endpoint | Request | Response (`200 OK`, JSON) |
|---|---|---|
| `GET /health` | — | `{"ok":true,"ready":true,"abi_version":2,"gpu":"RTX 4090","vram_free_mb":...,"vram_total_mb":...,"renders":...}` |
| `POST /free` | empty body | Parks DiT & releases codecs/arena → `{"ok":true,"vram_free_mb":...,"vram_total_mb":...}` |
| `POST /render` | JSON: `prompt`, `out`, `refs[]`, `prompt_neg`, `cfg`, `sampler`, `dwd_adapter`, `size`, `width`, `height`, `frames`, `seed`, `audio`, `vram_budget`, `window_frames`, `window_overlap`, `window_rope`, `options[]` | `{"ok":true,"out":"...","wall_ms":...,"dit_ms":...,"encode_ms":...,"decode_ms":...,"frames":...,"width":...,"height":...,"audio_samples":...,"audio_rate":...}` |

---

## License & Acknowledgments

Built by **Sfumato AI** ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)). MiniMax-H3 base model weights are subject to MiniMax's model license; pre-quantized INT4 weights are published at [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) and full showcase assets/metrics at [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase). *Lady with an Ermine* (Leonardo da Vinci, c. 1489) is in the public domain.

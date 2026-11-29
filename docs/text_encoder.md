# The text encoder in the engine (R3-TE)

`engine::Prompt` for the prompt and the pictures it reads: Qwen3-VL-32B truncated to 50 layers, as the reference renders it
(`comfy/text_encoders/minimax.py`, `qwen3vl.py`, `llama.py`, `qwen35.py`, `qwen_vl.py`; ComfyUI v0.45.0 989d93d0d).

## 1. What the reference computes

| piece | reference | sizes at crush 0.92 MP |
|---|---|---|
| tokens | raw text, no chat template: `<Picture 1>: ` ⟨vision⟩ `<Audio 1>: ` `<Video 1>: ` then per 2-frame block `<T.T seconds>` ⟨vision⟩, then the prompt; each text segment tokenized alone (Qwen2 byte-level BPE, NFC, `\(` → `(`); ⟨vision⟩ = 151652, the merged vision rows, 151653 | 2,880 rows = 1,878 vision + 1,002 text |
| pictures | the sheet at the generation's area and the guide at 2 fps (every 12th frame, odd count padded with the last), both already resized to multiples of 32 by the node (Lanczos, 8-bit); the vision processor's own resize is then the identity; pixels `(x − 0.5) / 0.5` | sheet 1 × 68 × 54 merged, guide 4 blocks × 240 |
| vision tower | FP32 activations (input FP32, BF16 weights cast up): patch embed (Conv3d 2×16×16 = a GEMM on 1,536-wide patches), bilinear pos-embed from a 48×48 table, 27 blocks (LayerNorm, qkv + 2D RoPE + full attention per picture, GELU-tanh MLP 1152 → 4304), merger + 3 DeepStack mergers after blocks 8, 16, 24 | 7,512 patches, 27 × 15.2 M params, ~9 TFLOP |
| LM | embed rows (BF16) with vision rows replaced; 50 layers: RMSNorm → qkv (INT8 W8A8 convrot, per-row activation scale) → q/k RMSNorm per head → interleaved MRoPE (T/H/W 24/20/20, θ 5e6) → causal GQA SDPA (64 q / 8 kv heads × 128, BF16) → o → residual → RMSNorm → gate_up → SwiGLU → down → residual; DeepStack adds its 3 features to the vision rows after layers 0, 1, 2; output = the hidden state after layer 50, no final norm | 24.38 GB INT8, 140 TOP |
| tags | 0 on every vision row and its start/end tokens, 1 elsewhere | |

MRoPE positions follow `qwen2vl_mrope_position_ids` exactly (text sequential; a picture span gets t = its start, h/w = its merged grid; text after it resumes at start + max(h, w)/2).

## 2. Price (first principles, per encode of crush 0.92 MP)

| resource | work | 3090 (300 W) | 4090 (400 W) |
|---|---|---:|---:|
| PCIe 4.0 ×16 | 24.38 GB LM + 1.19 GB vision = 25.6 GB (the embed table is gathered on the host: 1,002 rows of 10 KB) | ~1.0 s at 25 GB/s | ~1.0 s |
| INT8 GEMMs | 140 TOP | 0.70 s at 200 TOPS | 0.24 s at 590 |
| causal attention | 6.8 TFLOP BF16 | ~0.08 s | ~0.03 s |
| vision tower | ~9 TFLOP BF16 (FP32 residual) | ~0.10 s | ~0.04 s |
| small ops | ~1 GB of traffic per layer | ~0.05 s | ~0.03 s |

Both cards are bound by the copy, not the math, once copy and compute overlap: **~1.0–1.2 s per encode on both GPUs** against 6.5 s (3090) and 4.2 s (4090).

## 3. Design

```
src/text_encoder/                 one model at the model/ level, called only by engine/stages.cpp (encode_prompt)
  config.h                        the sizes above, one place
  encoder.h, encoder.cpp          open (tokenizer, pinned weights) · encode (Input → Prompt): the one entry point
  tokens.cpp                      the H3 presentation: segments → token ids, vision spans, tags, MRoPE positions
  tokenizer.h, tokenizer.cpp      Qwen2 byte-level BPE (+ unicode.inc, generated from Python's unicodedata)
  weights.h, weights.cpp          pinned host arena + device ring of equal slots + copy stream (pieces in order)
  vision.cpp, vision.cu           the vision tower; its small kernels (LayerNorm, GELU-tanh, pixels → patches)
  layer.cpp, layer.cu             the LM layer and the prefill loop; its small kernels (DeepStack add)
src/kernels/flash/                BF16 flash attention, strided q/k/v read in place: causal GQA + K/V prefix (LM), per-segment
                                  full (vision, video decoder); q/k RMSNorm + split-half RoPE in place in its prepare phase
src/core/ring.h, ring.cpp         pinned host region + ring of equal device slots + copy stream (shared with the video decoder)
```

- **One function** (owner's side note, SQ-1): `text_encoder::encode(Encoder&, sheet, clips, cached prefix, stream) → Batch` (§4). A smaller encoder later is a second file set behind the same two functions; that seam is the professor's to write into `PLAN.md` when the owner asks for it, not before.
- **Input:** the sheet, and per clip the prompt, the guide's 2 fps frames (8-bit RGB at the node's canvas size: the front end's Lanczos resize, shared with the VAE) and whether the guide carries its soundtrack (the `<Audio 1>: ` label).
- **Weights:** at `open`, the 50 layers and the vision tower (25.6 GB) are copied once into one 2 MiB-aligned pinned host region (h1 on the 3090: 26.2 GB/s from it, 11.9 from pageable memory; registering the checkpoint's own mapping in place is not supported here). The pinned region and the ring are `core/ring.{h,cpp}`, shared with the video decoder (R3-VAE): each model builds its own pieces and typed views, the ring only moves bytes. Per layer, `q|k|v` and `gate|up` are copied next to each other in the device slot, so each is one GEMM (N = 10,240 and 51,200) with the scales concatenated likewise: same math as the reference's combined linears.
- **Ring:** 3 equal slots of one LM layer (487.6 MB). Pieces in order: vision V0 (patch + pos + blocks 0–8 + DeepStack merger 0), V1 (blocks 9–16 + merger 1), V2 (blocks 17–26 + merger 2 + main merger), then layers 0–49. The copy of piece p + 3 waits for the compute stream's release of piece p; compute waits for the copy of p. LM layers 0–1 arrive while the vision tower runs.
- **Precision:** W8A8 exactly as the DiT (package 04's quantizer + GEMM; the quantizer's row limit grows from 14,336 to 25,600 columns for down_proj); attention BF16 operands with FP32 softmax and accumulate; vision GEMMs BF16 operands, FP32 accumulate, the vision residual stream kept in FP32 like the reference's activations.
- **VRAM:** ring 1.46 GB + the prefix K/V 0.19 GB + activations ~0.5 GB at 2,880 rows (the MLP in 4,096-row chunks, as the DiT) ≈ 2.2 GB, beside the resident DiT (20.97 GB) and the context: ≈ 23.5 of 25.8 GB. The encoder's device memory lives only inside `encode` (its own `Arena`), so the DiT's render arena must not be allocated during it (engine sequencing, S2-01).
- **Host work per encode:** tokenize (~1 ms), positions, gather 1,002 embed rows from the mapped table, upload ~15 MB.

## 4. A batch of clips for one character (owner, 2026-11-27)

- **What is shared:** the reference's order is `<Picture 1>: ` ⟨sheet⟩ `<Audio 1>: ` `<Video 1>: ` ⟨guide blocks⟩ ⟨prompt⟩: **the prompt comes after the guide**. So the causal prefix that is the same for every clip is `<Picture 1>: ` + the sheet's span: **926 of 2,880 rows (32 %)** at crush 0.92 MP. The prompt's rows attend to the guide and are recomputed per clip. A prompt change alone still reuses the prefix.
- **Same math, same bits:** causal attention makes the prefix's states and K/V independent of what follows; every other op is per row (RMSNorm, per-row INT8 quantization, the GEMM's exact INT32 sums and per-element epilogue, SwiGLU, residual, DeepStack), so a row's result does not depend on which rows share its GEMM; attention tiles each clip from its own first row and reads the prefix K/V the same way whether it was computed in this pass or cached. A single render is a batch of one, so the cache and the batch are bit-identical to rendering alone.
- **The prefix cache alone saves no wall time:** the encode is bound by the 25.6 GB copy (~1.0 s), and a clip still needs every layer's weights. What saves time is **one streamed pass for the whole batch**: each layer is copied once, then runs on the prefix rows (once per sheet; skipped when cached) and on every clip's rows in one set of GEMMs (rows stacked; attention per clip, reading the prefix K/V). The prefix K/V (189.6 MB for 50 layers) stays on the device during the pass and goes to the host cache with the prefix states.
- **Price per clip after the first** (1,954 rows: GEMMs 95 TOP, attention 6.0 TFLOP, the guide's 3,840 vision patches): **~0.6 s on the 3090, ~0.2 s on the 4090**, against ~1.0–1.2 s per clip streamed one by one and 6.5 / 4.2 s in the reference. A batch of 4: ≈ 2.7 s on the 3090 (compute-bound), ≈ 1.0 s on the 4090 (still copy-bound).
- **Interface:** `encode(encoder, sheet, clips, cached prefix, stream) → {prefix, prompts}`; the engine's cache keys the `Prefix` by the sheet's pixels and the encoder's identity (R3-FRONT's per-piece cache), each `Prompt` by sheet + clip. More clips than fit the device's row budget run in more passes.

## 5. Bars

| level | test | bar |
|---|---|---|
| L0 | `kernels_flash` on random + dumped q/k/v (crush layers 0 and 49) | error vs FP64 ≤ torch SDPA BF16's error vs FP64 (+ its spread) |
| L1 tokens | token ids of the eval prompts + a unicode stress set | identical to the reference tokenizer |
| L1 vision | merged + DeepStack features from R3-CAP's pixel values, against the reference's (an FP32 run) | reported, not the bar: the reference is FP32 here, so BF16 operands are judged where they land, in the final states; if they fail there the vision GEMMs go TF32 |
| L1 layer | layers 0, 1, 48, 49 teacher-forced on R3-CAP's inputs | distance to an FP32 layer oracle (dequantized weights, FP32 activations, exact attention) ≤ the reference's distance to it (+ spread) |
| final | layer-50 states from the reference's token ids and pixels | ours vs the FP32 50-layer run ≤ the reference's vs it |
| batch | crush and AQM (2 guides, one sheet) in one batch, cold and with a cached prefix | each clip's `Prompt` bit-identical to its single-clip encode |
| L2/L4 | the reference renderer fed our `Prompt` (crush, AQM, 0.5 MP) | free-run latent inside the no-change floor; contact sheet, gross defects only |
| speed | encode seconds per GPU, interleaved A/B against the reference's encode | ≤ 1.5 s on the 3090 |

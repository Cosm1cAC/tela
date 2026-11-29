# Plan module · which work each step skips (S1-04 design, draft)

Status: draft. The decision values (anchor steps, densities) are filled in from E1 and L4. The structure does not depend on them.

## Job
`native/src/plan/` decides, for every (step, block), which rows the GEMMs compute and which (query, key) tiles attention computes.
It is the one place where the engine computes less than ComfyUI does. Everything it decides is a deterministic function of:
- the layout,
- the step index,
- the options struct,
- one offline density table,
- the pooled keys of the current call (Spark's routing input).

There is no randomness and no state across clips.

## Inputs
| input | from | notes |
|---|---|---|
| layout: segments (kind, start, stop), latent grid of target and guide | engine core (S1-02) | kinds: text, ref_img, ref_audio, audio, video |
| step index, sigma schedule | sampler loop | 6 steps |
| `PlanOptions` | CLI → one struct, defaults in one place | anchor steps, reusable kinds, per-step scope and top-k |
| density table `[block][head][step]` | offline, built once from S1-01's dumps (SVOO/CalibAtt: sparsity is input-stable) | a file loaded at start-up |
| pooled keys per 64-row key block | the attention producer (S1-03's fused routing) | Spark's routing input |

## Outputs (one `StepPlan` per step, one `BlockPlan` per block)
- `active_rows`: the GEMMs and attention queries run on rows `[0, active_rows)`.
- `kv_tail`: what the last `R` key/value rows are this step: `compute_and_store` (anchor step) or `load` (reuse step).
- `attention`: the plan the attention seam consumes (query blocks × key blocks), built by Spark routing under the row-type rules below.

## Row order (proposal to S1-03; one order for the whole engine)
`[text | audio | ref_audio | video | sheet | guide]`, in kernel row order (the order every buffer, GEMM and the attention kernel see).

- **Exact rows first:** text, target audio and the clip's sound (3,368 rows at 0.92 MP). Spark keeps them dense both ways.
- **Then Spark's joint-video domain as one span:** target video, then the sheet and the guide (26,944 rows).
- **The reusable rows last:** the sheet and the guide (`R` = 6,198 rows). Skipping them is a shorter row count, `active_rows = S − R`: no gathers, no masks, no second GEMM call. Their cached K/V is a fixed tail of the K/V buffer.
- **The clip's sound (244 rows, 0.8 %) is not reused.** That keeps the reusable tail and the joint domain contiguous.
- **Text reuse is out of this order.** It would need text inside the tail and would split the exact span. It enters only if H2/L4 show a gain worth a second order.

RoPE angles and modulation rows travel with each row, and attention ignores row order, so the math equals ComfyUI's packed order `[text | sheet | ref_audio | guide | audio | video]`.

**Tiles.** Segment edges do not fall on 64-row tiles.
- The query range `[0, active_rows)` ends in a partial tile; the kernel already masks partial tiles.
- Keys need no mask: computed rows and the cached tail are both valid keys in one contiguous buffer.
- No padding.

## Reference reuse
- **Anchor steps** (default `{0}`, set by E1/L4): every row is computed. Each block's reference K/V tail is written to the cache as post-RoPE BF16 and quantized with the live step's statistics when it is read back.
- **Reuse steps:** reference rows are neither projected, nor attended as queries, nor sent through the MLP. Each block's K/V tail is loaded from the cache.
- **Which blocks:** blocks 0–29 only, by H1's probe. The sheet and guide rows move 0.05–0.22 from step 1 up to block ~25 and 0.6–1.05 from block 30 on. Blocks 30–49 compute every row at every step: `active_rows = S`, `kv_tail = none`.
- **Cache residency and its PCIe price** (3090, 0.92 MP, S1-01's profile at 300 W; link PCIe 4.0 ×16, about 25 GB/s host to device):
  - **Size:** one block's tail is 6,198 rows × 7168 × 2 (K and V) × 2 B (BF16) = 178 MB. Blocks 0–29 make 5.3 GB of pinned host memory; a two-slot device ring takes 356 MB of VRAM, which S1-02's § 4 must count. BF16 is required (S1-03, `docs/attention.md` a0eed54). Spark quantizes K with the live step's mean over all keys and V with its per-channel max, so a tail cached in INT8 would bake in the anchor step's statistics. The cached post-RoPE BF16 rows are quantized with the live statistics on every reuse step.
  - **Time:** 178 MB at 25 GB/s is 7.1 ms per block. It runs on the copy engine, one block ahead, under ≈ 226 ms of block compute on a reuse Spark step: 3 % of the block's time, hidden. The store at the anchor step (device to host) overlaps the same way. The link is otherwise idle in steady state, because the engine keeps every weight resident.
  - **Energy at the 300 W cap:** moving 178 MB into VRAM costs on the order of 0.02 J (≈ 15 pJ/bit end to end). The compute it replaces is 0.048 s × 297 W ≈ 14 J per block per reuse step. The copy costs about 0.15 % of the joules it saves. The card is power-bound, so saved joules are saved seconds.
  - **What it saves** (`e1/price.py` logic, S1-01's kernel seconds):
    - per Spark step: rows 21.3 % of 7.26 s of row-linear work (GEMMs, quantizer, RoPE, norms, modulation) × 30/50 blocks = 0.93 s, plus 18 % of the exact attention kernel's pairs (reference queries) × 30/50 = 0.47 s, so ≈ 1.4 s of 12.75 s;
    - on the dense step 2: 0.96 s of row-linear work + 21 % of dense attention × 30/50 = 1.47 s, so ≈ 2.4 s of 19.3 s;
    - **render: ≈ 8.3 s of the 89.6 s DiT loop (−9 %)**. All 50 blocks would be ≈ 13.8 s (−15 %), but blocks 30–49 drift too much (H1).
  - **Verdict: it wins at 300 W.** The copy is ~3 % of the time it overlaps and ~0.15 % of the energy it saves. The VRAM ring (0.36 GB) is the real cost, and it must fit in S1-02's budget.
  - **Cheaper alternative, rejected:** caching each block's input (6,198 × 5376 × 2 B = 67 MB) and recomputing the reference rows' QKV every step. That spends 7 ms of GEMM per block to save 7 ms of free copy.
  - No seam: one implementation, pinned host arena + copy stream + one event per block before attention reads the tail.
- **The ComfyUI prototype** `comfy/lab/reuse.py` gives the same function: anchor-step inputs written back into the reference rows. It is the L1 reference for the engine's reuse path.

## Row-type sparsity rules
- Text and audio keys are always exact (as in Spark).
- Reference keys stay exact or join Spark's joint domain, decided by E1.
- Target→target top-k per step comes from the density table. Warm-up steps get their own density (E1/L4), not "dense".
- Reference rows as queries: absent on reuse steps (they are past `active_rows`).

## Pending E1/L4 (each enters the plan only if it passes)
- **Token merging / FIS-DiT anchor frames:** would add a row gather/scatter per affected block (target rows of non-anchor frames out of `active_rows`, their block update interpolated). It is designed only if the probe's interpolation error and L4 pass.
- **Reference-row pruning (ToPi/PCRG):** pruned rows are simply never packed: the layout drops them at start-up, with RoPE positions unchanged.
- **Block caching:** not planned (step caching is dead at 6 steps; the `lcm` sampler re-noises every step).

## Contract with the engine core (S1-02 revision 18:39, items 3 and 6): S1-04 sign-off
Block-level values the plan decides before `norm1`, one pair per (step, block):
- `active_rows`: `S` (dense, every row) or `S − R` (reuse step, blocks 0–29);
- `kv_tail`: `none` (blocks 30–49, or reuse off), `store` (anchor step), `load` (reuse step).

That is all the plan needs at block level. Three things outside `plan.h` are needed and are not in the list:
1. **The host side of the cache:** one pinned host allocation (5.3 GB at 0.92 MP, BF16 post-RoPE, by S1-03's constraint), sized at start-up from the layout. It is a third memory owner, or a declared part of an existing one, and § 4 must count it.
2. **The device ring:** two tail-sized slots that live across steps (the cross-step arena slots of item 3), a copy stream, and one CUDA event per block. Attention waits on that event before reading the tail.
3. **The row order above** (item 6). S1-03 accepts any packing: its kernel maps rows through `order` (per head) back to Spark's layout. The one condition is that the cached tail is in the K/V buffer before attention, because keys are never skipped. The plan's `Inputs` carries the segment list (kind, begin, end) and the frame geometry.

## How the consumers use it
- **GEMMs:** `M = active_rows` on reuse steps; nothing else changes.
- **Attention kernel (S1-03):**
  - queries `[0, active_rows)`, keys `[0, S)`, the tail filled from the cache;
  - block list from the plan;
  - text and audio key blocks always present.
- **Modulation, gates, RoPE tables:** sliced to `[0, active_rows)`; the segment table is in the new row order.

## Tests
- Plan unit test on real layouts: row counts, prefix property, every kind accounted for.
- Anchor steps are bit-identical to the no-reuse engine.
- Reuse steps within the measured tolerance of the lab node's output on the same inputs (L1 on dumps).

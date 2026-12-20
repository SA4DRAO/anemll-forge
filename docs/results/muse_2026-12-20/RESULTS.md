# Muse Glimmer 1.5 30B (Meta INT4) on the M6 Mac mini: GPU baseline vs Apple Neural Engine

Model: Meta's official INT4 release (4-bit weights, one fp16 scale + offset per 256 weights) and Meta's INT4 DFlash-2
drafter. On the ANE the INT4 weights are stored and computed **exactly** (no requantization to 3 bits or LUTs).
Greedy decoding, 256 new tokens, the 32 GB M6 Mac mini with nothing else running.

## Decode speed (tokens/s)

| | GPU (llama.cpp, Q4_K) | ANE (this work) |
|---|---|---|
| plain decode | 9.7 | 8.0 |
| + drafter, code prompt | 14.1 | **19.3** |
| + drafter, explain | 11.2 | **14.5** |
| + drafter, list | 18.1 | **26.6** |
| + drafter, story | 8.9 | **12.0** |
| prefill | 238 | ~105 |

Why the ANE wins with the drafter: verifying 16 drafted tokens costs the ANE only 1.25x a single-token step
(154 ms vs 124 ms), while the GPU's verify cost grows faster. The drafter itself costs 25 ms per cycle on the ANE.

## Correctness
- One 4-layer chunk vs an fp32 reference built from the INT4 weights: max relative error 2.3e-4.
- Full model: greedy tokens identical to llama.cpp on the test prompt; the story text matches the GPU's.
- Speculative decoding output = plain greedy output (it only changes speed).

## How it works
- `coreai/muse_coreai_build.py`: 13 packages of 4 layers (1 GB each) + head (0.7 GB), entries for 8, 16 and 64 rows.
  Each INT4 linear becomes a grouped conv over its 256-weight blocks (weights q-8 as an exact 16-value table), times
  the block scales, plus an offset term from the block sums. Core AI's own INT4 formats fall back to the GPU.
- `coreai/muse_drafter_build.py`: the drafter (1.5 GB), same INT4 scheme.
- `scripts/muse_ane_run.py`: host runtime (KV caches, masks, selector walk).
  `gen` (plain), `spec` (with drafter), `check`, `bench`.

## Long context (up to the model's maximum, 1,048,576 tokens)
Muse has 13 full-attention layers (no position encoding) and 39 sliding layers (2,048-token window). The long-context
layout (`coreai/muse_coreai_build.py segs`, `scripts/muse_ane_run.py spec --long --ctx N --kv f16|i8`) cuts the model
into 14 ANE segments at the full-attention layers; their attention over the whole history runs on the GPU
(`scripts/gpu_attn.py`, a split-key Metal kernel) against a cache in GPU memory. The ANE packages no longer depend on
the context length.

| | fp16 cache | int8 cache (one scale per row) |
|---|---|---|
| memory at 1M | 13.6 GB (does not fit next to the 15 GB of weights) | 7.1 GB (fits, ~3 GB left) |
| practical max | ~512K | **1,048,576** |

Decode speed vs context position (int8 cache, single-token steps):

| context | 1K | 256K | 512K | 1M |
|---|---|---|---|---|
| ms / token | 154 | 223 | 287 | 429 |
| tok/s | 6.5 | 4.5 | 3.5 | 2.3 |

With the drafter, a 16-row verify costs 190 ms at 1K but 2.5 s at 1M, so the runner drafts only while it is cheaper
per token (break-even ~100K for prose) and decodes plainly after that.

Prompt reading slows as the context fills: ~100 tok/s at the start, ~81 tok/s average over 50K. Estimated time to
fill: 128K ~45 min, 256K ~2 h, 1M ~24 h (the attention work grows with the square of the length; even a perfect
kernel on this GPU would need ~6 h for 1M).

Needle test (`scripts/muse_long_test.py`: a passphrase hidden in this repo's own text): 50K tokens, fp16 cache,
needle at 50%: found.

## Limits / blockers
- Prefill is ~2.3x slower than the GPU at short context, and filling very long contexts takes hours (see above).
  A faster multi-row attention kernel is the main remaining speedup; a first matrix-instruction version was slower
  than the plain kernel and was dropped.
- The 4K layout (13 chunks) is faster at short context (no GPU round trips: 12.0 vs 10.5 tok/s on the story prompt).
- Each first load compiles for ~3 minutes and adds ~15 GB to `~/Library/Caches/coreai-cache` on the internal disk
  (must be a real folder there, not a symlink). Changing the packages means deleting their old cache entries.
- Not a server yet: a command-line runner. An OpenAI-compatible server around `spec_one` is the next step.
- Sampling is greedy only.

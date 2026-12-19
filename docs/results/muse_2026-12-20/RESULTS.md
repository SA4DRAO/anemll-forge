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

## Limits / blockers
- Context is 4096 tokens in this build (`--ctx`); longer needs a rebuild and more host memory for the full-attention
  caches. Not tested beyond 4096.
- Prefill is ~2.3x slower than the GPU.
- Each first load compiles for ~3 minutes and adds ~15 GB to `~/Library/Caches/coreai-cache` on the internal disk
  (must be a real folder there, not a symlink). Changing the packages means deleting their old cache entries.
- Not a server yet: a command-line runner. An OpenAI-compatible server around `spec_one` is the next step.
- Sampling is greedy only.

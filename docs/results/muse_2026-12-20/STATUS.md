# Muse Glimmer 1.5 30B: baseline + ANE port (overnight 2026-12-20)

Worktree `/Users/sa4drao/anemll-forge-muse`, branch `feat/muse-ane` (local, not pushed).
Models on the external SSD: `/Volumes/MacOS External Drive/muse-models/{gguf,int4,int4-assistant}`.
llama.cpp master (Muse 1.5 merged 2026-12-18) built at `/Volumes/MacOS External Drive/dev/llama.cpp-muse/build/bin`.
Forge Qwen server: stopped for the benchmark (restart: `~/anemll-forge-start.sh start`).

## Plan
- [ ] 1. GPU baseline: llama-bench + llama-server with Meta's INT4 Q4_K GGUF, with and without the DFlash drafter.
- [ ] 2. ANE probe: does Core AI keep UINT4 PER_BLOCK(256) weights on the ANE? (`coreai/probes/muse_int4_probe.py`)
- [ ] 3. Port one Muse layer to Core AI (sandwich norms, gated attn, sliding/full, softcap, qk scale), match a numpy reference built from the INT4 weights.
- [ ] 4. Full model chunks + head, decode loop, compare tokens with llama.cpp.
- [ ] 5. DFlash-2 drafter on ANE.
- [ ] 6. Write-up: numbers, blockers.

## Log
- 01:20 Probe (`coreai/probes/muse_int4_probe.py`, one Muse MLP 6656->19968->6656, T=8, M6 ANE):
  | format | on ANE | MB | ms | max rel err |
  |---|---|---|---|---|
  | Core AI UINT4 PER_BLOCK(256) (`quantize_weights`) | NO (1 ANE + 2 GPU regions) | 203 | 30.3 | - |
  | Core AI UINT4 PER_CHANNEL | NO | 199 | 28.9 | - |
  | per-(row, 256-block) LUT16 (exact Meta values) | NO (GPU regions) | - | - | - |
  | **grp: exact Meta INT4 as grouped conv (q-8 LUT) + block scale mul + block sum + offset term** | yes | 206 | **3.61** | 2.2e-3 |
  | LUT4 per tensor (Forge 4-bit) | yes | 199 | 1.47 | 1.3e-3 |
  | LUT4 per row | yes | 201 | 7.56 | 1.0e-3 |
  | VQ 2x64 (Forge 3-bit) | yes | 150 | 1.13 | 1.4e-3 |
  => Step 2 done: Meta's INT4 can run exactly on the ANE via the grp rewrite, ~2.5x slower than a LUT4 matmul.
- 01:50 `coreai/muse_coreai_build.py` (QLin = exact INT4 grp rewrite, 4-layer chunks, T=8 entry, CTX 4096, host-owned
  KV) + `scripts/muse_ref.py` (fp32 reference from the INT4 checkpoint) + `scripts/muse_ane_run.py` (runtime).
  Chunk L00-03: 998 MB, builds in 17 s. ANE vs fp32 reference: max rel err 2.3e-4 (rows 0-8), cos >= 0.99993. 
  Residual max|x| grows to ~940 by layer 8 (fp16 ok).
- Qwen handoff: `tools/qwen_handoff/watch.sh` running (pid in ~/muse-work/qwen-watch.log); dormant until ~/muse-work/HANDOFF exists.

# Muse Glimmer 1.5 30B: baseline + ANE port (overnight 2026-12-20)

Worktree `/Users/sa4drao/anemll-forge-muse`, branch `feat/muse-ane` (local, not pushed).
Models on the external SSD: `/Volumes/MacOS External Drive/muse-models/{gguf,int4,int4-assistant}`.
llama.cpp master (Muse 1.5 merged 2026-12-18) built at `/Volumes/MacOS External Drive/dev/llama.cpp-muse/build/bin`.
Forge Qwen server: stopped for the benchmark (restart: `~/anemll-forge-start.sh start`).

## Plan
- [x] 1. GPU baseline: llama-bench + llama-server with Meta's INT4 Q4_K GGUF, with and without the DFlash drafter.
- [x] 2. ANE probe: does Core AI keep UINT4 PER_BLOCK(256) weights on the ANE? (`coreai/probes/muse_int4_probe.py`)
- [x] 3. Port one Muse layer to Core AI (sandwich norms, gated attn, sliding/full, softcap, qk scale), match a numpy reference built from the INT4 weights.
- [x] 4. Full model chunks + head, decode loop, compare tokens with llama.cpp.
- [x] 4b. Speed: 512-row QLin parts, T=64 prefill entry (longer CTX: not done, see RESULTS.md).
- [x] 5. DFlash-2 drafter on ANE (same arch as Forge's Qwen DFlash2: coreai/dflash2_coreai_build.py; block 16, taps 1,13,25,37,49).
- [x] 6. Write-up (RESULTS.md): numbers, blockers.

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
- 02:35 GPU baseline (llama.cpp master ca6e2e4, Metal, Meta INT4 Q4_K GGUF, FA on, nothing else running):
  llama-bench pp512 237.8 tok/s, pp2048 237.3, tg128 9.74. Server greedy 256 tok, 4 prompts: plain 9.66-9.72 tok/s;
  with Meta's DFlash drafter (n-max 15): code 14.1, explain 11.2, list 18.1, story 8.9 tok/s.
  Files: llama_bench.json, server_bench.jsonl, gpu_bench.sh.
- 02:50 FULL MODEL ON THE ANE: 13 chunks (998 MB each) + head (693 MB) = 13.7 GB, built in ~5 min, load 8 s.
  Greedy tokens identical to llama.cpp on the test prompt ([13796, 26, 6451, 537, 7440, 17285, 4938, eos]).
  Decode 4.2 tok/s (238 ms per T=8 call, all ANE time). Prefill with the T=8 entry: 14.6 tok/s.
- 03:40 Speed: every QLin split into 512-row parts (QLIN_ROWS=512, default now): chunk 17.4 -> 9.05 ms (1536-row or
  uneven parts fall off the ANE: 141-150 ms). Head padded to 8 x 25600 rows: 7.2 ms.
  **ANE decode 8.04 tok/s (124 ms / token: 13 x 9.04 ms + head 7.2 ms)**, tokens unchanged.
  Gotchas: (1) set MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 (now default in muse_ane_run.py); without it one chunk compiled
  to the GPU (123 ms) and cached; specializations cached without it crash with it ("Unable to use cached
  specializations"): delete the package's cache entry (~/Library/Caches/coreai-cache/26B131/python/<main.hash hex>).
  (2) The compile cache must be a real folder on the internal disk (a symlink to the SSD breaks loading: nilError);
  each full Muse load adds ~13 GB there, and compiles need ~20 GB of temp space. A copy of the whole cache from
  01:20 is on the SSD at /Volumes/MacOS External Drive/coreai-cache (can be deleted).
- 03:55 Rows per call, chunk L00-03: T=8 9.1 ms, T=16 11.1, T=32 18.1, T=64 37.2. => a 16-row DFlash verify costs
  ~1.2x a decode step (~150 ms full model); T=64 prefill ~0.5 s per 64 tokens (~130 tok/s).
  NEXT: full build with --rows 8,16,64 (in progress), prefill with T=64 in muse_ane_run.py, then the drafter:
  port coreai/dflash2_coreai_build.py + scripts/dflash2_ane_drafter.py to Muse (hidden 6656, inter 19968, 8 kv heads,
  block 16, mask 201818, taps after layers 1,13,25,37,49 = chunk-internal outputs of layers 1, 13, 25, 37, 49;
  drafter weights INT4 -> QLin; embed + lm_head shared with the target).
- Drafter design (from llama.cpp src/models/dflash.cpp + Meta's dflash GGUF metadata):
  * features = residual after target layers 1,13,25,37,49 (0-based; GGUF target_layers 2,14,26,38,50 = inputs) concat
    -> (N, 33280) -> fc (INT4) -> RMSNorm(hidden_norm) -> per draft layer K = rope(k_norm(k_proj)), V = v_proj
    (8 kv heads, ring W=2048, slot = pos % W, NON-causal window |q-k| < 2048).
  * block = [anchor, mask(201818) x 15] RAW target embedding rows (no RMSNorm) at positions p..p+15.
  * 5 layers as scripts/dflash2_drafter_ref.py (dynamic 2-tap grouped conv, group 16), final norm.
  * logits = RAW lm_head (Meta's GGUF has no logit_scale / softcap keys, so llama.cpp applies neither), top-16,
    selector: hp = hidden_projection(h) (256), s = unary + succ[cand] @ (pred_cb[prev] * hp), greedy walk.
  * Taps always sit at chunk-local layer j=1 (chunks 0,3,6,9,12).
  Plan: (A) chunk entries output `tap` for tap chunks; (B) coreai/muse_drafter_build.py: entries ctx16 (feats ->
  K/V rows) and draft16 (block -> hidden) + head raw-logit entry r16; (C) muse_ane_run.py spec loop: verify 16 rows,
  commit k+1 rows, drafter ctx update with the committed rows' taps; (D) validate drafter vs a torch ref
  (scripts/muse_drafter_ref.py adapted from dflash2_drafter_ref.py) and report acceptance + tok/s.
- 01:50 (clock) Spec decode on the ANE: coreai/muse_drafter_build.py (drafter.aimodel 1.5 GB, entries draft / ctx64)
  + head r16 + `muse_ane_run.py spec`. Loader fix: open packages one at a time, load all entries right away (opening
  all first left corrupt cache entries -> nilError on every later load until deleted).
  ANE + drafter, chat-template prompts (same ids as the GPU run), 256 tokens: code 19.3, explain 14.5, list 26.6,
  story 12.0 tok/s (accepted 2.9 / 1.9 / 4.3 / 1.4 per 16-row cycle; target 154 ms + drafter 25 ms per cycle).
  Prefill (T=64): ~105 tok/s. Story output = plain greedy output token for token. File: ane_spec_bench.jsonl.

## Night 2 plan (user: "similar to Qwen/Forge speed, lower quant fine; improve as much as possible; review the work with Muse Glimmer once it runs at Forge-like speed")
Why INT4-exact is slow: decode reads ~14 GB of 4-bit weights per token at ~130 GB/s (bandwidth bound, ~9.5 tok/s ceiling);
Meta's per-256-block scales need the grp rewrite, 3x slower at 64 rows (37 vs 12 ms per chunk). One chunk:
INT4 9.0/11.1/37.2 ms (T=8/16/64), LUT4 7.4/7.8/12.4, vq3 (MLP 3-bit vector LUT + LUT4 attention) 6.3/6.6/13.7, vq2 7.2/7.7/16.6.
- [x] A. vq3 full build (QUANT=vq3 MUSE_OUT=.../coreai-vq3), RTN fit to the INT4 weights (rel err ~14%).
- [x] B. Quality: evalkl INT4 (ref) vs vq3 RTN, 1024 tokens of docs/QUANTIZATION.md: KL mean 0.210, p99 1.0, top-1 agree 81.1%,
  NLL 2.462 vs 2.312 (+6.5%). Too lossy -> C.
- [x] C. GPTQ (scripts/muse_gptq.py, act-order; calibration 48 x 512 tokens of repo docs/code from the INT4 model) ->
  builder QUANT=gptq3 (~/muse-work/coreai-gptq3, internal disk; SSD is full). KL vs INT4: 0.210 -> 0.067, top-1 81% -> 88%,
  NLL +6.5% -> +1.2%. Without act-order GPTQ lost to plain rounding on down_proj. KL text is not in the calibration set.
- RESOLVED BLOCKER (08:40-10:50, user killed the service): ANECompilerService (root) grew to 15 GB RSS while idle and the disk lost ~18 GB during compiles;
  compiles fail ("No space left" / "Failed to allocate memory for file backing"), then cache entries give nilError.
  Before retrying: `ps aux | grep ANECompiler` must show it gone or small, and `df -h` > 25 GB free. Then delete the
  gptq3 chunk cache entries and run spec + gen with MUSE_OUT=~/muse-work/coreai-gptq3. A restart clears it.
- MOVE (user, 11:00): ~/muse-work/move_to_linux.sh (background) moves SSD gguf, gptq-vq3, coreai-vq3, probe -> Linux
  ~/models/muse-archive, then Games/Cyberpunk 2077 -> Linux ~/games. Tailscale is relayed (DERP bom), ~1.5 MB/s, ~20 h.
  Re-run the script if it stops (resumes). When gguf is gone from the SSD: move ~/muse-work/coreai-gptq3 to the SSD
  (rsync, then delete the internal copy) to free 11 GB internal.
- [x] D. Speed (after the compiler service was killed, 10:50): 3-bit GPTQ + INT4 drafter code 24.16 / explain 19.42 /
  list 31.82 / story 17.18 tok/s; plain 11.57; target 93.8 ms + drafter 22.7 ms per cycle; prompt reading 236-281 tok/s.
  The 3-bit drafter fails the ANE compile (95-120 ms per cycle); kept as coreai-gptq3/drafter-vq3.aimodel, unused.
  Forge Qwen for comparison: 32 code / 17 prose / 58 JSON.
- QUEUE (user 11:45: 'schedule as much work as possible, you're on your own today'):
  [x] D2. 3-bit drafter fails only because of the wide fc; with fc INT4 it compiles (17.3 ms/cycle) but accepts less:
      avg 26.20 vs 26.63 tok/s for the INT4 drafter. Default stays INT4 (coreai-gptq3/drafter.aimodel);
      fc-INT4 variant kept as drafter-fcint4.aimodel.
  [x] H. Host overhead: drafter top-16 argpartition was 18 ms/cycle -> exact block-max prefilter 1 ms (subagent found it).
      3-bit + INT4 drafter now code 27.74 / explain 22.41 / list 36.58 / story 19.80; wall 119.7 ms/cycle.
      TODO: re-measure INT4 exact with the fix when disk allows (its numbers predate it).
  NOTE: Core AI cache entries break when other packages compile (chunks vs drafter): compile right before measuring;
      on nilError delete that package's entry. Compiling 13 chunks needs ~20 GB free scratch on the internal disk.
  [x] L. Linux box (GTX 1650, ~/muse-lab, torch 2.16+cu132): scripts/check_gptq_reference.py runs the real gptq() vs a
      float64 textbook GPTQ (explicit inverse, rank-1 eliminations): index agreement 0.9997-1.0, GPTQ < RTN: PASS.
      WikiText-2 raw -> ~/muse-work/data (HF login on the Linux box is expired; fetched with token=False).
  [x] V2. GPTQ v2 (96 x 512, half WikiText-2 train) -> SSD gptq-v2, packages SSD coreai-gptq3v2 (default build now,
      with drafter.aimodel = INT4, drafter-fcint4.aimodel). Docs KL vs INT4 0.0644 (v1 0.0674), top-1 88.9%, NLL +0.9%;
      WikiText-2 test NLL 1.805 vs v1 1.879. Speed (INT4 drafter): code 30.20 / explain 25.47 / list 42.61 / story 18.35.
      v1 packages deleted from the internal disk (rebuildable from gptq-vq3 on the Linux box).
  [x] E (below): done after the Muse part of the move.
- MOVE result (15:57): Muse folders are on the Linux box (~/models/muse-archive: gguf, gptq-vq3, coreai-vq3, probe).
  Bug: zsh read `$L:games` as modifiers, so Cyberpunk was copied into a local folder on the SSD instead (originals kept,
  duplicate deleted). Script fixed (${L}); Cyberpunk move restarted 16:05 (~8 h).
- [x] E. (started 16:07, after the Muse part of the move; Cyberpunk does not affect space) Long-context segs in 3-bit GPTQ. USER (11:40): start only after the Linux move finishes, i.e. when
  ~/muse-work/logs/move_to_linux.log has 'done Cyberpunk' and no move_to_linux.sh / rsync is running. Then:
  1) (done: v2 build already on the SSD at muse-models/coreai-gptq3v2)
  2) QUANT=gptq3 GPTQ_OUT=<SSD>/gptq-v2 MUSE_OUT=<SSD>/coreai-gptq3v2 .venv-convert/bin/python coreai/muse_coreai_build.py segs --rows 8,16,64
     (reuses the gptq3 head); 3) needle test + context sweep (int8 to 1M; try fp16 at 1M: 3-bit weights ~10 GB);
  4) save data, make_charts.py, push. Watch ANECompilerService memory; if it balloons, ask the user to kill it.
  DONE so far: segs built (SSD coreai-gptq3v2/seg_00..13); sweep int8 1M: 113 / 180 / 247 / 390 ms per token at
  1K / 256K / 512K / 1M (INT4: 154 / 223 / 286 / 429). fp16 1M allocates but ~1.1-1.3 s per step (thrashing);
  fp16 512K = int8 speed. Needle: found at 50K fp16 (139.7 tok/s prompt reading) and 128K int8 (26.5 min, 80.5 tok/s).
  muse_long_test --n default raised 24 -> 96 (24 cut off the reasoning before the passphrase).
- [x] F. Muse review on the fast build -> MUSE_REVIEW.md. Valid findings fixed: per-cycle wall time vs ANE timings
  (~20 ms host overhead, now in the tables), over-broad provenance claim, GPTQ edge-case guard. Default reasoning effort
  is xhigh; use reasoning_effort='low' in apply_chat_template for short answers in the 4K window.
- [x] G. RESULTS.md, charts, STATUS.md updated and pushed (feat/muse-ane).

## Night 3 (2026-12-20 evening)
- [x] INT4 re-measure with the host fix. First try (20:40) discarded: target 421 ms per cycle vs ~180 before, while the
      Cyberpunk rsync (4.5 GB RSS, reading the same SSD) ran and ~1.6 GB was swapped out. Rerun after the move ends.
      Log kept: ~/muse-work/logs/spec_int4_fix_contended.log.
      DONE 2026-12-22 in the Muse vs Qwen comparison (../compare_2026-12-22): target 154.5 ms per check;
      thinking low, 3 rounds: 26.2 tok/s with the drafter, 8.0 without (geomean of 7 prompts).
- [x] Heretic (joshuaswarren/Muse-Glimmer-1.5-30B-Heretic): r per layer recovered on the Linux box
      (scripts/heretic_directions.py; layer 0: eigen gap 968x, r left in down 0.8%, in o_proj 1.1%), then 3-bit chunks
      with HERETIC_R (projection on o_proj / down_proj outputs), KL vs INT4, a mild refusal check, speed.
      DONE 21:51: KL vs INT4 0.0774 / top-1 88.0%; spec 28.1 / 22.1 / 35.4 / 17.9; 4 mild requests answered. Packages:
      SSD muse-models/coreai-gptq3v2-heretic (chunks; head + drafter are links to coreai-gptq3v2).

## Night 4 (2026-12-21/22): Muse vs Qwen comparison
- [x] Same 7 prompts, thinking levels, drafter on/off, 5 builds, 3 rounds each; Muse server (scripts/muse_server.py);
      prefill sweep 1K-64K; client-timed server comparison. Results: ../compare_2026-12-22/RESULTS.md.
- Incident: at 01:42 the internal disk filled while compiling the long-context packages; the ANE compiler service
  crashed and restarted, after which every cached build failed to load (nilError) until recompiled. The Muse loader
  now purges and recompiles such a package once (load_pkg), as the Qwen server already did. The compiler service also
  holds ~1.3 GB of disk per package it compiles until it restarts.

## 2026-12-22 afternoon: long context on the Neural Engine
- [x] Full-attention layers on the ANE in context-size entries 16K / 32K / 64K / 128K (build `--ctxs`, Engine switches
      size as the sequence grows); every size gives the 4K entry's exact logits (scripts/muse_ctx_check.py).
      Build: SSD muse-models/coreai-gptq3v2-long (13 chunks, 15 entries each, 772 MB; ~739 MB compile cache each).
- [x] Long-context sweep vs Qwen, 3 rounds, both servers with the drafter: ../compare_2026-12-22/RESULTS.md point 4.
      64K: prefill 185 tok/s (GPU path 126, Qwen 222), decode 24.6 tok/s (GPU path 7.8). 120K: 129 tok/s prefill.
- Open: prompt reading and the drafter check still cost more than Qwen's at 64K+ (178 vs 134 ms per check at 64K);
  candidates: an INT8 cache as in Forge, wider history slices for the 64-row prefill entries.

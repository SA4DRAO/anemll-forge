# Muse Glimmer 1.5 30B vs Forge Qwen 3.8 27B on the Apple Neural Engine (M6 Mac mini, 32 GB)

<!-- summary:start -->
Same Mac, same prompts, greedy decoding, each configuration run three times (medians shown). Data: `runs.jsonl`
(model to model), `server.jsonl` (through each server), `prefill.jsonl` (long prompts); charts and tables are made by
[`make_report.py`](make_report.py) from those files.

**1. Token for token they are equally fast.** With the drafter on, the geometric mean over the 7 prompts is Muse
36.9 / 39.4 / 42.6 tok/s and Qwen 36.9 / 36.7 / 39.5 tok/s at low / medium / high thinking. Without the drafter, Muse
runs 11.6 tok/s and Qwen 10.8 tok/s on every prompt.

![Decode speed, drafter on](charts/decode_drafter_on.png)

**2. At medium and high thinking Muse thinks much longer, so its answers come later.** Median thinking per reply
(drafter on): Muse 32 / 452 / 975 tokens, Qwen 163 / 260 / 293 at low / medium / high; at low Muse thinks less. Through the servers (same thinking budget on both), the
first answer token arrives after a median of:

| thinking | Muse: first answer token | Muse: whole reply | Qwen: first answer token | Qwen: whole reply |
|---|---|---|---|---|
| low | 2.5 s | 11.2 s | 3.2 s | 15.6 s |
| medium | 17.3 s | 21.7 s | 7.5 s | 16.6 s |
| high | 28.0 s | 32.9 s | 7.9 s | 16.2 s |

At low thinking Muse finishes first; at medium and high Qwen does. Once streaming, both run 36-46 tokens/s.

![Through the servers](charts/server.png)

**3. Muse's drafter is not weaker.** Over full replies Muse gets 2.6-6.0 tokens per check (15 drafted) and Qwen
2.4-5.7 (7 drafted), median per prompt. The drafter speeds Muse up 1.9-4.7x and Qwen 2.4-4.8x, depending on the
prompt. Both do worst on free prose (explain, story at low thinking: 2-3 tokens per check). Muse's answer after
long thinking is often drafted 12-16 tokens per check, because the answer repeats text it already wrote while thinking.

![Drafter speedup](charts/drafter_speedup.png)

**4. Long context: Muse now runs entirely on the Neural Engine. Qwen reads long prompts faster; Muse decodes
faster up to about 64K, Qwen beyond.** Muse's 13
full-attention layers used to run on the GPU above 4K tokens, and that path had no drafter. They now run on the
Neural Engine in context-size entries (4K, 16K, 32K, 64K, 128K), as Forge does for Qwen; every entry gives exactly
the 4K entry's output (`scripts/muse_ctx_check.py`, `ctxcheck.jsonl`). Through the servers, 3 rounds, both with the
drafter:

| prompt tokens | prefill tok/s, Muse / Qwen | ms per drafter check, Muse / Qwen | Muse decode tok/s, no drafter: now / before (GPU attention) |
|---|---|---|---|
| 16K | 260 / 291 | 133 / 113 | 10.6 / 8.5 |
| 32K | 238 / 268 | 141 / 120 | 9.9 / 8.1 |
| 64K | 185 / 222 | 178 / 134 | 8.5 / 7.8 |
| 120K | 129 / 169 | 240 / 165 | 6.5 (128K entry) / – |

- **Against the old path**, Muse reads long prompts 1.2-1.5x faster. Without the drafter it decodes 9-24% faster
  (8.5 vs 7.8 tok/s at 64K). With the drafter, which the old path could not run, it decodes about 3x faster (24.6 vs
  7.8 tok/s at 64K); most of that 3x is the drafter.
- **Against Qwen, reading:** Qwen reads prompts faster from 16K up, by 5% at 16K and 26% at 120K, and its drafter
  check costs less at every size (108 vs 122 ms at 1K, 163 vs 240 ms at 120K).
- **Against Qwen, decoding** (the context sweep below: 512-token replies, 3 rounds, both servers, drafter on): Muse's
  drafter gets more tokens per check (summary 4.4 vs 3.0 at 1K, 2.7 vs 2.2 at 120K), which outweighs its costlier
  check up to about 64K. A 300-word summary decodes at 36.8 vs 28.1 tok/s at 1K, 23.3 vs 19.3 at 32K and 16.4 vs
  15.1 at 64K; at 120K Qwen wins, 13.7 vs 11.3. Verbatim copying follows the same pattern (77.6 vs 72.8 at 1K, 21.0
  vs 24.1 at 120K). One caveat: about half of Muse's tokens are thinking (it cannot turn thinking off), while Qwen's
  are all answer, so part of Muse's acceptance edge may be its thinking being easier to draft.
- An earlier version of this point said Qwen should generate faster at every length. The sweep shows that holds only
  above about 64K.
- **The decode column in the full table below favours Muse** at 16K and up (19.4 vs 13.6 tok/s at 120K). That is
  acceptance on very short replies, not engine speed: Qwen's reply is 9 tokens (2-5 checks) at 1.8-4.5 tokens per
  check, Muse's is about 60 tokens (mostly thinking) at 2.9-4.7. Do not read it as Muse decoding faster.
- The hidden fact was found in all 36 runs.

The no-drafter "now" numbers come from `muse_ctx_check.py`: a 3,500-token prompt run in each entry. Each entry
computes attention over its full size, so the cost matches a prompt that fills it.

![Long context](charts/long_context.png)

**5. Builds.** Muse 3-bit GPTQ is 1.41x faster than Meta's INT4 with the drafter (36.9 vs 26.2 tok/s, thinking low)
and 1.45x without (11.6 vs 8.0). Muse Heretic 3-bit runs 33.9 / 11.4 tok/s. Qwen's base and Heretic builds run the
same speed (37.6 vs 36.9 with the drafter, 10.7 vs 10.8 without).

![Builds](charts/builds.png)
<!-- summary:end -->

## What was compared

| | Muse Glimmer 1.5 30B | Qwen 3.8 27B (Forge) |
|---|---|---|
| Main build | 3-bit GPTQ (`coreai-gptq3v2`) | Ultimate-Heretic 3-bit GPTQ, kv8 cache (`ultimate_gptq_kv8`) |
| Other builds | Meta INT4 exact; Heretic 3-bit (refusal directions removed) | Base 3-bit, plain rounding (`release_vq3pA`) |
| Drafter | Meta's INT4 DFlash-2, 15 drafts per check | DFlash-2 LUT4, 7 drafts per check |
| Thinking levels | low, medium, high (cannot be turned off) | off, low, medium, high |
| Engine | `scripts/muse_ane_run.py` (ANE chunks, context-size entries 4K-128K; above 128K: ANE segments + GPU attention) | `forge.py serve` (ANE, 128K context build) |
| Server | `scripts/muse_server.py` (new) | `scripts/qwen38_server.py` |

Seven prompts ([`prompts.json`](../../../scripts/compare/prompts.json)): code (merge sorted lists, with tests),
explain (vaccines, for a teenager), json (8 planets), story (300 words), math (two trains), qa (seasons, two sentences),
summarize (five bullets over a ~700-token WikiText excerpt).

## How it was measured

- **Same work for both:** the same prompts, greedy decoding (temperature 0), at most 3,072 new tokens, one model in
  memory at a time, nothing else running.
- **Three rounds:** every configuration ran up to three times; tables and charts show the median, and `spread` is
  (max - min) / median of tokens/s. Greedy output is not bit-identical between runs on the ANE (one code reply was
  486 tokens in one round and 494 in another), so lengths and speeds move a little between rounds.
- **Model to model** (`runs.jsonl`): engine timings only. Muse: the engine's own decode clock. Qwen: the server's log
  line for the request (prefill / decode seconds measured inside the engine, before HTTP). Tokens per check: Muse from
  the engine, Qwen from the log's `tok/verify`.
- **Model + server** (`server.jsonl`): both OpenAI-compatible servers, streamed, timed by the client: first token,
  first answer token, total time, streamed tokens/s, answer characters/s. Each request starts with a unique line, so
  neither server's prefix cache can reuse more than the shared system prompt.
- **Prefill** (`prefill.jsonl`): a document of 1K-64K tokens (this repo's own source and docs) with a fact hidden in
  the middle, then a question about it; thinking off (Qwen) / low (Muse), 96-token answer. Unique first line per
  request. Muse uses the earlier long-context engine here (ANE segments + GPU attention, fp16 cache, 65,536 context).
- **Long context** (`longctx.jsonl`, later the same day): the same documents, 1K-120K tokens, through both servers with
  the drafter on (Muse: 3-bit build with context-size entries, `--ctx 131072`; Qwen: Heretic 128K build), 96 output
  tokens, Muse at thinking low (its thinking budget then closes after 48 tokens), Qwen with thinking off. Timings
  from each server's log line; 3 rounds. Prefill tok/s counts only the tokens actually read: at 4K, Muse's server
  reused 151 cached prompt tokens, which are left out.
- **Tokenizers differ** (Muse 202K vocabulary, Qwen 248K), so tokens/s is not the whole story: answer characters/s
  and seconds to a full reply compare the work the reader sees.

### Differences that could not be removed

- **Thinking budget.** Forge's Qwen server closes thinking at a budget: low 2,048, medium 6,144, high 12,288 tokens,
  capped at max(max_tokens - 4,096, max_tokens / 2) = 1,536 tokens here. The model-to-model Muse runs have no budget
  (the engine has none), so at high thinking Muse may think until the 3,072-token limit and never answer (story,
  high). The Muse server applies the same budget rule as Qwen's, so the server comparison is like for like.
- **Thinking off.** Muse cannot skip thinking; Qwen's "off" rows have no Muse counterpart.
- **Prefill in the main grid.** Qwen's server caches prompt prefixes and each prompt repeats across thinking levels,
  so Qwen's prefill seconds in `runs.jsonl` are not comparable; use the prefill sweep.
- **Context size.** In the model-to-model runs Muse used its 4,096-token entries; Qwen ran its 128K build (as it is
  normally served). Both pick the smallest context entry that holds the sequence, so short prompts cost the same.

<!-- auto:start -->
### Decode speed, drafter on / off (tokens/s)

| prompt | thinking | Muse on | Muse off | Qwen on | Qwen off | Muse tokens (think + answer) | Qwen tokens (think + answer) | spread |
|---|---|---|---|---|---|---|---|---|
| code | off | – | – | 63.0 | 10.8 | – | 0 + 470 | 3% |
| code | low | 72.1 | 11.6 | 52.4 | 10.8 | 27 + 467 | 125 + 542 | 15% |
| code | medium | 48.8 | 11.6 | 51.5 | 10.8 | 452 + 464 | 152 + 664 | 6% |
| code | high | 46.5 | 11.6 | 48.2 | 10.8 | 936 + 441 | 108 + 381 | 7% |
| explain | off | – | – | 24.2 | 10.7 | – | 0 + 400 | 10% |
| explain | low | 19.5 | 11.6 | 26.3 | 10.8 | 25 + 348 | 163 + 474 | 13% |
| explain | medium | 22.0 | 11.6 | 25.2 | 10.7 | 541 + 772 | 303 + 536 | 16% |
| explain | high | 22.9 | 11.6 | 25.0 | 10.8 | 1772 + 781 | 93 + 389 | 6% |
| json | off | – | – | 50.1 | 10.8 | – | 0 + 675 | 5% |
| json | low | 59.3 | 11.6 | 48.9 | 10.8 | 164 + 440 | 275 + 655 | 5% |
| json | medium | 47.9 | 11.6 | 50.3 | 10.8 | 570 + 445 | 345 + 652 | 5% |
| json | high | 50.5 | 11.6 | 51.8 | 10.9 | 975 + 443 | 516 + 572 | 3% |
| story | off | – | – | 19.9 | 10.7 | – | 0 + 468 | 7% |
| story | low | 17.9 | 11.6 | 22.2 | 10.8 | 23 + 353 | 77 + 408 | 5% |
| story | medium | 44.9 | 11.5 | 20.9 | 10.7 | 1647 + 407 | 166 + 411 | 11% |
| story | high | 58.8 | 11.6 | 39.3 | 10.9 | 3083 + 0 (cut) | 1561 + 341 | 16% |
| math | off | – | – | 54.3 | 10.8 | – | 0 + 1001 | 9% |
| math | low | 53.7 | 11.6 | 52.3 | 10.8 | 184 + 499 | 340 + 432 | 5% |
| math | medium | 46.5 | 11.6 | 53.1 | 10.8 | 450 + 346 | 364 + 466 | 6% |
| math | high | 40.6 | 11.6 | 49.3 | 10.8 | 824 + 318 | 293 + 451 | 4% |
| qa | off | – | – | 28.3 | 10.7 | – | 0 + 52 | 3% |
| qa | low | 30.0 | 11.6 | 29.9 | 10.8 | 76 + 57 | 61 + 71 | 18% |
| qa | medium | 39.3 | 11.6 | 34.3 | 10.8 | 224 + 49 | 73 + 75 | 4% |
| qa | high | 35.7 | 11.6 | 35.2 | 10.8 | 748 + 49 | 66 + 69 | 7% |
| summarize | off | – | – | 32.8 | 10.8 | – | 0 + 301 | 14% |
| summarize | low | 38.6 | 11.6 | 40.0 | 10.8 | 32 + 264 | 237 + 237 | 5% |
| summarize | medium | 34.6 | 11.6 | 36.3 | 10.8 | 222 + 271 | 260 + 233 | 11% |
| summarize | high | 55.5 | 11.6 | 35.4 | 10.8 | 1513 + 314 | 331 + 224 | 10% |

### Drafter acceptance (tokens per check, drafter on)

| prompt | thinking | Muse | Muse in thinking | Muse in answer | Qwen |
|---|---|---|---|---|---|
| code | low | 8.65 | 8.50 | 8.66 | 5.88 |
| code | medium | 5.83 | 3.82 | 12.11 | 5.55 |
| code | high | 5.53 | 4.36 | 13.21 | 5.20 |
| explain | low | 2.33 | 5.40 | 2.23 | 2.84 |
| explain | medium | 2.63 | 2.58 | 2.66 | 2.72 |
| explain | high | 2.73 | 2.63 | 2.99 | 2.71 |
| json | low | 7.11 | 5.31 | 8.19 | 5.27 |
| json | medium | 5.73 | 3.85 | 15.31 | 5.43 |
| json | high | 6.04 | 4.71 | 15.86 | 5.59 |
| story | low | 2.12 | 8.33 | 2.02 | 2.39 |
| story | medium | 5.36 | 4.64 | 15.72 | 2.27 |
| story | high | 7.04 | 7.04 | – | 4.27 |
| math | low | 6.44 | 7.00 | 6.25 | 5.65 |
| math | medium | 5.56 | 5.31 | 5.93 | 5.73 |
| math | high | 4.86 | 4.25 | 7.76 | 5.32 |
| qa | low | 3.57 | 2.82 | 5.89 | 3.23 |
| qa | medium | 4.72 | 4.11 | 16.00 | 3.70 |
| qa | high | 4.26 | 4.11 | 13.33 | 3.80 |
| summarize | low | 4.62 | 4.71 | 4.61 | 4.31 |
| summarize | medium | 4.14 | 3.74 | 4.57 | 3.91 |
| summarize | high | 6.64 | 7.18 | 4.88 | 3.82 |

### Builds (thinking low; Qwen also thinking off)

| build | thinking | drafter | tok/s (geomean over prompts) | answer chars/s | rounds |
|---|---|---|---|---|---|
| Muse INT4 | low | on | 26.2 | 66 | 3 |
| Muse INT4 | low | off | 8.0 | 23 | 3 |
| Muse 3-bit GPTQ | low | on | 36.9 | 114 | 3 |
| Muse 3-bit GPTQ | low | off | 11.6 | 36 | 3 |
| Muse Heretic 3-bit | low | on | 33.9 | 108 | 3 |
| Muse Heretic 3-bit | low | off | 11.4 | 36 | 3 |
| Qwen base 3-bit (plain rounding) | off | on | 36.1 | 137 | 3 |
| Qwen base 3-bit (plain rounding) | off | off | 10.8 | 41 | 3 |
| Qwen base 3-bit (plain rounding) | low | on | 37.6 | 74 | 3 |
| Qwen base 3-bit (plain rounding) | low | off | 10.7 | 22 | 3 |
| Qwen Heretic 3-bit GPTQ | off | on | 35.9 | 134 | 3 |
| Qwen Heretic 3-bit GPTQ | off | off | 10.8 | 41 | 3 |
| Qwen Heretic 3-bit GPTQ | low | on | 36.9 | 89 | 3 |
| Qwen Heretic 3-bit GPTQ | low | off | 10.8 | 25 | 3 |

### Prefill (prompt reading) and decode after it

Decode here is the 96-token answer after the document: Muse on its long-context engine without the drafter (fp16 cache), Qwen on its 128K server with the drafter. Every run found the hidden fact (30 of 30).

| model | prompt tokens | prefill tok/s | decode tok/s | rounds |
|---|---|---|---|---|
| muse | 1192 | 223 | 8.9 | 3 |
| muse | 4193 | 244 | 8.7 | 3 |
| muse | 16192 | 217 | 8.5 | 3 |
| muse | 32193 | 177 | 8.1 | 3 |
| muse | 64193 | 126 | 7.8 | 3 |
| qwen | 1076 | 269 | 40.9 | 3 |
| qwen | 4076 | 279 | 41.0 | 3 |
| qwen | 16077 | 285 | 26.9 | 3 |
| qwen | 32076 | 267 | 25.1 | 3 |
| qwen | 64076 | 222 | 16.8 | 3 |

### Long context, all on the Neural Engine (drafter on, through the servers)

Muse now runs its full-attention layers on the Neural Engine in context-size entries (4K, 16K, 32K, 64K, 128K), like Forge does for Qwen. Same document-and-question prompts and harness for both models; decode is the reply after the document (Qwen 9 tokens, Muse about 60), so it shows drafter acceptance on a short reply more than engine speed; compare engines by ms per drafter check (see point 4). Hidden fact found: 36 of 36 runs.

| prompt tokens | Muse prefill tok/s | Qwen prefill tok/s | Muse decode tok/s | Qwen decode tok/s | ms per drafter check, Muse / Qwen | Muse before (GPU attention, no drafter): prefill / decode | rounds |
|---|---|---|---|---|---|---|---|
| 1,000 | 264 | 276 | 25.6 | 39.9 | 116 / 113 | 223 / 8.9 | 3 |
| 4,000 | 265 | 293 | 28.7 | 40.9 | 126 / 110 | 244 / 8.7 | 3 |
| 16,000 | 260 | 291 | 27.4 | 19.9 | 133 / 113 | 217 / 8.5 | 3 |
| 32,000 | 238 | 268 | 27.9 | 24.9 | 141 / 120 | 177 / 8.1 | 3 |
| 64,000 | 185 | 222 | 24.6 | 16.7 | 178 / 134 | 126 / 7.8 | 3 |
| 120,000 | 129 | 169 | 19.4 | 13.6 | 240 / 165 | – | 3 |

### Context sweep, both on the Neural Engine, drafter on (`ctx_sweep.jsonl`)

Through each server, 3 rounds, medians. The document is in the system message with a unique first line; the summary request reads it cold, the copy request reuses it from the prefix cache. Up to 512 new tokens. Qwen thinking off; Muse thinking low (it cannot turn thinking off; its thinking tokens count as decode). Same text for both; Muse's tokenizer makes about 8% fewer tokens of it. Every Muse reply used the full 512 tokens (about 256 of them thinking); Qwen's summaries finished on their own, so compare speeds, not answers.

| size | model | prompt tokens | prefill tok/s | summary tok/s | summary tokens/check | copy tok/s | copy tokens/check | ms per check | Muse thinking tokens (summary / copy) | rounds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1K | muse | 1,259 | 269 | 36.8 | 4.41 | 77.6 | 9.46 | 122 | 260 / 265 | 3 |
| 1K | qwen | 1,232 | 268 | 28.1 | 3.04 | 72.8 | 7.88 | 108 | – | 3 |
| 4K | muse | 4,241 | 286 | 28.0 | 3.66 | 50.3 | 6.57 | 131 | 79 / 257 | 3 |
| 4K | qwen | 4,529 | 285 | 25.1 | 2.71 | 41.6 | 4.49 | 108 | – | 3 |
| 16K | muse | 15,151 | 272 | 25.9 | 3.44 | 53.7 | 7.06 | 131 | 257 / 256 | 3 |
| 16K | qwen | 16,626 | 285 | 21.5 | 2.57 | 37.4 | 4.45 | 119 | – | 3 |
| 32K | muse | 30,789 | 241 | 23.3 | 3.40 | 35.7 | 5.23 | 146 | 259 / 258 | 3 |
| 32K | qwen | 33,830 | 263 | 19.3 | 2.59 | 30.4 | 4.06 | 134 | – | 3 |
| 64K | muse | 59,702 | 190 | 16.4 | 2.89 | 27.6 | 4.88 | 177 | 257 / 256 | 3 |
| 64K | qwen | 65,739 | 220 | 15.1 | 2.24 | 25.9 | 3.85 | 148 | – | 3 |
| 120K | muse | 110,458 | 134 | 11.3 | 2.71 | 21.0 | 5.01 | 240 | 162 / 257 | 3 |
| 120K | qwen | 119,806 | 169 | 13.7 | 2.24 | 24.1 | 3.94 | 163 | – | 3 |

### Through the servers (client timings, drafter on)

| model | thinking | prompt | first token s | first answer token s | total s | stream tok/s | answer chars/s | finished |
|---|---|---|---|---|---|---|---|---|
| qwen | off | code | 0.56 | 0.6 | 6.7 | 61.8 | 201 | 3/3 |
| qwen | off | explain | 0.43 | 0.4 | 14.5 | 26.0 | 109 | 3/3 |
| qwen | off | json | 0.52 | 0.5 | 13.6 | 51.6 | 147 | 3/3 |
| qwen | off | story | 0.54 | 0.5 | 21.6 | 21.1 | 93 | 3/3 |
| qwen | off | math | 0.65 | 0.6 | 18.1 | 51.7 | 136 | 3/3 |
| qwen | off | qa | 0.43 | 0.4 | 2.0 | 31.6 | 167 | 3/3 |
| qwen | off | summarize | 2.92 | 2.9 | 12.5 | 32.0 | 144 | 3/3 |
| muse | low | code | 0.88 | 1.1 | 6.6 | 70.0 | 221 | 3/3 |
| muse | low | explain | 0.33 | 0.8 | 23.8 | 21.5 | 94 | 3/3 |
| muse | low | json | 0.34 | 4.2 | 11.8 | 53.5 | 190 | 3/3 |
| muse | low | story | 0.34 | 0.5 | 23.2 | 20.2 | 81 | 3/3 |
| muse | low | math | 0.44 | 4.5 | 11.2 | 50.0 | 154 | 3/3 |
| muse | low | qa | 0.34 | 2.5 | 5.5 | 26.8 | 129 | 3/3 |
| muse | low | summarize | 2.57 | 3.2 | 10.7 | 35.9 | 158 | 3/3 |
| qwen | low | code | 0.66 | 3.2 | 12.0 | 56.3 | 206 | 3/3 |
| qwen | low | explain | 0.44 | 3.1 | 20.8 | 25.8 | 112 | 3/3 |
| qwen | low | json | 0.53 | 6.5 | 16.9 | 52.0 | 158 | 3/3 |
| qwen | low | story | 0.44 | 2.5 | 20.8 | 21.5 | 83 | 3/3 |
| qwen | low | math | 0.67 | 7.0 | 13.9 | 55.3 | 143 | 3/3 |
| qwen | low | qa | 0.45 | 2.2 | 4.3 | 33.3 | 153 | 3/3 |
| qwen | low | summarize | 2.90 | 9.3 | 15.6 | 38.0 | 170 | 3/3 |
| muse | medium | code | 0.65 | 13.4 | 18.5 | 45.5 | 307 | 3/3 |
| muse | medium | explain | 0.34 | 17.3 | 46.1 | 20.9 | 96 | 3/3 |
| muse | medium | json | 0.34 | 18.3 | 21.7 | 46.5 | 413 | 3/3 |
| muse | medium | story | 0.34 | 41.0 | 44.2 | 42.5 | 568 | 3/3 |
| muse | medium | math | 0.97 | 11.3 | 17.8 | 49.2 | 191 | 3/3 |
| muse | medium | qa | 0.34 | 6.0 | 6.2 | 37.2 | 945 | 3/3 |
| muse | medium | summarize | 2.52 | 19.9 | 26.0 | 54.6 | 178 | 3/3 |
| qwen | medium | code | 0.45 | 2.7 | 13.7 | 54.1 | 193 | 3/3 |
| qwen | medium | explain | 0.45 | 8.7 | 26.2 | 25.5 | 111 | 3/3 |
| qwen | medium | json | 0.54 | 12.4 | 23.6 | 50.8 | 164 | 3/3 |
| qwen | medium | story | 0.45 | 7.5 | 27.7 | 23.1 | 87 | 3/3 |
| qwen | medium | math | 0.69 | 7.3 | 16.6 | 55.2 | 142 | 3/3 |
| qwen | medium | qa | 0.45 | 3.6 | 5.5 | 34.7 | 162 | 3/3 |
| qwen | medium | summarize | 2.97 | 9.2 | 16.6 | 39.5 | 175 | 3/3 |
| muse | high | code | 0.76 | 31.6 | 34.6 | 44.3 | 367 | 3/3 |
| muse | high | explain | 0.34 | 61.3 | 93.5 | 23.1 | 108 | 3/3 |
| muse | high | json | 0.85 | 22.3 | 26.1 | 59.2 | 434 | 3/3 |
| muse | high | story | 0.34 | 41.2 | 45.1 | 45.7 | 534 | 3/3 |
| muse | high | math | 0.97 | 21.0 | 26.9 | 44.9 | 185 | 3/3 |
| muse | high | qa | 0.34 | 14.9 | 15.4 | 36.5 | 726 | 3/3 |
| muse | high | summarize | 2.53 | 28.0 | 32.9 | 54.7 | 189 | 3/3 |
| qwen | high | code | 0.69 | 5.5 | 11.1 | 50.0 | 206 | 3/3 |
| qwen | high | explain | 0.46 | 5.1 | 19.3 | 25.7 | 114 | 3/3 |
| qwen | high | json | 0.55 | 13.9 | 23.7 | 49.2 | 176 | 3/3 |
| qwen | high | story | 0.46 | 31.5 | 36.3 | 41.2 | 311 | 3/3 |
| qwen | high | math | 0.69 | 7.9 | 15.0 | 49.2 | 142 | 3/3 |
| qwen | high | qa | 0.46 | 2.9 | 4.9 | 35.1 | 174 | 3/3 |
| qwen | high | summarize | 3.01 | 11.6 | 16.2 | 34.2 | 201 | 3/3 |
<!-- auto:end -->

## Muse server

[`scripts/muse_server.py`](../../../scripts/muse_server.py): an OpenAI-compatible server for the Muse ANE engine.

```bash
MUSE_OUT="/Volumes/MacOS External Drive/muse-models/coreai-gptq3v2-long" .venv/bin/python scripts/muse_server.py --port 8772 --ctx 131072
```

The `-long` build is the 3-bit build with context-size entries (first load compiles for about 21 minutes):

```bash
MUSE_OUT=<dir> QUANT=gptq3 GPTQ_OUT=<gptq-v2 dir> .venv-convert/bin/python coreai/muse_coreai_build.py chunk 0-3 --rows 8,16,64 --ctxs 16384,32768,65536,131072
```
(one call per 4-layer chunk; `head.aimodel` and the drafter are the 3-bit build's.)

- `POST /v1/chat/completions` (streamed or not), `GET /v1/models`, `GET /health`.
- Thinking streams as `delta.reasoning_content`, the answer as `delta.content`; `reasoning_effort` low / medium / high
  / xhigh (`enable_thinking: false` maps to low).
- Same thinking budget rule as Forge's Qwen server; at the budget it closes the thinking and opens the answer.
- Prefix cache: the last request's cache is kept, so a follow-up turn only reads the new part (checked: a 658-token
  follow-up reused 172 tokens; the same 16.7K prompt sent twice took 4 s instead of 65 s; another question on the
  same 16.7K document took 2 s). Muse's sliding-window layers keep only the last 2,048 positions, so the server
  snapshots those rings (about 0.1 GB each, up to 3) at the start of the last message and of the last 64-token piece.
- Disk tier (`PROMPT_DISK_DIR`), as in Forge's Qwen server: a 16.7K prompt came back from disk in 4 s after another
  prompt replaced it, and in 5 s after a restart, with the same reply.
- Tool calls (OpenAI `tools` / `tool_calls`, streamed and not), sampling (temperature, top_p, top_k, min_p,
  presence, DRY, seed; defaults from Muse's generation_config) with distribution-preserving speculative acceptance,
  stop strings, loop guard, background priority with preemption, cancel on client disconnect, CORS, OpenTelemetry.
  [`server_features.py`](../../../scripts/compare/server_features.py) checks all of it on the model: 16 of 16 pass.
- One request at a time. Up to the build's largest context entry (128K) everything runs on the Neural
  Engine; a larger `--ctx` switches to the GPU-attention engine (`--kv f16|i8`, up to 1M tokens).
- Checked against the engine ([`server_smoke.py`](../../../scripts/compare/server_smoke.py)): streamed and non-streamed
  replies match, the cache and budget work, and the reply equals the engine's own run from the same round of
  conditions (494 tokens; an engine run in an earlier round gave 486, see the note on rounds above).
- Start and stop it with [`scripts/muse_server.sh`](../../../scripts/muse_server.sh) `start | stop | restart | status | log`.

## Reproduce

```bash
.venv/bin/python scripts/compare/compare.py muse --quant gptq3v2 --muse-out <build> --levels low,medium,high --out runs.jsonl [--plain --drafter off]
.venv/bin/python scripts/compare/compare.py qwen --quant heretic_gptq_kv8 --log <server log> --levels off,low,medium,high --out runs.jsonl
.venv/bin/python scripts/compare/compare.py server --model-name muse|qwen --port <port> --levels low,medium,high --out server.jsonl
.venv/bin/python scripts/compare/compare.py qwen --model-name muse|qwen --port <port> --log <server log> --levels low|off --n 96 \
    --prefill-sizes 1000,4000,16000,32000,64000,120000 --out longctx.jsonl
python make_report.py
```

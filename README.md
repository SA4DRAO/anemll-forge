# ANEMLL Forge: SA4DRAO fork

A fork of [Anemll/anemll-forge](https://github.com/Anemll/anemll-forge). Everything here was built and measured on
one M6 Mac mini with 32 GB of memory. It adds Muse Glimmer 1.5 30B on the Neural Engine, a head-to-head comparison
with Forge's Qwen 3.8 27B, server features for the Qwen server, tooling that fits a 27B quantization run in 32 GB,
and interpretability experiments. Upstream's own READMEs follow unchanged: the [Qwen3.8 27B one](#anemll-forge-upstream-qwen38-27b-on-m6), with
setup and run instructions for the servers used here, then the [Qwen4 35B one](#anemll-forge-upstream-qwen4-35b) for upstream's
newer multimodal app (branch `qwen4-35B`, merged here).

## 1. Muse Glimmer 1.5 30B on the Neural Engine

Muse runs on the Apple Neural Engine from Meta's INT4 release, in two builds:
- **INT4 exact:** token for token the same output as llama.cpp.
- **3-bit GPTQ:** the default, fitted with WikiText and repository calibration.

The pieces:
- **Drafter:** Meta's DFlash-2 drafter runs on the Neural Engine too.
- **Context:** everything stays on the Neural Engine up to 128K tokens, in context-size entries whose output matches
  the 4K entry exactly. Above 128K the full-attention layers move to the GPU, up to 1M tokens with an int8 cache.
- **Heretic variant:** refusal directions recovered and removed; 33.9 tok/s with the drafter, 11.4 without.
- **Server:** [`scripts/muse_server.py`](scripts/muse_server.py), OpenAI-compatible, with the Qwen server's features:
  tool calls, sampling, streamed thinking, a prefix cache and disk tier, cancel on disconnect, background jobs and
  Forge's thinking budget. Checked end to end on the model, 16 of 16 ([`server_features.py`](scripts/compare/server_features.py)).

| Decode, tokens/s | GPU (llama.cpp Q4_K) | Neural Engine, INT4 exact | Neural Engine, 3-bit GPTQ |
|---|---|---|---|
| no drafter | 9.7 | 8.0 | 11.6 |
| with drafter, code | 14.1 | 19.3 | 30.2 |
| with drafter, story | 8.9 | 12.0 | 18.4 |

Details: [Muse results](docs/results/muse_2026-12-20/RESULTS.md), [build log and status](docs/results/muse_2026-12-20/STATUS.md),
[Muse's own review of the work](docs/results/muse_2026-12-20/MUSE_REVIEW.md).

## 2. Muse 30B vs Forge Qwen 3.8 27B

Same Mac, same prompts, greedy decoding, three rounds, medians. Full results, data and charts:
[docs/results/compare_2026-12-22/RESULTS.md](docs/results/compare_2026-12-22/RESULTS.md).

| | Muse 30B, 3-bit GPTQ | Qwen 27B Heretic, 3-bit GPTQ |
|---|---|---|
| Decode, drafter on (geomean of 7 prompts, low / medium / high thinking) | 36.9 / 39.4 / 42.6 tok/s | 36.9 / 36.7 / 39.5 tok/s |
| Decode, drafter off | 11.6 tok/s | 10.8 tok/s |
| Median thinking tokens (low / medium / high) | 32 / 452 / 975 | 163 / 260 / 293 |
| Through the server: median seconds to a whole reply (low / medium / high) | 11.2 / 21.7 / 32.9 | 15.6 / 16.6 / 16.2 |
| Prefill tok/s at 16K / 64K / 120K | 260 / 185 / 129 | 291 / 222 / 169 |
| ms per drafter check at 16K / 64K / 120K | 133 / 178 / 240 | 113 / 134 / 165 |
| Decode, 300-word summary of a 1K / 32K / 64K / 120K document | 36.8 / 23.3 / 16.4 / 11.3 tok/s | 28.1 / 19.3 / 15.1 / 13.7 tok/s |
| Thinking off | not possible | yes |

- **Short prompts:** the two decode at the same speed. Muse thinks much longer at medium and high, so Qwen answers
  sooner there; at low thinking Muse finishes first.
- **Long context, Muse before vs now:** its attention used to run on the GPU above 4K tokens, with no drafter. Now
  it reads long prompts 1.2-1.5x faster and, with the drafter, decodes about 3x faster.
- **Long context, Muse vs Qwen:** Qwen reads long prompts 5-26% faster from 16K up, and each drafter check costs less.
  Muse's drafter gets more tokens per check, so Muse decodes faster up to about 64K and Qwen beyond
  ([chart](docs/results/compare_2026-12-22/charts/ane_scaling.png)). About half of Muse's tokens there are thinking,
  which Muse cannot turn off.
- **Recall:** both models found the hidden fact in every long-context run.

## 3. Qwen server features ([`scripts/qwen38_server.py`](scripts/qwen38_server.py))

Speed of the Ultimate-Heretic 27B server, 128K context, drafter on the Neural Engine:
- **Short prompts:** about 59 tok/s on code and 22 tok/s on prose.
- **Long prompt:** a 17.9K-token prompt reads at 262 tok/s.
- **Repeats:** the same prompt sent again gets its first token in 0.3 s.

Sources: [branch benchmark](docs/results/branches_2026-12-12/README.md), [server speed and concurrency](docs/results/heretic_2026-12-12/README.md).

| Feature | How to turn it on | Result |
|---|---|---|
| Disk tier for prompt snapshots | `PROMPT_DISK_DIR` (off by default; it stores conversations on disk) | A 17.9K-token prompt pushed out of memory comes back in 0.6 s instead of 65 s. 64K-126K prompts restore in 0.9-1.8 s instead of 5-13 min, with identical output. [Report](docs/REPORT_prompt_disk_tier.md) |
| Drop requests whose client disconnected | always on | Once dropped a request whose client was still waiting; 36 repeats did not reproduce it |
| Snapshot that no longer fits the context entry | always on | Dropped instead of failing the request |
| Background jobs | `"priority": "background"`; [`scripts/idle_worker.py`](scripts/idle_worker.py) | Jobs run only while the server is idle and give way to any new request ([notes](docs/results/idle_work_2026-12-12/README.md)) |
| OpenTelemetry traces | `OTEL_EXPORTER_OTLP_ENDPOINT` | One span per chat request, with token counts, speed and draft acceptance ([setup](#opentelemetry-tracing)) |
| Qwen's own MTP layer as the drafter | `MTP_DIR` | Slower: 24 tok/s on code against 59 with DFlash2; kept for experiments |
| Drafter on the GPU instead of the Neural Engine | `COREAI_DRAFTER_COMPUTE` | About 25% slower ([data](docs/results/drafter_placement/)) |

Tried and not kept: copy drafting from earlier text (prompt lookup). Its gains were within run-to-run noise.

## 4. Tooling for a 32 GB Mac

- **GPTQ, 27B:** `FREE_DONE=1` drops each exported layer, and resumable segments (`START`, `NLAYERS`, `HS_DIR`) let
  the run fit in 32 GB.
- **KL evaluation:** the BF16 reference streams from the Hub (`HF_REPO`), so it needs about 12 GB of disk.
- **LUT export:** `lm_head` is exported on the CPU, so it fits beside its copy.
- **Power:** a tokens-per-watt benchmark for Apple Silicon, [`tools/mac_toks_per_watt/bench.py`](tools/mac_toks_per_watt/bench.py).

## 5. Experiments on the 27B

All in [`experiments/neurons/`](experiments/neurons/):
- **Neuron atlas:** for all 17,408 MLP neurons in each of the 64 layers, what each one writes (logit lens) and what
  activates it, with a browsable page.
- **Abliteration diff:** what the Heretic abliteration changed in the weights, compared with the base model.
- **Neuron edits.**
- **Looped depth:** layers 24-39 run several times, with anchor and LoopCD variants.
- **Refusal sweep.**

Results are in `experiments/neurons/results/`. A one-page
[architecture cheatsheet](docs/ARCHITECTURE_CHEATSHEET.md) covers the model's layout.

## Branches

All of the work above is merged into `main`. The feature branches (`feat/*`, `fix/*`, `exp/neuron-atlas`,
`integration/best`, `wip/box-snapshot-2026-11-04`) are kept for history.

---

# ANEMLL Forge (upstream): Qwen3.8 27B on M6


**A research project for inference of large dense language models on the M6 Apple Neural Engine.** ANEMLL Forge shares inference code, quantization and conversion workflows, experiments, and lessons about Core AI, Core ML, compiler behavior, and ANE architecture.

The first model is an independent ANEMLL adaptation of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, developed by the **Qwen Team / Alibaba Cloud**. The release runs a **Core AI target with a Swift bridge and the matching Core AI DFlash2 speculative drafter**. Both target and drafter are included in the model bundle. Core ML conversion code and research findings remain available for reproduction and learning.

**Release 0.2** replaces the quantized weights: every MLP matrix is a three-bit vector lookup table, the token mixers get online Hadamard rotations, and the weights are fitted by GPTQ and quantization-aware training (QAT) against the BF16 model. On the M6 ANE, KL-512 to BF16 falls from 0.184 to **0.052** and top-1 agreement rises from 86.0% to **91.9%**, at the previous packages' speed and with less compiled ANE memory. Details: [quantization](docs/QUANTIZATION.md#release-02-three-bit-mlp-and-token-mixer-rotations).

**Release 0.2.1** (19 October 2026, M6) runs the same release 0.2 weights with up to **192K context** (196,608 tokens), from [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K). Memory changes make it fit on a 32 GB Mac: an INT8 key and value cache (32.25 KiB per position, a third less than release 0.2's cache), drafters that use the target's output head (0.74 GB of Neural Engine memory instead of 1.60 GB, same speed), prefill rows chosen per context entry, and one cache allocated at a time as the context grows. See the [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md) and [how to run it](#long-context-release-021-m6).

**Release 0.3** (30 November 2026, M6) adds the harness-hub [Super Adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter), a LoRA trained with reinforcement learning inside the coding agents pi, Hermes Agent and OpenCode ([Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)), fused into release 0.2's fp16 low-rank correction factors (**Forge C1**; the 3-bit weights are unchanged), with a drafter re-distilled on the adapted model, and three ways to run it:

- **ANE only**, this branch, up to 96K: [anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1), no macOS security changes.
- **Hybrid ANE + GPU**, branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill): the same packages, with the GPU on the token mixers and the long-context attention.
- **Two-Mac TP2 ANE + GPU**, branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2): every layer split across two M6 Macs over Thunderbolt 4 RDMA, [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1); at 32K, prefill 1,027 tok/s and decode 79.6 tok/s against 513 and 43.8 on one Mac.

Release 0.3 is **M6 only** for now: its packages use the M6's FP8 attention and carry no M5 function set; M5 support for C1 is planned after this release. The hybrid and TP2 are research builds that lower macOS security (below). On held-out agent sessions C1's KL to BF16 + adapter is 0.360, against 0.625 for the exact adapter on the release weights; on generic chat it moves further from BF16 (KL-512 0.076 against 0.052). See the [release 0.3 notes](docs/RELEASE_NOTES_v0.3.md), [three ways to run it](#release-03-three-ways-to-run-it) and [how to run Forge C1](#release-03-the-super-adapter-forge-c1-m6-up-to-96k).

**Ternary-Bonsai-2.5-27B (Pure-ANE, M6 16 GB+)**, branch [`bonsai-2.5`](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5): Pure Apple Neural Engine (0 B GPU, stock macOS security) conversion created using Bonsai by **[Prism ML](https://prismml.com)** ([prism-ml/Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit), `2.15 bpw` body VQ + rank-32 LoRA + 3-bit DFlash2 speculative drafter). Published bundles: **[anemll/anemll-forge-bonsai-2.5-27B-64K](https://huggingface.co/anemll/anemll-forge-bonsai-2.5-27B-64K)** (`32K / 48K / 64K` from one `9.83 GiB` download; M6 16 GB+ verified at `--ctx 48K`, `+12.43 GiB` RAM delta) and **[anemll/anemll-forge-bonsai-2.5-27B-96K](https://huggingface.co/anemll/anemll-forge-bonsai-2.5-27B-96K)** (M6 24/32 GB+). Pure unmodified `xhigh` benchmarks (2,433 problems, zero `THINK_STOP`): MMLU-Redux **92.50%**, AIME 25+26 **91.67%**, GPQA Diamond **85.35%**, LiveCodeBench v6 **83.43%**. Article: [Ternary-to-VQ: Running Bonsai 2.5 27B on the Apple Neural Engine (M6)](https://github.com/Anemll/anemll-forge/blob/bonsai-2.5/docs/papers/Bonsai_on_a_Mac_mini_dark.html) ([rendered preview](https://htmlpreview.github.io/?https://github.com/Anemll/anemll-forge/blob/bonsai-2.5/docs/papers/Bonsai_on_a_Mac_mini_dark.html)). Clone with `git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git`.

The [quantization training guide](docs/QUANTIZATION_TRAINING.md) covers the included GPTQ, centroid fitting, QAT, corpus generation and export materialization code, with source provenance and reproduction limits.

**Paper:** [Three Bit MLP Vector Quantization in Apple Neural Engine (PDF)](docs/papers/anemll-forge-v02.pdf) — release 0.2 methods, diagrams, evaluations and references.

## Release 0.3: three ways to run it

| | Runs on | Code | macOS security changes |
|---|---|---|---|
| **ANE only** | one M6 | this branch (`main`) | none |
| **Hybrid ANE + GPU** | one M6 | branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill) | Reduced security: SIP filesystem protections off, one read grant on the ANE compile cache |
| **Two-Mac TP2, ANE + GPU** | two M6 Macs, one Thunderbolt 4 cable | branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2) | Reduced security: third-party kexts for RDMA over Thunderbolt 4, SIP kext signing and filesystem protections off, the same read grant |

**ANE only (this branch).** The model runs entirely on the Neural Engine with stock macOS security. Besides release 0.2 and the 192K packages of release 0.2.1, this branch now runs **Forge C1**, release 0.2 with the harness-hub super-adapter fused into its fp16 low-rank correction factors ([anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1); the adapter: [Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)). It reads that repository's Core AI packages directly, the same packages the hybrid runs. How to run it: [Forge C1](#release-03-the-super-adapter-forge-c1-m6-up-to-96k).

**Hybrid ANE + GPU (research branch).** The GPU takes over the token mixers (attention and DeltaNet) during prefill, while the Neural Engine runs the MLPs, and the attention over the KV history during decode; prefill is about twice the Neural Engine alone (590 to 660 tok/s at 2K to 16K against about 300). The GPU reads the Neural Engine's own compiled weights instead of holding a second copy, and those live in `/Library/Caches/com.apple.aned`, which System Integrity Protection guards. Once per Mac:

1. In recoveryOS (hold the power button until "Options" appears), Utilities > Terminal: `csrutil enable --without fs` (filesystem protections off, everything else on), then restart.
2. Grant your user read access to the compile cache:
   `sudo chmod -R +a "user:$(id -un) allow list,search,read,readattr,readextattr,readsecurity,file_inherit,directory_inherit" /Library/Caches/com.apple.aned`

This lowers the security of the whole Mac; use a dedicated research machine. Builds: [V8-96K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-V8-96K) and Forge C1 (`VARIANT=c1`); every step is in the branch's [DEPLOY.md](https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/hf/DEPLOY.md) and [why it needs these changes](https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/README.md#requirements-root-and-sip).

**Two-Mac TP2 (research branch).** Every layer is split across two M6 Macs, which exchange partial results over RDMA on a Thunderbolt 4 cable, each running the hybrid on its half. With Forge C1 at 32K context, prefill reaches 1,027 tok/s and decode 79.6 tok/s, against 513 and 43.8 tok/s for one Mac running the hybrid ([the article](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/docs/papers/tp2-two-mac/paper.md), model [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1)). Apple supports RDMA over Thunderbolt only on Thunderbolt 5 Macs ([TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)); on Thunderbolt 4 it needs side-loaded drivers from [Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler). On both Macs, in recoveryOS:

1. Utilities > Startup Security Utility: **Reduced Security**, and check "Allow user management of kernel extensions from identified developers".
2. Utilities > Terminal: `csrutil enable --without kext --without fs` (kext signing off for the RDMA drivers, filesystem protections off for the GPU's access to the Neural Engine's weights), then `rdma_ctl enable`. Restart without reopening Startup Security Utility.
3. Back in macOS: install the drivers with the fork's `rdma-setup.sh`, and grant the same compile-cache read access as for the hybrid.

Tested on macOS 27.3 build 26C5047e only: with the RDMA drivers loaded, Neural Engine calls hung on 27.2, 27.2.1 and a 27.3 beta. The workflow, launch and tests: [the branch README](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2).

## Hardware and software

- **M6 is the main development and performance target.** M5, M5 Pro, and M5 Max are also supported; expect roughly half the M6 throughput (about 2× slower) for comparable ANE workloads. This is approximate guidance, not a matched benchmark across every chip and context size. The release 0.2.1 long-context packages (192K) and release 0.3 (the Super Adapter, Forge C1) are M6 only for now; M5 support for C1 is planned after release 0.3.
- **macOS 27 with a compatible Xcode 27 / Core AI SDK.** The bridge was checked with Apple Swift 6.4. Older macOS/SDK versions without `CoreAI` cannot build this runtime.
- **Python 3.11** for inference; **Node.js 22.19 or newer** and npm for optional Pi coding sessions.
- **32 GB or more unified memory is recommended.** Start with 16K context. The paired bundle is approximately 16 GB; allow additional disk space for downloads and compilation caches (11–14 GB was observed for a cold target compilation).

The first start of a model on a given macOS build compiles every package for the ANE once (about 20 to 25 minutes for the full target on M6); later starts load from the cache in seconds. Startup prints `[ANE compile]` lines: how many packages still need compiling, an estimate, per-package progress with the time left, and build options that compile faster ([measured times and a sample readout](docs/SERVER.md#first-start-compile-time-and-readout)). Stopping is safe at any point (Ctrl-C, or `scripts/qwen38_server.sh stop`): finished packages stay cached and the next start resumes. To compile ahead without starting the server, run `python forge.py compile --build "$FORGE_BUNDLE/coreai"` with the same Python as the server (the cache is keyed by macOS build and Python: its bundle identifier, such as `org.python.python` for Homebrew's framework Python, else its executable name); add `--force` to drop that Python's cached specializations of the build and recompile every package. If a load crashes on a cached package, `forge.py compile` and `forge.py serve` purge that package and retry once. M5-family users should read the [cold-compilation issue and cache pre-warming workaround](docs/SESSION_LESSONS.md#release-preparation-diagnostic-m5m5-max-cold-compile-crash-bonded-vs-non-bonded-september-29) if the compiler reports a topological-sort failure. The runtime selects the ANE bonded compile mode by SoC generation: `1` on the M5 family (H17) and `2` on M6 and newer (H18+); pre-M5 chips are unsupported and fail before loading. An explicit `MPSGRAPH_ANE_BONDED_COMPILE_MODE` still overrides the policy, and startup and `/health` report the effective mode. See the [ANE compile mode policy](docs/ANE_COMPILE_MODE_POLICY.md). [Environment details](docs/ENVIRONMENT.md) distinguish prepared-bundle inference from the separate conversion toolchain.

## 1. Set up the inference environment

Install Python 3.11 and the compatible Xcode toolchain, then run:

```sh
git clone https://github.com/Anemll/anemll-forge.git
cd anemll-forge

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-inference.txt

python forge.py doctor
xcrun swiftc --version
bash coreai/swift_bridge/build.sh
```

The requirements file provides starting version pins for inference from prepared assets. Inference runs through the Core AI Swift bridge; the requirements also include `coreai-core` (Core AI's Python authoring package), which an M5 uses once to extract its function set from the M6/M5 packages ([below](#8-bit-attention-for-m6-and-m5-in-one-download-research-build)). Conversion and quantization have additional dependencies, including research patches described in [ENVIRONMENT.md](docs/ENVIRONMENT.md). An import check is not full-model or clean-environment validation; see [validation records](docs/VALIDATION.md).

## 2. Download the model and drafter

Start with release 0.3, the Super Adapter (Forge C1). The release 0.2 bundle below also runs on the M5 family and is the one steps 3 and 4 use as `FORGE_BUNDLE`.

### Release 0.3: the Super Adapter (Forge C1, M6, up to 96K)

Model files: **[anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main)**: [Core AI packages](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/coreai/m6-96k-dec8ts-c1), [DFlash2 drafter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/drafter/c1_jobB_gptq), and [tokenizer/config/embeddings](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/model).

Release 0.2's 3-bit weights, unchanged, with the harness-hub [Super Adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) fused into the fp16 low-rank correction factors (attention rank 64, MLP rank 32), and a drafter re-distilled on the adapted model. The same Core AI packages serve two runtimes: this branch runs them on the Neural Engine alone, and the research branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill) runs them as the Neural Engine + GPU hybrid ([release 0.3](#release-03-three-ways-to-run-it)). Each package holds two 4-layer chunks; `--ctx` keeps only the ANE-only entries up to the cap (none of the hybrid entries), so a 16K cap compiles in about 5 minutes. `forge.py download` fetches only what the ANE-only runtime needs (Core AI packages, drafter, tokenizer/config/embeddings, licence documents; not the hybrid's GPU tables and code) and checks every file against the repository's `release.json`. **M6 only for now:** the packages use the M6's FP8 attention and carry no M5 function set (the release 0.2 bundle below does); M5 support for C1 is planned after this release; on an M5, `forge.py compile` and the server stop with that message before compiling anything.

```sh
export FORGE_C1="$HOME/Models/anemll-forge-qwen3.8-27B-96K-C1"

python forge.py download \
  --repo anemll/anemll-forge-qwen3.8-27B-96K-C1 \
  --revision main --runtime coreai --output "$FORGE_C1"

python forge.py compile --ctx 16K --build "$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
  --draft "$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_C1/model" BUILD="$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
DRAFT="$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_C1/drafter/c1_jobB_gptq" \
CTX=16K bash scripts/qwen38_server.sh start
```

Measured on the M6 (30 Nov 2026, macOS 27.3, 32 GB): deriving the 16K copy 203 s, compiling it with the drafter 5 min 08 s, a cached start about 1 s; decode at the 8K entry 60.7 tok/s on a short code reply (7.0 tokens per verify) and 48.1 tok/s on step-by-step arithmetic. Accuracy on the generic KL-512 chat trace (8K entry, 40,023 positions, against BF16 Qwen3.8-27B without the adapter): mean KL 0.0761, top-1 agreement 90.3 %, against 0.0518 and 91.9 % for release 0.2. C1's training targeted agent sessions (on held-out ones its KL to BF16 + adapter is 0.360, against 0.625 for the exact adapter on the release), so it trades some distance on generic chat for its agent behaviour. On a second M6 with 24 GB, from the repository as downloaded: compile 4 min 09 s, KL-512 output arrays byte-identical to the first Mac's and the same replies token for token.

### Release 0.2 bundle (M6 and M5, up to 64K)

Model files: **[anemll/anemll-forge-qwen3.8-27B](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main)**: [Core AI target](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/coreai), [DFlash2 drafter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/drafter), and [tokenizer/config/embeddings](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/model).

**Model update (10 October 2026, release 0.2):** the published target packages use three-bit MLP weights and online token-mixer rotations fitted with GPTQ and QAT, with the faster ANE graph, transposed FP16 keys and INT8 values. The matching output head and DFlash2 package were also rebuilt; download the complete pair into a new directory. Both M6 and M5 function sets ship in the bundle. Prepared context entries are **8K, 16K, 32K, 48K and 64K**. The first start compiles the new packages once. The server startup line and `/health` report the loaded release, graph and cache format. The [4 October revision `1192a9c`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/1192a9c83d1b3e7ad76602ed6ec6d05e6852cad2) retains release 0.1 weights; the older [`cd7dfc6`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/cd7dfc605ccad091b961f7788939c30d01c3793e) has selectable FP16/V8 packages with the earlier graph.

Use the helper to download the complete matching pair and verify its file inventory:

```sh
export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B"

python forge.py download \
  --repo anemll/anemll-forge-qwen3.8-27B \
  --revision main --runtime coreai --output "$FORGE_BUNDLE"

python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --check-only
```

The helper resolves `main` to a Hub commit, downloads the target, drafter, tokenizer/config, embeddings, and license/provenance documents, and verifies hashes. Use a full Hub commit instead of `main` for reproducible runs. If access requires authentication, use `hf auth login` with your own account. Keep the bundle layout intact; original BF16 weights and Core ML model packages are unnecessary for this inference path. See the [download and bundle guide](docs/HUGGING_FACE.md).

When upgrading an existing download, choose a **new output directory**, for example `export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B-v8"`, before running the download and quick-test commands. The helper rejects an output directory containing a different release inventory. A runtime flag cannot add V8 inputs to an older FP16-only model package.

### Check an installed bundle for updates

```sh
python scripts/check_update_model.py --bundle "$FORGE_BUNDLE"
```

This fetches only the latest release inventory, compares model, tokenizer and matching drafter hashes, and reports whether model files or only release metadata changed. It prints a download command pinned to the checked Hub commit with a new output directory. It does not replace the installed model or restart the server. `--bundle` defaults to `FORGE_BUNDLE`, then `~/Models/anemll-forge-qwen3.8-27B`; `--repo` and `--revision` select another repository or release. Add `--json` for scripts: completed checks exit 0, and failed checks exit 1. This is an inventory comparison; use `forge.py quick-test --check-only` to verify local file integrity. After downloading, test the new bundle, stop the server, and switch `FORGE_BUNDLE` to the new directory before restarting.

### Long context (release 0.2.1, M6)

For contexts above 64K, use the 192K packages of release 0.2.1 (same weights, M6 only). They live in their own repository with their own layout, so download them with `hf` (installed with `huggingface_hub`) rather than `forge.py download`. Then compile for the context you need and start with the same `CTX`: `--ctx` compiles only the entries up to that cap, so a quick 16K test compiles in about 9 minutes instead of 2 h 11 min for all entries up to 192K.

```sh
export FORGE_192K="$HOME/Models/anemll-forge-qwen3.8-27B-192K"
hf download anemll/anemll-forge-qwen3.8-27B-192K \
  --local-dir "$FORGE_192K" --exclude "drafter/gu2a3/*"

# once per cap and macOS version (Ctrl-C keeps finished packages; rerun to resume)
python forge.py compile --ctx 16K --build "$FORGE_192K/coreai/m6-192k" \
  --draft "$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_192K/model" BUILD="$FORGE_192K/coreai/m6-192k" \
DRAFT="$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_192K/drafter/all3" \
CTX=16K bash scripts/qwen38_server.sh start
```

For longer contexts, use `--ctx 64K`, `96K`, `128K` or `192K` with the same `CTX`; 128K is the comfortable maximum on a 32 GB Mac. Each cap is a one-time compile and about 10 GB more disk in `~/.anemll-forge/builds/`; without a capped build for its `CTX`, the server uses the full download and compiles every entry on its first start. Start the server with the same Python that compiled (the compile cache is per Python executable). Up to 64K, the release 0.2 bundle above is faster and also runs on the M5 family. Why per-context builds, memory, speed per context and drafter choice: [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md).

## 3. Run a quick inference test

Before starting a persistent server, test the target/drafter pair:

```sh
python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --ctx 16384 \
  --prompt "The capital of France is" --tokens 16 \
  --report "$HOME/forge-smoke-report.json"
```

This loads both models and exercises speculative propose/verify/accept generation. The integrity-only check above does not run inference. A successful short smoke test checks basic execution; it does not establish sustained throughput or model quality.

## 4. Start the server and test the API

```sh
python forge.py serve --runtime coreai \
  --model "$FORGE_BUNDLE/model" --build "$FORGE_BUNDLE/coreai" \
  --ctx 16384 --host 127.0.0.1 --port 8765
```

The server discovers the matching sibling `drafter/` and enables DFlash2 by default. `--build` names the build directory; it does not rebuild anything. To force a fresh ANE compile of every target and drafter package (for example after changing the compile mode, or when a cached package misbehaves), recompile first, then start the server as above:

```sh
python forge.py compile --build "$FORGE_BUNDLE/coreai" --force
```

Wait for the serving message, then test from another terminal:

```sh
curl --fail http://127.0.0.1:8765/health
curl --fail http://127.0.0.1:8765/v1/models
curl --fail http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b-ane","messages":[{"role":"user","content":"Explain vector quantization in one sentence."}],"max_tokens":64,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

Main startup options ([all options, defaults and request fields](docs/SERVER.md)):

| Option | `forge.py serve` | Wrapper variable | Default |
| --- | --- | --- | --- |
| Context cap (an entry in the build's manifest) | `--ctx` | `CTX` | `16384` |
| KV cache format | `--kv-cache-dtype` | `KV_CACHE_DTYPE` | `auto` (the build's default) |
| Speculative drafter | `--draft PATH`, or `--plain` to disable | `DRAFT` | the bundle's `drafter/` |
| Listen address and port | `--host`, `--port` | `BIND_HOST`, `PORT` | `127.0.0.1`, `8765` |
| Thinking for Pi's compaction (context-summary) requests | `--summary-think` keeps the client's setting | `SUMMARY_THINK=1` | off ([why](#pi-compaction-runs-without-thinking)) |

Requests choose their generation settings. Defaults: thinking off (`chat_template_kwargs.enable_thinking`); temperature 0.7, top_p 0.8, top_k 20 without thinking and 1.0, 0.95, 20 with it, following the Qwen3.8 model card; `max_tokens` 4096; `presence_penalty` 0. Speculative decoding keeps the target's sampling distribution. The card's `presence_penalty` 1.5 for non-thinking chat penalizes every repeated token and is usually unhelpful for code ([DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)). Server-wide defaults such as `--think`, `--max-tokens` and `--presence` are flags of `scripts/qwen38_server.py`, not of `forge.py serve`; see [changing a server-wide default](docs/SERVER.md#changing-a-server-wide-default).

The API supports chat completions, streaming, and tool calls. It has no authentication and defaults to loopback. Use one inference client at a time; run the standalone smoke test before the server, rather than concurrently with it. Stop with Ctrl-C. `--plain` is a slower target-only diagnostic; it is not the recommended coding-session configuration.

`--ctx` limits the available fixed-shape context ladder. The runtime selects larger prepared ANE entries as needed, resizes and copies the cached KV prefix, and preserves recurrent state. See [speculative decoding and context expansion](docs/SPECULATIVE_DECODING.md#how-ane-context-expansion-is-implemented) for capacity, memory, and compilation costs.

### Optional wrapper and larger contexts

`scripts/qwen38_server.sh` wraps the same `forge.py serve` command with `start`, `stop`, `restart`, `status`, `check`, and `log` subcommands. Before loading models or stopping a server for restart, it validates the checkpoint, context, and target/drafter pairing and checks that the Swift bridge library exists, can load, and has the expected ABI. If the bridge check fails, run `bash coreai/swift_bridge/build.sh` from this checkout. The release server requires the Swift bridge for the target and drafter.

The wrapper reads `FORGE_BUNDLE` (default `~/Models/anemll-forge-qwen3.8-27B`), `MODEL`/`BUILD`, `CTX` (a number or a size such as `16K`, `64K` or, with the release 0.2.1 packages, `128K`), `KV_CACHE_DTYPE`, `PORT`, `BIND_HOST`, `DRAFT`/`DRAFTER`, `PY`, `LOG`/`PIDFILE`, `PI_SYNC`/`PI_DIR` and `START_WAIT_S` from the environment ([defaults](docs/SERVER.md#startup-options)):

```sh
scripts/qwen38_server.sh start              # CTX defaults to 16384
CTX=64K scripts/qwen38_server.sh restart    # grow the ladder up to the 64K entry
scripts/qwen38_server.sh status             # pid + /health
scripts/qwen38_server.sh log                # follow the server log
```

Startup prints the loaded graph (`target graph: GDN_FAST=… ATT_BLOCK=… | build <path>`) and the KV format, then reports completed target chunks and elapsed time. On a first start it also shows every `[ANE compile]` line: packages still to compile, the estimate, per-package progress and time left, and options that compile faster. The wrapper keeps watching until the server is serving (`START_WAIT_S`, default 7200 seconds). Ctrl-C only stops watching: the server keeps starting in the background, already compiled packages stay cached, and a later `start` resumes the compile. Use `status` and `log` to check readiness, then sync the Pi profile with the command below if needed. `python forge.py compile --build "$BUILD"` compiles a build without starting the server; add `--force` to recompile every package.

The wrapper manages only verified processes recorded in its PID file and their matching server children. Separate instances need distinct ports and `ANEMLL_FORGE_STATE` directories (or `PIDFILE`/`LOG` paths). Stop a foreground `forge.py serve` session with Ctrl-C. `restart` keeps the previous log as `<log>.prev`.

The prepared manifest advertises 8K–64K entries; the largest usable capacity is 65,472 rows. A 64K session used roughly 25 GB for the target plus drafter in the recorded M6 experiments; validate memory on your setup and run the smoke test before starting a persistent server.

### INT8 V cache and FP16 fallback

The Core AI server supports **FP16 K with INT8 V** through `--kv-cache-dtype v8`, or `KV_CACHE_DTYPE=v8` in the wrapper. This requires target packages exported with V8 inputs and token/head scales; older FP16-only bundles cannot be switched by a runtime flag. `auto` (default) reads the selected build's manifest, while explicit `fp16` or `v8` rejects a mismatched build before loading or stopping a server. `/health` reports the active cache format. V8 remains a research option with bounded quality validation.

A plain conversion from this branch now produces V8-only packages (`_kvv8`). A `--kv-cache-dtype both` conversion contains both formats in shared-weight packages and defaults to V8; it compiles about 1.5 times longer on first start. The server's `auto` mode follows the manifest's declared default, so no precision override is needed for a new V8-default build. Select `fp16` or `v8` explicitly at startup using the same `BUILD` path; conversion can retain an FP16 default with `--kv-cache-default fp16`. Existing FP16-only bundles remain compatible. Changing formats requires a restart with an empty cache; existing prompt values are never reinterpreted in a different format.

```sh
# With the updated selectable bundle, auto uses its V8 default.
CTX=64K scripts/qwen38_server.sh restart
curl --fail http://127.0.0.1:8765/health  # kv_cache_dtype should be "v8"

# Select the FP16-cache baseline from the same bundle.
KV_CACHE_DTYPE=fp16 CTX=64K scripts/qwen38_server.sh restart
```

For a separately converted target, set `BUILD="$V8_BUILD"` and `DRAFT="$FORGE_BUNDLE/drafter/dflash2_lut4_gptq.aimodel"`. The matching tokenizer/model assets and drafter are still required.

Prefill, decode and DFlash2 verification emit FP16 new rows. The host compresses only committed V rows; keys stay FP16. Growth copies V codes and their scales together, and restore uses the same position masks and recurrent-state snapshots. Paired full-server prefill and three-repeat decode measurements completed at 8K, 16K, 32K, 48K and 64K on M6. On one synthetic workload, observed decode throughput changes ranged from −3.1% at 8K to +23.9% at 64K, including speculative acceptance differences. Compiled-model KL-512 was nearly unchanged on a short 64-sequence trace; long-context quality remains unmeasured. See [V8 conversion, measured throughput and validation](docs/KV_CACHE_V8.md).

### Faster ANE graph (conversion default)

Two exact graph changes make the target faster on the M6 ANE without changing weights, cache formats or the runtime. `GDN_FAST=1` rewrites the Gated DeltaNet core: a closed-form triangular solve for the chunkwise delta rule's UT transform (background: [DeltaNet Explained, Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)), a native depthwise conv1d and one fewer state matmul per prefill sub-chunk. `ATT_BLOCK=2048` / `ATT_BLOCK_PREFILL=4096` compute attention over the KV history in narrower tiles. Both are the converter defaults, together with a V8-only cache, and the published packages use them since revision `1192a9c`; `GDN_FAST=0 ATT_BLOCK=16384` rebuilds the release graph.

Measured on M6 against the release graph (complete target and head, V8 cache):

| Context entry | Verify call | 64-row prefill call |
| --- | --- | --- |
| 8K | 113.1 → 91.5 ms (−19%) | 284.5 → 202.8 ms (−29%) |
| 32K | 144.8 → 108.1 ms (−25%) | 412.6 → 285.1 ms (−31%) |
| 64K | 190.3 → 131.5 ms (−31%) | 603.4 → 394.1 ms (−35%) |

With DFlash2, server cold prefill was 26 to 41% faster and decode 21 to 25% faster at 32K to 64K on a synthetic coding workload (measured on a two-format build with the same changes; the default build's per-call times are lower still). Compiled KL-512 against BF16 is unchanged (mean 0.18427 → 0.18417), and a 64K long-context check matches the release graph (perplexity 5.0686 → 5.0673). The first start compiles in about 23 minutes, like the release graph. Check what a server loaded with its startup line or `curl -s localhost:8765/health` (`target_graph`). Details, method and limits: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md). An 8-row verifier remains the fastest end to end ([verifier block length](docs/verifier_len.md)).

### 8-bit attention for M6 and M5 in one download (research build)

The published packages run most of the attention in 8-bit. **C2T** (M6) computes the
scores in INT8 and the softmax probabilities, softmax sum and PV probabilities in FP8 (attention activations at run time; the model
weights are the same in every build), and stores the key cache transposed
(head dimension x token) so the ANE no longer transposes every key tile before QK. Its conversion settings are
`ATT_INT8MM=s8,s8b,sm8,pvf8`, `ATT_S8_UNIT=ATT_S8B_UNIT=0.25` and `KV_KEYS_T=1`; quality matches the V8 build
(KL-512 against BF16 0.1838 against 0.1842; 64K perplexity 5.0685 against 5.0673). Whole server on M6 against
[Splash](https://github.com/incoai/splash) on the GPU (UD-IQ3_XXS GGUF), same benchmark, whole-machine power:

| Context | Prefill tok/s, C2T / Splash | Decode tok/s, C2T / Splash | Energy per prompt token | Energy per generated token |
| --- | --- | --- | --- | --- |
| 8K | 306 / 311 | 60.8 / 54.2 | 31% less | 47% less |
| 32K | 275 / 272 | 54.5 / 52.0 | 29% less | 42% less |
| 64K | 237 / 231 | 47.9 / 48.7 | 33% less | 41% less |

These runs used the first release's weights, and Splash's model file was closer to BF16 on the same KL-512 (0.163 against 0.184).
Release 0.2's weights reverse that (0.052 against 0.163) at prefill within 2 to 3% of these numbers. Details: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md).

**M5.** The M5 ANE compiler does not support FP8: C2T's attention fails to compile there and Core AI runs the chunk
on the GPU at about 2 s per call. The M5 instead runs C2T with FP16 in place of FP8 (INT8 scores and transposed keys
kept), which compiles for the ANE and is faster than today's V8 on an M5 Max (prefill +1.2% at 8K to +7.4% at 64K,
decode +3.7 to +8.2%). Both function sets ship in **one package**: exporting with `ATT_INT8MM_M5=s8,s8b` adds an M5
copy of every entry that shares the weights, so the download does not grow. Core AI compiles a package as a whole and
an FP8 function would fail the whole M5 compile, so on first start an M5 derives its own build once: every chunk with
only its M5 functions, written to `$ANEMLL_FORGE_STATE/builds/` (the download is not modified; about 20 s for the
16 chunks on an M5 Max, and one more copy of the chunks, about 10 GB, on disk), then compiled as usual. Deriving needs
the Core AI authoring package `coreai-core`, included in `requirements-inference.txt`. The M6 uses the package as it is. The startup
line names the attention the loaded build uses, for example
`8-bit attention: INT8 scores (step 1/4), FP8 softmax (...), FP8 PV probabilities` on M6 and `INT8 scores (step 1/4)` on M5.

### Pi compaction runs without thinking

When a Pi session nears its context limit, Pi sends a separate request that summarizes the conversation, with the
session's thinking level. With thinking on, the model first reasons for thousands of tokens (about 5,900 in one
recorded session: 3.5 minutes on M6) before it writes the summary, and the summary request discards the server's
cached prompt, so the session waits for a cold prefill plus the reasoning. The server now recognizes these requests by
Pi's fixed summarizer system prompt and runs them **without thinking**, with the non-thinking sampling defaults. On
Pi's own request for a 27.9K-token session (M6, C2): 260 s with thinking against 181 s without, both summaries with
Pi's full section layout. Without thinking the model tends to keep more detail: in one long session the updated
summary ran to 14.7K tokens (422 s), so the next compaction comes sooner. The log shows
`thinking off (context-summary request; --summary-think keeps thinking)` for each such request; `--summary-think`
(wrapper: `SUMMARY_THINK=1`) restores the client's setting.

### OpenTelemetry tracing

The server can emit OpenTelemetry traces for each completed chat request to a Remi/OTLP backend. Set
`OTEL_EXPORTER_OTLP_ENDPOINT` to the collector's base URL (for example `http://127.0.0.1:4318`); spans are POSTed
to `{endpoint}/v1/traces`. Without this variable the exporter is a complete no-op.

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset (no tracing) | Collector base URL; spans go to `{endpoint}/v1/traces` |
| `OTEL_EXPORTER_OTLP_HEADERS` | none | Comma-separated `k=v` headers sent with each export (for example `x-api-key=...`) |
| `OTEL_SERVICE_NAME` | `forge-qwen` | Resource `service.name` on every span |
| `OTEL_RECORD_CONTENT` | unset | Set to `1` to include prompt and completion text (`gen_ai.prompt`, `gen_ai.completion`) in spans |

Each completed `/v1/chat/completions` request emits one CLIENT span named `chat qwen38-27b-ane` with attributes
`gen_ai.system=anemll`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`,
`gen_ai.usage.cache_read_input_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.server.tokens_per_second`,
and `gen_ai.speculative_decoding.acceptance_rate` (when speculative decoding is active). The conversation ID is the
request header `X-Session-Id` when present, otherwise a short stable hash of the first system and user messages.
The exporter uses a bounded queue and a background daemon thread; it drops spans when the queue is full and never
blocks or raises into request handling.

## 5. Apply the Pi configuration patches

The supplied Pi changes configure the local provider, Qwen thinking/tool replay, sampling, and 16K context compaction. **Pi 0.87.1 already supports these settings; no Pi source-code patch is required for this version.** Install that version into a dedicated directory:

```sh
export FORGE_PI_ROOT="$HOME/.local/share/anemll-forge/pi"
npm install --prefix "$FORGE_PI_ROOT" @earendil-works/pi-coding-agent@0.87.1
export PATH="$FORGE_PI_ROOT/node_modules/.bin:$PATH"
export PI_MODULES="$FORGE_PI_ROOT/node_modules"

node examples/pi/validate_pi.mjs
```

Apply the supplied configuration to a new profile. `mkdir` intentionally fails if that profile already exists; choose a new directory or merge changes into an existing profile yourself:

```sh
export PI_CODING_AGENT_DIR="$HOME/.pi-forge"
mkdir "$PI_CODING_AGENT_DIR"
cp examples/pi/models.json examples/pi/settings.json "$PI_CODING_AGENT_DIR/"
export PI_LIVE_THROUGHPUT_DIR="$PI_CODING_AGENT_DIR"

pi --offline --list-models qwen38
```

If the server runs with a larger `--ctx`, update the declared window and compaction point so Pi sends at most what fits. `scripts/qwen38_pi_config.py` edits only the `ane-qwen38/qwen38-27b-ane` entry of a profile (backing up the previous files as `*.prev-qwen38`):

```sh
python scripts/qwen38_pi_config.py --ctx 65536 --pi-dir "$PI_CODING_AGENT_DIR" --build coreai
```

`--pi-dir` defaults to `~/.pi/agent`. The helper accepts the prepared 8K/16K/24K/32K/48K/64K windows, validates both profile files before writing, preserves unrelated settings, and uses atomic file replacements with backups and rollback on write failure. It sets `contextWindow`, `maxTokens` (`clamp(ctx/4, 2048, 16384)`) and the per-model compaction override (`reserveTokens`, `keepRecentTokens`). Reopen `/model` in Pi to reload models.json, and restart Pi after changing compaction settings. `scripts/qwen38_server.sh` runs this sync after startup reaches the serving message unless `PI_SYNC=0`.

With the server running, enter the project you want Pi to edit and start a fresh session:

```sh
cd /path/to/your/coding-project
pi --offline --provider ane-qwen38 --model qwen38-27b-ane --thinking off
```

Start with a small edit and check its diff/tests. The profile declares **16,384 total context tokens and up to 4,096 output tokens**; instructions, tools, retained reasoning, and output share that context. Use low thinking when needed. See [Pi setup, thinking budgets, and compaction](docs/PI_CODING.md), including the optional live throughput extension. `--offline` disables Pi startup network operations, not requests to the local server or network access by coding tools.

For Droid, see the [ANE Qwen reasoning configuration example](docs/DROID_CODING.md). Its fixed High preset targets a 64K server and must be merged with existing Droid settings.

## Rebuild the Core AI packages from the quantized weights

The quantized export behind the published packages is on Hugging Face: **[anemll/anemll-quantized-qwen3.8-27b-for-CoreAI](https://huggingface.co/anemll/anemll-quantized-qwen3.8-27b-for-CoreAI)** (18 GB). It holds the quantized `mix25in_mixr_lr64mix` layers and LM head and the quantized DFlash2 drafter, plus the small BF16 tensors, configuration and tokenizer the converter also reads, so a rebuild of the target and the drafter needs neither original checkpoint (52 GB and 3.6 GB). The drafter derives from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2); that repository's card credits it and its upstream donors. Its [EXPORT.md](release/huggingface-export/EXPORT.md) gives the conversion environment (`requirements-conversion.txt`), the export command for the published packages and variants, and a check that the converter receives the published weights exactly (`scripts/qwen38_weights_digest.py`, `--drafter` for the drafter). `scripts/qwen38_small_checkpoint.py` extracts those small tensors from an original checkpoint.

## Research, evaluation, and limitations

The repository includes mixed-bit GPTQ, scalar/vector LUT quantization, per-channel scaling, online rotations, low-rank corrections, calibration and KL evaluation, Core ML/Core AI conversion, and the speculative runtime. It also preserves failed experiments and compiler/ANE findings from the original research, with source provenance recorded in [docs/provenance.json](docs/provenance.json).

KL divergence is the current distributional-fidelity evaluation; it does not establish coding or reasoning capability. An [M6 NIAH retrieval pilot](docs/research/NIAH_PILOT_2026-10-03.md) passed exact match at four paired FP16-KV/V8 placements, but has one trial per case and is not an official RULER score. M6 full-server prefill and decode measurements for the V8 option are recorded in the [KV-cache quantization research report](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md), and those for the faster graph in the [M6 compute acceleration report](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md), including context sizes, sampling, acceptance, timing boundaries and validation limits. Historical measurements are labeled separately from downloaded-release validation. Treat this as research software and review the documented numerical, placement, compilation, and memory limitations.

- [Quantization overview and implementation](docs/QUANTIZATION.md)
- [Quantization → conversion → inference workflows](docs/WORKFLOW.md)
- [DFlash2 integration and correctness](docs/SPECULATIVE_DECODING.md)
- [V8 cache setup and conversion](docs/KV_CACHE_V8.md) and [KV-cache quantization research trace](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md)
- [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md) (faster DeltaNet and attention graph, compile cost), [verifier block length](docs/verifier_len.md) and the [DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)
- [ANE HWX and MLIR analysis](docs/ANE_HWX_MLIR_ANALYSIS.md): reading the compiled ANE program, 8-bit (INT8 / FP8) fusion rules, validating quantized or fused graphs
- [Techniques and limitations](docs/TECHNIQUES.md)
- [Session lessons and troubleshooting](docs/SESSION_LESSONS.md)
- [Quality benchmark plan](docs/BENCHMARK_PLAN.md)
- [Serving-session performance analysis](docs/PERFORMANCE_SESSION.md)
- [Experiment guide](docs/EXPERIMENTS.md) and [M3U pipeline archive](pipelines/m3u/README.md)
- [Release checklist](docs/RELEASE.md) and [validation records](docs/VALIDATION.md)

## Contributing

Bug reports, documentation improvements, reproducible experiments, and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, validation, benchmark reporting, and handling sensitive trace data.

## License and attribution

Independently authored ANEMLL Forge code and documentation are licensed under **[MIT](LICENSE)**. Third-party code and assets retain their applicable upstream licenses and notices.

The **Qwen-derived model artifacts follow Alibaba Cloud / Qwen's upstream Apache 2.0 license and redistribution requirements**; they are not relicensed under MIT. The bundle preserves the [Qwen license](release/huggingface/LICENSE), [attribution notice](release/huggingface/NOTICE), and [modification record](release/huggingface/MODIFICATIONS.md). The DFlash2 drafter carries its own upstream license and notices. Read [model attribution and redistribution requirements](docs/ATTRIBUTION.md). This is an independent ANEMLL project; no endorsement by Qwen, Alibaba Cloud, the drafter authors, or Apple is claimed.

# ANEMLL Forge (upstream): Qwen4 35B

**Anemll Forge** (`v0.2.6`) — Qwen4-35B-A3B Local Multimodal Chat, Agent & OpenAI Server for iPhone, iPad, Vision Pro & Mac

![Anemll Forge v0.2.6: 56.4B Qwen4-35B-A3B on Apple Silicon — CoreAI ANE + Metal 4 NAX GPU + CPU Accelerate + NVMe SSD](docs/images/anemll_forge_v013_hero.jpg)

> **Status: `v0.2.6` (branch `qwen4-35B`, GitHub source release).**
> Run **Qwen4-35B-A3B** (56.4B total parameters: 35.9B sparse MoE + 20.5B Engram PLE + optional native CoreAI ANE INT8 Vision Adapter) **100% locally** on **iPhone (A17 Pro / A19 Pro / A20 Pro)**, **iPad Pro (M1 / M2 / M4 / M5)**, **Apple Vision Pro (M2)**, and **Apple Silicon Mac (`M1 / M1 Pro / M1 Max / M1 Ultra`, `M2 / M2 Pro / M2 Max / M2 Ultra`, `MacBook Neo / A18 Pro 8 GB`, `M3 Ultra`, `M4 Pro`, `M5`, `M5 Max`, `M6`)** across **Universal CoreAI ANE (`.aimodel`)**, **Metal 4 NAX / Metal GPU**, **CPU Accelerate (SME2)**, and **8-lane NVMe SSD streaming or 32+ GB Resident MoE** — with an on-device **Local Agent Mode** (including visual browser & HTML inspection) and built-in **OpenAI-Compatible Server Mode** for coding agents like **`pi`**.
>
> **Public TestFlight (iOS & macOS — Live Now):** https://testflight.apple.com/join/ThyEupev — install directly on supported iPhones/iPads (**iOS 27.0+**) or Apple Silicon Macs (**macOS 27.0+**) without Xcode, or build the iOS (`AnemllForge`) / macOS (`AnemllForgeMac`) apps from source below. *(For the earlier Qwen3.8-27B macOS / M6 dense work, see [`main`](https://github.com/Anemll/anemll-forge/tree/main).)*

| Fast On-Device Decode (`50–65 tok/s`) | 4K Prefill in Parallel (`791 tok/s` A20 / `456 tok/s` A19) |
| :---: | :---: |
| ![Qwen4-35B-A3B Fast On-Device Decode Overview](docs/images/qwen4_decode_simple.jpg) | ![4K Prefill Three Engines in Parallel Overview](docs/images/qwen4_prefill_simple.jpg) |

---

## What's New in `v0.2.6`

> Full release notes: [`docs/RELEASE_NOTES_v0.2.6.md`](docs/RELEASE_NOTES_v0.2.6.md) · v0.2.6 A/B verification pack: [`research/qwen4/v026_ab/README.md`](research/qwen4/v026_ab/README.md) · Third-party notices: [`V026_THIRD_PARTY_NOTICES.md`](research/qwen4/m6_ane/V026_THIRD_PARTY_NOTICES.md)

- **Multi-Precision GSQ-RCO Support & Curated macOS Weights Picker:**
  - Extended the 2-stage 1-bit shortlist LM head (`head1b`) to **`Q6_K`** and added native **`IQ4_XS`**, **`Q3_K`**, and **`Q2_K`** MoE Metal kernels (plus `Q4_K`/`IQ4_XS`/`Q3_K`/`Q2_K` INT8 NAX prefill) so higher-precision **ISTA-DASLab GSQ-RCO** builds run natively with zero LM-head fallback.
  - Added a one-click **Model Precision (GSQ-RCO)** picker in the macOS Weights sheet (**Compact `IQ2_S` 13.39 GB**, **Balanced `IQ3_XXS` 15.54 GB · 100.2% BF16**, and **4-bit `Q4_K_S` 20.92 GB · 100.6% BF16 · `Q8_0` dense**) that reuses your existing Engram PLE, MTP5, `small_weights.bin`, and CoreAI ANE bundles with **zero ANE recompilation**, plus `Q4H_MODEL_GGUF` custom target GGUF support (`#47`, `@mnott`).
- **Verified `v0.2.6` Metal 4 Decode & Prefill Gains (`#24`, `@Li-Lee`):**
  - Promoted the 8 byte-exact **`decode_opt`** switches (`Q4H_DEC_SHEXP_FOLD=2`, `T=5..8` MMA only) to default ON on resident **M5 Max** and **M5 Ultra** (**`+5.4%` to `+8.0%`** across all 5 prompts on 80-core M5 Ultra, byte-exact) and promoted **`Q4H_PF_ROUTER_FAST=2` + `Q4H_PF_GDN_FAST=1`** (`192/192` exact logits, `+0.4–0.9%`) to M5 Ultra. Kept `exact4` M6-only, and kept `Q4H_WIDE_SPREAD`, `Q4H_PF_LAST_TRIM`, and `Q4H_CONTEXT_COPY` (`SHORT_MATCH=0`) opt-in.
- **OpenAI Server Mode, Agentic Coding Reliability & Stability Fixes:**
  - Integrated community PRs **`#44`** (native Qwen4 chat template, `tool_choice: "none"`, and cut-off tool-call guard) and **`#46`** (opt-in `temperature` / `top_p` / `top_k` / `seed` sampling) from **Matthias Nott (`@mnott`)**.
  - Added **vision-aware server KV prefix caching** (`SHA-256` image spans + 8-entry encoded-image LRU) and **in-`<think>` loop recovery** across both Server Mode and Chat/Agent Mode.
  - Added dynamic macOS resident/KV/SLRU budget sizing, fast sequential `4 MiB pread` dense warm-up for non-APFS external SSDs, real `/health` memory telemetry, and 3 Xcode Organizer crash fixes (exit static-dtor race, server actor reentrancy/route OOB, read-past-EOF).

---

## Previous Highlights (`v0.2.5`)

> Full release notes: [`docs/RELEASE_NOTES_v0.2.5.md`](docs/RELEASE_NOTES_v0.2.5.md) · Technical optimization study: [`research/qwen4/V025_OPTIMIZATIONS.md`](research/qwen4/V025_OPTIMIZATIONS.md) · [`docs/TECHNIQUES.md`](docs/TECHNIQUES.md)

- **GPU-Chained Speculative Decode (`Q4H_GPU_CHAIN=1`), Fused GDN Decode (`Q4H_GDN_CONV_FUSE=1`) & Resident Wide-GPU Tuning:**
  - **GPU-Chained Verify → Accept → Rollback/Catch-Up → Draft (`Q4H_GPU_CHAIN=1`):** Chains verify, token acceptance, rollback/catch-up, and MTP drafting on GPU for contexts `< 6,144` tokens (automatically falling back to unchained sparse draft attention at `>= 6,144`). Enabled by default on tested resident Macs (**M1, M3, M4, M5, M6**); **M2** stays off by default until validated (opt-in via `Q4H_GPU_CHAIN=1`).
  - **Batch 2A Fused GDN Conv1D + SiLU + Decode Recurrence (`Q4H_GDN_CONV_FUSE=1`):** Eliminates 30 per-layer GPU barriers per decode verify cycle.
  - **Apple M4 Sparse QSA + `m3u_opt` Prefill & `< 36 GB` Residency Guard:** Enabled top-512 block-4 sparse QSA (`Q4H_M3U_QSA_SPARSE`), dequant-once MPS FP16 dense prefill, pipelined-12 GDN, and fused split MoE prefill on **Apple M4** (`!has_nax`), and gated the `13.3 GiB` persistent `MTLResidencySet` (`Q4H_M3U_RESIDENCY`) to `>= 36 GB` Macs so `24–32 GB` Macs avoid wired-RAM decode thrashing.
  - **Ultra/Max/M1 Profile-Driven Tuning:** `8K` resident prefill chunks (safe memory fallback), `512`-TG pipelined-12 GDN prefill and `256`-TG decode GDN, wide-GPU MTP gate, M6 per-format dense layout on M5 Max (`Q4H_M6_LAYOUT=1`), `Q4H_HC_VROW` capped at `T<=2` on wide NAX GPUs, `NSG=8` & `1.4/2.8` margins on NAX Ultra, `1.2/2.8` margins on resident M1 Max, and App Nap disabled during CLI runs.
- **Measured Multi-Mac Verification (`thermal=nominal`, bit-exact unless noted):**
  - **Apple M5 Ultra (`h17d`, 80-core NAX, 256 GB, `#24` `@Li-Lee`, `#31` `@hetdev`, `#25` `@charlesbine`):**
    - *End-to-end `v0.2.4` (`2c26b0b`) → `v0.2.5` (`491b49c`/`13ecf62`, `#24`):* `c11` FP16 decode **`278.0 → 320.6 tok/s` (`+15.3%`, `-21.5%` cycle time `11.50 → 9.03 ms`)**, `prose` FP16 decode **`237.4 → 280.1 tok/s` (`+18.0%`, `-21.9%` cycle time `11.40 → 8.90 ms`)**, `tetris` FP16 decode **`479.4 → 491.2 tok/s` (`+2.5%`, `-11.9%` cycle time)**; `64K` prefill **`8,611 → 9,883 tok/s` (`+14.8%`, FP16 `I8=7`) / `8,935 → 10,009 tok/s` (`+12.0%`, FP16 `I8=15`) / `9,279 → 10,364 tok/s` (`+11.7%`, KV8 `I8=15`)**; standalone `32K` prefill **`10,081–10,197 tok/s` (FP16) / `10,460–10,594 tok/s` (KV8)** (`4/4 PASSKEY PASS`, post-32K decode up to **`394.1 tok/s`**); crossing-`6,144` **5/5 bit-exact PASS** on both FP16 & KV8; `--powermetrics` confirmed GPU clock stays pinned at peak **`1,620 MHz`** during decode. Independently on `#31`, `c11` FP16 MTP7 rose **`268.3 → 321.8 tok/s` (`+19.9%`)**.
    - *Isolated per-switch contributions inside `v0.2.5` (`#24`, `491b49c`, 3 alternating rounds):* `Q4H_MTP_EARLY` (`chain=0`, new for Ultra in `0.2.5`) **`+12.04%` `c11` / `+14.09%` `prose`**, `Q4H_GDN_CONV_FUSE` **`+1.09%` / `+1.13%`**, `Q4H_GPU_CHAIN` **`+1.68%` `tetris`** (`c11` hash differs deterministically), and existing `Q4H_RESIDENT_CONC` **`+9.06%` / `+9.34%`** (`-0.75..1.05 ms` at every verify row count `T=2..8`).
  - **Apple M4 Pro (`h16s`, 16-core Apple9, 24 GB, Mode 1):** Enabling `m3u_opt` + sparse QSA + `< 36 GB` residency guard jumped `18K` FP16 prefill **`241.7 → 549.9–727.0 tok/s` (`2.3–3.0×`)**, `18K` KV8 prefill **`305.1 → 733.7–751.0 tok/s` (`2.4–2.5×`)**, post-18K Turn-1 decode **`23.3 → 89.1 tok/s` (FP16) / `21.4 → 106.2–119.9 tok/s` (KV8, up to `5.6×`)**, and Turn-2 follow-up decode **`42.6 → 60.6–130.8 tok/s` (FP16) / `76.1 → 117.7–137.5 tok/s` (KV8)** with `4/4 PASSKEY PASS`, `draft_index` active, and bit-for-bit identical correctness hashes to M3 Ultra.
  - **Apple M3 Ultra (`h15d`, 60-core Apple9, 96 GB):** Verified `4/4 PASSKEY PASS` on `18K` two-turn, bit-exact crossing-`6,144` on KV8 (FP16 repeats deterministic, `chain=1 != chain=0` under review), and flat `~1,000 tok/s` `4K → 64K` prefill even in Low Power Mode (`8/8 PASSKEY PASS`).
  - **Apple M5 (`h17g`, 10-core NAX, 32 GB, Mode 1, `LPM=0`):** Isolated `Q4H_RESIDENT_CONC=1` vs `0` **`+6.20%` (`c11`, `88.4 → 93.9 tok/s`) / `+9.33%` (`prose`, `83.9 → 91.7 tok/s`)**; isolated `Q4H_GPU_CHAIN=1` vs `0` **`+5.74%` (`c11`, `93.8 → 99.2 tok/s`) / `+9.07%` (`tetris`, `132.8 → 144.9 tok/s`)**; crossing-`6,144` FP16 & KV8 3/3 bit-exact match vs `chain0`.
  - **Apple M5 Max (`h17c`, 40-core NAX, 128 GB, Mode 1, High Power):** Isolated `Q4H_RESIDENT_CONC` **`+5.68%` (`c11`, `255.0 → 269.5 tok/s`) / `+5.79%` (`prose`, `229.2 → 242.5 tok/s`)**; `Q4H_GDN_CONV_FUSE` **`+0.46%` (`c11`) / `+0.43%` (`prose`)**; `Q4H_MTP_EARLY` (`chain=0`) **`+6.94%` (`c11`) / `+7.87%` (`prose`)**; `Q4H_GPU_CHAIN` **`+2.12%` (`c11`, `263.4 → 269.0 tok/s`) / `+1.75%` (`tetris`, `394.7 → 401.6 tok/s`)** — all bit-exact; standalone `32K` prefill **`5,264–5,502 tok/s`** (`PASSKEY PASS`); `18K` two-turn `4/4 PASSKEY PASS` *(crossing-`6,144` `chain=1` repeats were 5/5 identical, while `chain=1` vs `chain=0` differed and remains labeled `REVIEW REQUIRED`)*.
  - **Apple M6 (`h18g`, 12-core NAX, 32 GB, Mode 2):** Isolated `Q4H_RESIDENT_CONC` **`+2.34%` (`c11`, `122.6 → 125.5 tok/s`) / `+2.22%` (`prose`, `113.5 → 116.0 tok/s`)**; crossing-`6,144` FP16 & KV8 3/3 bit-exact match vs `chain0`; `18K` two-turn `4/4 PASSKEY PASS`.
  - **iPhone 15 Pro Max (`h16p`, A17 Pro, 8 GB, Mode 1), iPhone 17 Pro (`h18p`, A19 Pro, 12 GB, Mode 1) & iPhone Duo / 18 Pro Max (`h19p`, A20 Pro, 12 GB, Mode 2):** Extended Apple9 `m3u_opt` + `Q4H_A18_AMX` + `Q4_MMA_HALF_B` to **A17 Pro** (and `m3u_opt` to all **M3 Base/Pro/Max** + resident M3 Max/M4 `defaultMtp=7`), promoted M5/M6 NAX prefill & layout (`NAX_GDN=2`, `NAX_QSA_SPARSE=1`, `I8_PREFILL=7` @ `T>=512`, `M6_LAYOUT=1`) to **A19 Pro**, and enabled zero-RAM `v0.2.5` decode kernels + compensated `HEAD1B` (`1920 MiB` / `4416 MiB` SLRU) on iOS (`thermal=nominal`, `PASSKEY PASS`): iPhone 15 Pro Max `prefill4k` **`106.3 → 224.6 tok/s` (`2.11×`)**, warm `c11` **`6.25 → 14.12 tok/s` (`2.26×`, `HeadWall 4.6 ms`)**, `tetris` **`13.29 tok/s`**; iPhone 17 Pro `prefill4k` **`449.6 → 544.8–550.4 tok/s` (`+21–22%`, bit-exact)**, `prefill16k` **`395.3 → 517.7 tok/s` (`+31.0%`, `comp=0 MB`)**, `c11` **`18.62` GPU / `21.75 tok/s` ANE ShExp**; iPhone Duo & 18 Pro Max cold `c11` **`25.4 → 29.4–30.6 tok/s` (`+16.0%`, `CPU -22%`, bit-exact)**, `prefill4k` **`745.8–754.4 tok/s`**, `prefill16k` **`703.4 tok/s`**.
- **Correctness, Determinism & Cache-Safe CLI Benchmarking (`-no_cache_mutations`, `--release` Speed Card):**
  - Fixed a NAX sparse `draft_index` barrier race during concurrent verify, unconditional chained `pending_h` save, end-of-reply `pending_h`/catch-up handling, and draining async decode command buffers before CPU reads (`6172d34`, `f8fe9e2`, `db1a4c7`).
  - Added fail-closed **`-no_cache_mutations`** CLI mode (blocking app-level CoreAI/ANE/Vision cache audits/purges/compiles, `purgeMetalShaderCaches`, and ledger/debug-log/prefix-cache/weights-dir/saved-folder-pref writes), [`bench_m5u_session.sh`](research/qwen4/bench_m5u_session.sh), and standardized `--release` Speed Card (`32K`, `64K` `-max_ctx 65536`, `RELEASE_CARD.md`) + `16 GB`/`8 GB` RAM tiering (`--moe-cache`) in [`profile_mac_gpu.sh`](research/qwen4/profile_mac_gpu.sh).
- **Community Benchmark & Profiling Contributors (`v0.2.5`):** Huge thanks to **`@Li-Lee`** (`#24`, M5 Ultra 80c — `pf_active` profiler fix, `8K` chunk-cap & `HC_VROW T=4` diagnosis, `NSG=8`/margin sweeps, `>10K` 32K, `1,620 MHz` clock proof & full overlap/fusion/early/chain A/Bs), **`@charlesbine`** (`#25`, M5 Ultra 80c 512 GB — 64K chunk-cap `+5.92%` & KV8 hash checks), **`@hetdev`** (`#31`, M5 Ultra 80c — `+19.9%` `c11` & `SPLIT_COMMIT` interval traces), **`@beamivalice`** (`#29`) & **`@try-works`** (`#30`, M5 Ultra 64c), **`@ajodorowski`** (`#28`, M3 Ultra 80c), **`@gboyraz`** (`#23`, M2 Ultra) & **`@joshuaswarren`** (`#26` M2 Max, `#27` M5 Max), **`@sthornington`** (`#32`, M4 Max), **`@joseruimemory`** (`#34`, M4 Pro 64 GB), **`@r1tz`** (`#36`, M4 Pro 24 GB) & **`@robbiemu`** (`#38`, M4 16 GB — driving the M4 `m3u_opt` speedup & 16 GB profiler tiering), **`@manulaggarwal`** (`#35`, M5 Pro 64 GB), and **`@alfranli123`** (`#37`, M5 Max 128 GB)!

---

## Previous Highlights (`v0.2.4`)

- **Metal 4 NAX INT8 Prefill, 2-Stage 1-Bit Output Head & GPU-Gated MTP (`+15–57%` Prefill & `+12–44%` Decode on M5, M5 Max & M6 Resident; `+17–18%` Decode on iPhone Duo):**
  - **INT8 NAX Matrix-Unit Prefill (`Q4H_I8_PREFILL`, default `3` at `T >= 2048`, `15` opt-in, `q4_i8_prefill.metal`):** Quantizes prefill activations & weights per row/128-group to INT8 on NAX `matmul2d` (experts + dense by default; mHC mix bit `4` & FP16 NAX router bit `8` opt-in, with clean pre-checked FP16 MoE fallback under memory pressure), matching reference quality (`loss 0.9240 → 0.9131`, median `KL 0.0009`, `96.2–96.9%` top-1 match).
  - **Two-Stage 1-Bit Hadamard Output Head (`Q4H_HEAD1B=1`):** Builds a 65.6 MB 1-bit Hadamard shortlist at load (`~244 ms` Mac / `~525 ms` iOS) and rescores top-1024 candidates with exact `Q5_K` (`lm_head` `2.68 → 0.65 ms` verify, `0.62 → 0.16 ms` draft on M6; `2,048/2,048` verify & `1,639/1,640` draft exact match; `m4_full_logits()` lazily rebuilds full scores on demand). Enabled by default on Resident NAX Macs (M5/M5 Max/M6) and 12 GB+ iOS NAX (`A19 Pro`/`A20 Pro` Duo) with `-128 MiB` compensated SLRU (`4,416 MiB`).
  - **GPU-Gated Early-Exit MTP Drafting (`Q4H_MTP_EARLY` + `Q4H_MTP_GATE`, `Q4GatedEncoder` + `q4_mtp_gate`):** Stops low-margin draft steps directly on GPU inside a single command buffer (`9.0 → 5.2 ms` prose / `9.1 → 7.0 ms` code on M6) with cached resident-M6 `1.4 / 3.0` stop margins and `Q8_0` draft `eh_proj` (`Q4H_EH_Q8`, `16.8 → 8.9 MB/step`).
  - **Split Verify Commit + Exact-Row Kernels (`Q4H_SPLIT_COMMIT`, `Q4H_VROW`, `Q4H_HC_VROW`, `Q4H_M6_LAYOUT`, `Q4H_MOE_GU_F16`):** Overlaps layer 0 GPU work with async PLE n-gram gather, eliminates 8-row matrix waste at `T=2..4`, and tunes per-format verify layouts on 12-core M6.
  - **Measured Gains (FP16 KV, `thermal=nominal`, `PASSKEY PASS`, bit-exact):**
    - **Apple M5 (`h17g`, 10-core NAX, 32 GB Resident, Mode 1, `LPM=0`):** `4K` prefill **`1,179.5 tok/s`** (`553 → 800 tok/s` in LPM), `16K` prefill **`1,090.7 tok/s`** (`I8=7`, `PASSKEY PASS`, bit-exact hash vs `I8=3`), `tetris` decode (MTP7) **`148.5 tok/s`**, `c11` **`97.9–103.3 tok/s`** (`fp16`/`kv8`), `prose` **`91.1 tok/s`**, post-16K decode **`88.3–90.2 tok/s`**.
    - **Apple M5 Max (`h17c`, 40-core NAX, 128 GB, Mode 1):** `4K` prefill **`5,044 → 5,798.5 tok/s` (`+15.0%`)** (`4,228 → 4,477–4,674 tok/s` cold, `-2.6 GB` RAM), `16K` prefill **`4,646 → 5,613.5 tok/s` (`+20.8%`)**, `tetris` decode **`346.9 → 397.5 tok/s` (`+14.6%`)**, `c11` decode **`209.4 → 235.3 tok/s` (`+12.3%`)**, post-16K decode **`237.7 → 286.0 tok/s` (`+20.3%`)**.
    - **Apple M6 (`h18g`, 12-core NAX, 32 GB, internal NVMe PLE, Mode 2):** `4K` prefill **`1,198–1,231 → 1,544 tok/s` (`+27%` default `I8=3`) / `1,782–1,848 tok/s` (`+50%` `I8=15`)**, `16K` prefill **`1,093–1,098 → 1,505–1,650 tok/s` (`+37–51%` default `I8=3`) / `1,712–1,729 tok/s` (`+57%` `I8=15`)**, prose decode **`55.5 → 79.8 tok/s` (`+44%`)**, `c11` **`97.2 → 129–142.6 tok/s` (`+33–47%`)**, `math` **`119.6 → 156.6 tok/s` (`+31%`)**, `tetris` **`195.9 tok/s`**. Full study: [`M6_C_OPTIMIZE.md`](research/qwen4/M6_C_OPTIMIZE.md).
    - **iPhone Duo (`A20 Pro h19p`, 12 GB, Dual Mode-2 ANE):** 1-bit Hadamard head (`Q4H_HEAD1B=1`) paired with compensated `4,416 MiB` SLRU (`-128 MiB`) boosts `c11` cold **`26.7 → 31.5 tok/s` (`+17.9%`)**, `c11` warm **`30.9 → 36.4 tok/s` (`+17.9%`)**, `tetris` **`39.7 → 46.4 tok/s` (`+16.7%`, `-35%` CPU/tok)**, `4K` prefill **`806 → 817 tok/s` (`+1.4%`)**, and `16K` post-prefill decode **`29.0 → 29.8 tok/s` (`PASSKEY PASS`, 100% bit-exact)**; `Q4H_I8_PREFILL` stays OFF on iOS.
- **Cross-Platform Metal 4 Correctness & Determinism Fixes:**
  - Fixed a threadgroup WAR race in `gdn_recur_norm_gate_kernel` (separate `sh_out[4][32]` instead of reusing `sh_tmp` without a barrier, eliminating M5/M6 decode non-determinism with 0 speed cost) and a missing `threadgroup_barrier` after `sh[0]` read in `mtp_step_prep_gpu_kernel`.
  - Fixed a missing `m4_conc_barrier(enc)` after `idx.q_proj` in `m4_attend_qsa_cb` (preventing stale previous-layer queries past 2K).
  - Added deterministic sorted top-512 block selection (`Q4H_QSA_SORTED`: `qsa_index_select_pf_sorted` / `qsa_index_select_dec_sorted`) eliminating run-to-run logit drift past 2K (`KL 0.001–0.006` → byte-identical, zero speed cost).

---

## Previous Highlights (`v0.2.3`)

- **Apple M1 / M1 Pro / M1 Max / M1 Ultra (`h13g/h13s/h13c/h13d`) Support & Apple7 GPU Kernels:**
  - Added full M1 family hardware profiles (`HardwareProfile.swift` + `qwen4_m6_hybrid_engine.mm`), Resident `MTP7` + zero-copy `mmap` MoE on 32+ GB Macs (`0.41 s` boot), and ClassLRU SSD streaming on 8–16 GB M1 Base/Pro (`47.6 tok/s` 8 GB sim / `743.5 tok/s` 4K prefill on 16 GB sim).
  - **Apple7 Superblock-Loop Low-Register Decode MMA (`Q4H_M1_MMA=1`):** Dedicated `Q5_K` (`lm_head` `1.57×`), `Q4_K` (`1.63×`), row-parallel + K-split `IQ4_XS` (`1.97×`), and `BF16` (`5.3–5.6×`) MMA kernels eliminating register spilling on Apple7's tighter register file.
  - **Apple7 Chunk-2 Low-Reg MoE Decode (`Q4H_M1_MOE=1`):** Caps expert chunks at `MAX_CNT=2` (`maxTG` `448 → 704–832`) with selective `<= 4 KB` FP16 constant codebooks (`iq2_xxs`, `iq3_s`, `iq3_xxs`) tuned for Apple7's 8 KB constant cache (`40L` verify `41.04 → 34.87 ms`).
  - **Dense `t6_q1_s0` & Sparse `K8`/`KV8` QSA Prefill/Decode (`Q4H_M3U_QSA_SPARSE`):** Templated `qsa_attend_sparse_prefill_m3u_fmt<KFmt, VFmt>` (`_k8`, `_kv8`) + indexed `K8`/`KV8` decode halves KV RAM (`715 MiB` at 64K) and hits **`1,011 tok/s`** 4K prefill and **`911 tok/s`** flat at 32K on M1 Max.
  - **Verified Faster Than Inco Splash on M1 Max (Same `IQ2_S` Model):** Short decode avg **`115.0 tok/s` (FP16) / `115.7 tok/s` (KV8)** vs Splash **`100.9 tok/s`** (**`+14.0%` to `+17.4%`**, `tetris` **`151.4 tok/s`**, **`+30.3%`**); prefill **`897–1,011 tok/s`** vs Splash **`469–540 tok/s`** (**`+75%` to `+94%`**); post-prefill decode **`116–143 tok/s`** (**`+16%` to `+102%`**, `16/16 PASSKEY=OK`). Full benchmark & H13 ANE prefill study: [`M1MAX_VS_SPLASH.md`](research/qwen4/M1MAX_VS_SPLASH.md).
- **Native H13/H14 Neural Engine CoreAI INT8 Vision on Apple M1 & M2 (`Mode 0`):**
  - Root-caused CoreAI's `MPSGraphDelegateError.ndxRuntimeError (0x15)` on M1/M2 (`h13*`/`h14*`): pre-bonded H13/H14 ANE does not support bonded compile modes `1`/`2`. Setting `aneBondedMode = "0"` specifically on `h13*`/`h14*` (preserving Mode `1` on M3–M5/A17–A19 and Mode `2` on dual-ANE chips) enables native H13 ANE execution of all 3 universal INT8 Vision chunks (`43.3 ms` `n256` — **32% faster than M1 Max GPU**, `128.9 ms` `n576`, `317.7 ms` `n1024`, **`412.3 ms` cold 1st `n1024` encode** = **5.1× faster** & **-340 MB RAM** vs GPU, `cos = 0.9996` vs GPU) and verified 100% ANE placement (`GPU adapter: NO`) on `h14g`.
- **Apple M2 (`h14g/h14s/h14c/h14d`) Family & Apple Vision Pro (`RealityDevice14,1`) Support:**
  - Extended `HardwareProfile.swift`, Mode-0 pre-`main()` setup, and Apple7/8 low-register MMA decode kernels (`Q4H_M1_MMA`, `Q4H_M1_MOE`, `MTP7` on 32+ GB M2 Max/Ultra) across M2 Macs, M2 iPads, and **Apple Vision Pro (M2 `h14g.n301`)**.
  - Live-verified on physical **Apple Vision Pro M2 (`RealityDevice14,1`, visionOS 27.3, 16 GB unified RAM / `6.44 GB` app ceiling)**: 5-case A/B sweep confirmed pure Metal 4 GPU (`usesZeroAne = true`, `0.32 s` boot) beats ANE-offload configs on `h14g.n301`, and tuning Vision Pro's dedicated RAM profile to **`5.00 GB` (`4096 MiB` SLRU, `defaultPrefetch = 2`)** cut SSD wait in half and boosted warm decode **`+48%` (`12.43 → 18.39 tok/s`, `23.4 tok/s` warm short / `114.0 tok/s` long prefill)** alongside working Vision OCR, Agent Mode, and Gmail OAuth.
- **Upstream & Apple7 Reliability Fixes:**
  - Fixed missing `buf_mrope_pos` binding in `m4_attend_qsa_cb` (`pso_m3u_idx_qbatch`) that faulted sparse prefill past 2K on non-NAX GPUs.
  - Fixed an Apple7 / macOS `MPSMatrixMultiplication` silent-NaN corruption bug when any input/output `MTLBuffer` crosses or falls near a `2 GiB` GPU virtual address boundary (`m4_va_near_2gb` + `m4_alloc_metal_buf_no2g` 32 MiB guard band).

---

## Previous Highlights (`v0.2.2`)

- **Native CoreAI ANE Vision Adapter for Qwen4-35B-A3B (Optional `~450 MB` INT8 Download):**
  - Exported the 27-layer ViT + `2×2` Spatial Merger as 3 universal per-channel INT8 `.aimodel` chunks (`vis_blk_00_08`, `vis_blk_09_17`, `vis_blk_18_26_merger` + `vis_pos_embed.f16`, hosted in [`anemll/Qwen4-35B-A3B-CoreAI-ANE/ane_universal_vision_int8/`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/tree/main/ane_universal_vision_int8)) with dynamic aspect-ratio buckets (`n256`, `n576`, `n1024`), audited **100% `mps.fullyPlacedOnANE` + `mps.noGPUActivity`** across `M6 (h18g)`, `M4 Pro (h16s)`, `A20 Pro (h19p)`, and `A19 Pro (h18p)` (`mean_cos = 0.99885` vs FP32), paired with interleaved 3D MRoPE & multimodal injection in `qwen4_m6_hybrid_engine`.
  - **Optional 1-Tap Install/Remove in Weights:** Small-footprint devices stay at `0 MB` extra disk/RAM unless opted in; when installed, steady-state RAM is **`0 MB` idle** (`~7 MB` post-encode on iOS, `~24–54 MB` resident on macOS).
  - **Optimized Host & Pipeline Runtime (`Qwen4VisionEncoder.swift`):** Cached `InferenceFunction`s + reusable `MTLBuffer`s + single-`ComputeStream` 3-chunk chaining on macOS (`1.42–1.48×` faster, within `2–3 ms` of bare ANE hardware floor), pipelined async chunk preloading on iOS (`1.90×` faster low-RAM streaming), and `6.7×` faster CPU preprocessing (EXIF smart-sized decode, FP16 pixel LUT, parallel contiguous `pos_embed` + geometry cache).
  - **Cross-Device Vision Speeds (`n1024` / 252–256 vis tok):** **M6 (`h18g` Mode-2)** `111.7 ms` bare ANE / **`124.5 ms`** full encode (`14.1 ms` `n256`, `43.6 ms` `n576`; **`1.85–3.84×` faster than MPS FP16**); **M4 Pro (`h16s` Mode-1)** `197.2 ms` bare ANE / **`209.1 ms`** full encode (`24.3 ms` `n256`, `84.2 ms` `n576`; **`1.42–3.00×` faster & `91–180×` less RAM than M4 Pro 20-core GPU**); **iPhone Duo (`h19p` Mode-2)** **`205.7 ms`**; **iPhone 17 Pro (`h18p` Mode-1)** live end-to-end OCR verified (`100%` exact).
- **M5 Max (`h17c`, 40-core NAX) Resident Prefill `+41%` to `+110%`, Flat to 64K:**
  - 4K prefill **`3,556 → 5,020–5,039 tok/s`**, 64K **`2,055 → 4,221–4,423 tok/s`** (`FP16` KV; **`4,519–4,566 tok/s`** with `-kv_fmt kv8`), all default on the wide resident NAX configuration: native top-512 sparse QSA from 2,048-token prompts with a Metal 4 tensor attend (`qsa_attend_sparse_prefill_nax`, one threadgroup per query block), pipelined-12 GDN recurrence, the packed 64-route MoE tile on the resident path, dense and mHC projections through MPS FP16 GEMM with an FP16 weight cache, and FP16 mix streams.
  - **Sparse QSA for `K8` / `KV8` caches** (prefill attend, verify decode and the MTP drafter): INT8 keys are staged 64 per step, so `KV8` is the fastest prefill format (`+2–5%` over `FP16`) and decode after a 64K prompt no longer falls back to dense attention (`38 → 20 ms` cycle).
  - **Indexed (top-512) MTP drafter attention** on the Max: decode after a 64K prompt **`132 → 236–279 tok/s`**. Measurements, per-stage kernel comparison and switches: [`M5MAX_VS_SPLASH.md`](research/qwen4/M5MAX_VS_SPLASH.md).
- **Multimodal Paperclip Picker & Native Camera Capture (iOS & macOS):**
  - Tap the paperclip button in Chat or Agent mode to **Take Photo** (native camera capture with explicit `AVCaptureDevice` permission request & Open Settings alert on both iOS and macOS), **Choose Image File...**, **Photo Library** (iOS), or **Paste Image**, with inline thumbnail strip & message previews.
- **Agent Mode Visual Browser & Built-In HTML Preview Vision:**
  - Added `web(mode="screenshot", target="https://...")` and visual `html_test` screenshot capture in `Qwen4AgentKernel.swift` so Agent Mode can see rendered pages/apps and self-correct visual layout bugs, plus a 1-tap **Vision** snapshot button (eye icon / **Ask Qwen4**) in the built-in HTML Preview toolbar.
- **OpenAI Server Mode Vision & Live ANE Telemetry:**
  - `/v1/chat/completions` now decodes OpenAI `image_url` base64 data URIs; `/v1/models` (`"vision": true`) and the 1-click **`pi`** config (`'input': ['text', 'image']`) automatically advertise vision capability when the Vision Adapter is installed.
  - Vision's 3 ANE chunk calls and active time now feed directly into the live UI ANE counter.
- **Read-Only Gmail OAuth Connector, Scheduled Agent Tasks & Decode Loop Guard:**
  - Added opt-in read-only Gmail OAuth (`gmail.readonly`, Keychain-only tokens, `LocalSecrets.xcconfig` gitignored with [`LocalSecrets.xcconfig.example`](research/qwen4/ios_qwen4_verify/LocalSecrets.xcconfig.example)), `GmailReaderSheet` for opening specific emails, periodic `AgentTaskScheduler`, and a decode repetition loop guard.

---

## Previous Highlights (`v0.2.1`)

- **Adaptive GPU → 40L ANE Shared Expert Switching on Apple A20 Pro (`h19p`):**
  - Discovered and solved iOS CLPC's ~30s `3.10×` GPU clock cliff (`head_ms` `5.7 → 17.7 ms` while `thermal: nominal`) during sustained Server/Agent runs. Proactive `< 1 µs` runtime switching (`GPU ShExp` `0–15s` burst → `40L ANE ShExp` `15s+`, zero reload / zero KV reset) delivers **`33.3–39.4 tok/s`** short bursts, **`+54%` more tokens over 3 min (`4,260` vs `2,760` tok, `23.9` vs `15.5 tok/s`, `-60s` to `-86s` faster on 2K–4K coding tasks)**, and **`16.4 avg / 21–26 tok/s` code at `28K` context** (`thermal: nominal`). See the full [Shared Experts ANE vs. GPU Study](docs/SHARED_EXPERTS_ANE_VS_GPU_STUDY.md) with 3-minute benchmark graphs.
- **Built-In OpenAI-Compatible Server Mode (iOS, iPadOS & macOS) for `pi` Coding Agents:**
  - Serve `/v1/chat/completions` (streaming SSE with live reasoning & incremental JSON/XML tool-call deltas), `/v1/models`, and `/health` over localhost or LAN (Bonjour discovery, device-named model IDs, persistent LAN & Prevent Sleep toggles, live prefill/decode telemetry).
  - **1-Click `pi` Setup:** Auto-registers provider/model config with `thinking_budget`, `reasoning_effort`, `preserve_thinking` (~99.8% KV-cache reuse across thinking turns), and context-scaled `compaction.modelOverrides`.
  - **Agentic Reliability & Sustained Speed:** Cross-turn repeated tool-call loop breaker (zero KV invalidation), 4096-token compaction summary floor, cross-platform `ProcessInfo` `[.userInitiated, .latencyCritical]` activity assertion + explicit `.userInitiated` request dispatch, throttled 2 Hz Server Mode UI updates, and fast pure-Swift XML tool-call streaming.
- **Native macOS (`AnemllForgeMac`), iPad Pro (M4), & Unified Multi-Chip `HardwareProfile`:**
  - Added full support and chip-tuned profiles for **MacBook Neo (`A18 Pro`, `h17p`, 8 GB)**, **M5 Max (`h17c`)**, **M6 (`h18g`)**, **M5 (`h17g`)**, **M4 Pro / iPad Pro M4 (`h16g`)**, **M3 Ultra (`h15d`)**, and **iPhone 15 Pro Max (`A17 Pro`, `h16p`)** alongside **A20 Pro (`h19p`)** and **A19 Pro (`h18p`)**, with external SSD weight folder selection on macOS and automatic Low Power Mode tuning.
- **MacBook Neo (`Apple A18 Pro h17p`, 8 GB Fanless) 3-Way Heterogeneous Streaming (`ANE + Apple9 GPU + CPU AMX`):**
  - Tuned 8 GB swap-free streaming defaults (**`2.75 GB` target / `1920 MiB` SLRU** in app, `1792 MiB` CLI, `96` MTP slots, **`KV8`** default, `spin_us=0`, `preempt_prefetch=2`, **Mode-1 single-ANE** `40L` decode ShExp) — eliminating ~70 GB XNU swap thrashing while keeping single-pass 4K prefill (`10.08 GB` SSD read).
  - Added **CPU AMX (`Accelerate cblas_sgemm`)** heterogeneous prefill offload (`Q4H_A18_AMX=1`, `40L` `Q8_0` ShExp overlapped behind GPU MoE + `10L` `BF16` QSA `K/V` overlapped behind GPU `attn_q`), Apple9 4-tok/TG `K8`/`KV8` QSA prefill kernels (`qsa_attend_prefill_m3u_k8`/`kv8`), and dedicated `30L` H17 ANE `p128` GDN prefill → **`231.83 tok/s`** 4K prefill (`17.54 s`, `+118.7%` vs pure GPU), **`11.9–12.7 tok/s`** Tetris HTML5 decode, and **`9.5–10.8 tok/s`** C11 decode.
- **Resident 8-Way MoE & Wide-GPU Metal 4 NAX / Apple9 Kernels (`32+ GB` Systems):**
  - Added **Resident** memory mode (hardwired MoE + `MTP7` speculative decoding, fused single-TG router+top-k, zero-TG-mem 2-row-pipelined `Q4_0` argmax, widened QSA split-K, software-pipelined `moe_gu`/`moe_down` & `hc_down`).
  - **M3 Ultra (`h15d`, 60-core Apple9 non-NAX, `Q4H_M3U_OPT=1`):** Dedicated dequant-once + MPS FP16 dense prefill, pipelined-12 FP32-state GDN recurrence, native Qwen4 top-512 block-4 sparse QSA (`TOK=2` zero-spill `2×4` MMA prefill + block-batched decode scorer + 11-bit 2-read top-512 select), zero-sync GPU route grouping + fused `STR=40` `Gate+Up+SwiGLU` MoE, single-CB concurrent short prefill, and persistent `MTLResidencySet` — boosting 4K prefill **`2.38×`** (`1,043 → 2,475 tok/s`) with flat `O(N)` scaling to **`2,373 tok/s` at 64K** (`PASSKEY PASS`), and **`334 tok/s`** peak decode (`med_cyc = 22.6–24.0 ms` across `2K–64K`).
  - Verified peak macOS Resident speeds: **M5 Max (`h17c`, 40-core NAX)** `355–392 tok/s` decode (`15.3–15.9 ms/cyc`), `3,556 / 3,385 tok/s` 4K/8K prefill; **M3 Ultra (`h15d`, 60-core Apple9)** `334 tok/s` peak decode (`242–285 tok/s` at `2K–8K`), **`2,475 / 2,443 / 2,373 tok/s`** `4K / 8K / 64K` prefill; **M5 (`h17g`)** `125.7 tok/s` decode.
- **KV-Cache Compression (`FP16`, `K8`, `KV8`) & Targeted-Tail >16K KV↔SLRU Sharing:**
  - Added `K8` (`16.59 KiB/tok`) and `KV8` (`11.17 KiB/tok`, ~50% KV savings vs `FP16`) selectable in Engine Settings, enabling `64K–128K` context windows.
  - Upgraded >16K KV↔SLRU dynamic sharing to `munlock` only the page-aligned evicted tail before `MADV_FREE_REUSABLE`, keeping hot SLRU expert slots pinned without XNU compression stalls.

---

## Previous Highlights (`v0.1.5`)

See [`HISTORY.md`](HISTORY.md), the [predictive caching & preemptive I/O study](research/qwen4/expert_prefetch/README.md#preemptible-chunked-io-and-adaptive-chat-prefetch-v015), the [iOS settings & reproduction guide](research/qwen4/ios_qwen4_verify/README.md), and the [complete optimization log since `0.1.2`](research/qwen4/ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md) for full details.

- **Restored Sustained `50–55 tok/s` Interactive Decode (`Q4H_SPIN_US=1500`):** Fixed a `v0.1.4` regression where `Q4H_SPIN_US=0` let iOS/XNU CLPC demote low-duty-cycle decode threads onto E-cores during sustained 500–800 token replies (`55.2 → 30.5 tok/s`, ANE host wait `12.2 → 41.5 ms/c`, PLE GEMM `3×` slower).
- **GPU Shared Experts Default + Chained GPU Trunks on A20 Pro (`h19p`):** Hardware matrix + `serious` thermal `A/B/B/A` tests showed **GPU shared experts** beat 40L ANE shared experts across `nominal`, `fair`, and `serious` thermal states (**`52.7–55.2 t/s` nominal**, **`35.9 vs 32.1 t/s` avg at `serious` thermal**, **`-135 MB` RAM**, **`-22%` CPU**, **`-15%` energy**), while unlocking **`chain_gpu_trunk`** (fusing `MoE(L) + Trunk(L+1)` into one Metal CB on all 32 contiguous GPU transitions). Single-ANE **A19 Pro (`h18p`)** keeps **`0L GDN + 40L Mode-1 ANE ShExp`** as default.
- **Adaptive Preemptible Speculative Expert Prefetch (Opt-In, Zero-Overhead When Warm):** Implemented ProMoE-style lock-free per-plane preemption (`Q4H_NEXT_PREEMPT`), `MTLSharedEvent` demand fencing, `has_ahead` direct-fetch fast-path (preserving P-core residency), whole-plane `w=4` for `D1 Precision`, adaptive miss-rate gating (`Q4H_NEXT_ADAPTIVE`), and pre-SGEMM candidate short-circuiting in [`q4_predict.h`](research/qwen4/m6_ane/q4_predict.h) (`plan_ms` `-4×`). Verified on Duo: **zero slowdown on warm 94%-SLRU Tetris (`52.55 vs 51.57 t/s`)** and **`+13.0–14.2%` drafter-normalized speedup (`-22%` SSD I/O, `94.3%` precision)** under heavy SSD load (`3,072 MiB`, `85%` SLRU); full notes in [`research/qwen4/expert_prefetch/README.md`](research/qwen4/expert_prefetch/README.md#preemptible-chunked-io-and-adaptive-chat-prefetch-v015).
- **iOS Game Mode (`LSSupportsGameMode = true`) `8.00 GiB` Per-Process Memory Limit:** Raises per-process Jetsam headroom from `6.00 → 8.00 GiB` (`+2.00 GiB`) on iOS `27.2`/`27.3` with live `App Memory Limit` readout in Engine Settings (12 GB iPhones remain safely capped at `<= 5.75 GB` to avoid physical `vm-pageshortage`; `>= 16 GB` devices unlock up to `7.25 GB`).
- **CoreAI ANE Cache Reliability & Blocking Clear & Rebuild:** Added automatic targeted `deleteEntries` recovery for `shexp_all40_t6.aimodel` (fixing `"ANE OFF"` on iPhone 17 Pro after app updates), serialized `StreamChunkCompileGate` + removed mid-stream `deleteAll()` (fixing `chunk 5/10` prefill stalls on iOS `27.2`), and upgraded **Settings → Clear & Rebuild CoreAI ANE Cache** to compile all installed bundles (`13/13` on A20 Pro, `1/1` on A19 Pro) with a live progress bar while waiting for full completion + engine reload.
- **Agent & UI Fixes:** Fresh live HN `front_page` + 24h AI Tech News (`reloadIgnoringLocalCacheData`), hardened `extractLastHTMLBlock` so tiny comment snippets never overwrite `latest.html`, restored simple `"Make a game of tetris in HTML"` shortcut in non-agentic mode, and removed proactive `pLvl == 0` SLRU trims that previously caused mid-generation cache drops.

---

## Previous Highlights (`v0.1.4`)

### 1. Universal CoreAI `.aimodel` Bundles (iOS `27.0–27.3+`) & Apple A19 Pro (`h18p`) Support
- **Zero OS-Version Lock-In (`iOS 27.0+`):** Shipped universal source `.aimodel` packages (`coreai-build package --platform iOS --min-deployment-version 27.0`) on [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE) (`main`), replacing OS-locked precompiled `.aimodelc` binaries that broke across `MPSGraph 7.0.63 / 7.1.2 / 7.3.5`. Each iPhone compiles natively once into `AIModelCache` (`0.25–0.31s` warm load thereafter). Devices on iOS `27.0`/`27.1` automatically purge legacy `.aimodelc` + CoreAI/Metal caches; devices on `27.2`/`27.3` get a 1-tap upgrade prompt in **Weights**.
- **Chip-Tuned ANE + Metal 4 NAX Profiles (Empirical Hardware Sweep):**
  - **Apple A20 / A20 Pro (`h19p`, Dual Bonded ANE `Mode-2`):** `6L ANE GDN (t6) + 40L ANE ShExp + 30L Streamed ANE p128 Prefill + CPU SME2 Accelerate` → **`791.14 tok/s`** 4K prefill (`5.14s`, `PASSKEY PASS`), **`42.10 tok/s`** warm C11 decode (`39.96 tok/s` at 32K, `73.0 ms` med cycle).
  - **Apple A19 Pro (`h18p`, Single Non-Bonded ANE `Mode-1`, iPhone 17 Pro / 17 Pro Max):** Profiled `0L–15L` ANE GDN, ANE vs GPU Shared Experts, and SME2 Accelerate on physical iPhone 17 Pro — **`0L ANE GDN + 40L ANE ShExp (Mode-1) ‖ 40L Metal 4 NAX`** (`Q4H_DECODE_LAYER_VIEWS=1`) won across every metric: **`431–456 tok/s`** 4K prefill (`8.92–9.44s`, **`+24.5%` faster** & **`2.4×` less energy** than 30L single-ANE), **`395.92 tok/s`** 8K prefill (`20.29s`, `-44%` energy), **`33.0–36.7 tok/s`** warm decode (`85.9–93.4 ms` cycle, `+17.3%` faster than pure GPU via concurrent 40L ANE ShExp), **`+1.5–2.3 GB` more free RAM**, and only a **`126 MB`** ANE download (`~15s` one-time boot compile, **`0s`** first-4K compile!).

### 2. Pi-Style Local Agentic Mode, Coding Tools & Local HTML5 Runner
- **Lean File-Driven Tool Kernel (`464 tok` General / `717 tok` Coding & HTML Mode):** Slimmed the static system prompt by ~60% (mimicking Pi terminal tool conventions) with progressive-disclosure `AGENTS.md` / `skills/` via `read`, per-session `Documents/agent/sessions/<id>/` storage exposed in the iOS **Files** app by default (with a private-storage toggle in Settings).
- **Local Coding & Single-Turn HTML5 Write → Test → Fix Loop:** Added `ls`, `read`, `write`, multi-hunk non-overlapping `edit`, auto-saved `latest.html`, **1-tap full-screen local `WKWebView` HTML5 runner** + native **Share** buttons on HTML code cards, and zero-arg **`html_test()`** headless JS error & viewport verifier.
- **Auto / 16K Output Tokens & Thinking Guard:** Added `Auto` (scales by context window & thinking effort) and `16K` max output tokens, per-effort `<think>` char budgets (`low ≈ 1.5K`, `high ≈ 3K`, `xhigh ≈ 6K` tok) so reasoning cleanly closes `</think>` into the answer, plus mid-artifact auto-continue and a 1-tap **Continue** button.

### 3. Silky-Smooth 60 Hz Streaming, Responsive Portrait UI & Duo Memory Safety
- **Zero-Stagger Adaptive 60 Hz Character Pacer (`StreamTextPacer`):** Replaced biased `E[count/interval]` 30 Hz draining with an unbiased `emaBurstChars / emaInterval` reservoir pacer (`0/431` starved frames under simulated A19 Pro jitter, `0 ms` TTFT penalty) and stopped caching the growing tail line in `inlineMarkdownCache` (eliminating ~10 s full-message Markdown re-parse stutters).
- **Responsive Portrait iPhone UI & Dynamic Type:** Compact 2-row header (`Context · ANE · Weights · Reset` + `⚙️`), single-row scrollable telemetry strip (`Decode · Prefill · Ctx · Temp · RAM · Cache · MTP5 · ANE`) with live `Ctx` in K, Settings toggles to hide stats/shortcuts, keyboard-aware chrome auto-hide, and `@ScaledMetric` Dynamic Type across all chat text.
- **System-Wide Wired-RAM Jetsam Defense (`host_statistics64`):** Fixed repeated `vm-pageshortage` Jetsam kills on 32K Duo sessions (`9.5 GB / 12 GB` system wired) by defaulting `pinExpertCache` to `false` (`q4_pin_expert_cache_v2`), capping opt-in `mlock` at `1,600 MiB` (`<= 56%` system wired), and triggering cold SLRU trimming under memory pressure whenever system wired exceeds `66%`.

### 4. Local Agentic Mode & Core `v0.1.3` Foundation
Tap the **`Agent`** button next to the composer to switch into a lean, Pi-inspired local agent loop running entirely on your iPhone's Qwen4-35B-A3B engine:
- **Zero-bloat Swift kernel ([`Qwen4AgentKernel.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/Qwen4AgentKernel.swift)):**
  - **`web`:** Live **AI Tech News** aggregator (**Hacker News** front-page AI/ML stories + **Hugging Face Trending Models & Daily Papers**, `~0.6 s`, zero API key/captcha), **arXiv Papers API**, **Open-Meteo Weather**, and **GitHub Public REST API** smart-fetch (branch list, fuzzy branch resolution, raw README & recent commits).
  - **`ios`:** Local time/battery/thermal/RAM inspection, plus **Shortcuts**, **URL opening** (gated by inline user approval), and **full-screen local HTML5 launch**.
  - **`ls / read / write / edit / html_test` & `note`:** Persistent per-session files under `Documents/agent/sessions/<id>/` (accessible via iOS **Files** app), `MEMORY.md`, and progressive-disclosure tool docs.
- **Invariant `.q4state` Prefix Snapshot & Restore (`~8–49 ms`):** Snapshots full GPU GDN/QSA KV/PLE + ANE GDN states after the static system prefix so subsequent turns and auto-compacts skip re-prefilling the prefix (`464–717 tok`).
- **Fast Auto-Compact (80% context) & Guaranteed Synthesis:** Extractive rolling compaction restores the `.q4state` prefix in milliseconds; a duplicate tool-call guard, runaway-tool circuit breaker, and forced final-answer pass prevent empty replies.
- **Native Streaming Markdown & Session Persistence:** Live headings, bold/italic, lists, tables, fenced code blocks with Copy/Run HTML/Share, clickable source pills opened via native UIKit modal `SFSafariViewController` (no lingering background audio on dismiss), and persistent chat restore across app backgrounding.

### 2. Engine & Long-Context Optimizations Since `0.1.2`

| Optimization Area | Key `0.1.3` Changes | Measured Impact |
| --- | --- | --- |
| **Long Prefill & SSD Streaming** | Two-pass long prefill (down from 5 passes), packed MoE tiles, `557.7 MiB` zero-copy hidden-state handoff | **`60%` fewer prefill expert reads** (`50.415 GB → 20.178 GB`) |
| **CoreAI ANE Offload** | Batched GDN surface transfers, optional `p512` / `p3072` 40L shared-expert prefill, serialized first-run specialization, verified Mode 2 | **`83%` fewer shared-expert ANE calls** (`1,080 → 180`) |
| **Metal 4 NAX Kernels** | Wider 256-dim QK / 64-key attention tiles, paired queries, split decode attention, fused gate/up & packed MoE | **`+16.7%` prefill / `+22.4%` decode** MoE GPU wins; **18 Pro Max 4K prefill `575 → 647–663 tok/s`** |
| **CPU Accelerate (SME2)** | Concurrent PLE value projections (`16 MiB`) + final partial QSA K/V tail via `cblas_sgemm` overlapped with ANE & GPU | **`~908–974 GFLOP/s`** FP32 on A20 Pro (`2.04 TFLOP/s` 1T SME2 `fmopa` on M6); **`0.01 ms`** overlap gap on Duo |
| **Speculative Drafting & Budget** | Compact prompt-aware draft vocab, optional retrieval-weighted drafts, GPU argmax, exact output/context budget enforcement | **`52.6%` smaller draft head** (`81 MiB → 38.4 MiB`) |
| **SLRU Cache & Memory Safety** | Frequency-ranked retention, router-seeded hot experts, selective Metal buffer binding, **reactive cold-SLRU trim** on iOS memory pressure / backgrounding | Keeps full `5.50 GB` RAM cap while preventing Jetsam under background pressure |
| **UI Streaming & Stability** | `@Observable` `ChatMessage` + 30 Hz `ChatReplyBuffer` + `.onScrollGeometryChange`; enforced **iOS 27.2+** deployment target & runtime guard | Eliminates MainActor decode stalls and iOS `27.0.1`/`27.1` CoreAI compiler crashes |

### 3. `0.1.3` Long-Context Benchmarks (32K Capacity, `17,847`-Token Retrieval Prompt)

For long prompts in the app, open **Engine Settings → 32K presets · 5.50 GB**, choose **Compact drafts · ANE shared experts** (general use) or **Document retrieval · GPU shared experts** (long-document Q&A), and tap **Apply**. Fresh sessions still default to 16K with automatic prefill and ANE shared experts when available.

| Duo run, 32K capacity (`17,847` tok prompt) | Prefill tok/s | Cold decode tok/s |
| --- | ---: | ---: |
| [Compact drafts, same settings as chat](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#compact-profile-in-the-app), first run and repeat | 719.05 / 727.38 | 25.79 / 32.50 |
| [Document retrieval, same settings as chat](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#retrieval-drafts-in-the-app), first run and repeat | 723.72 / 730.09 | 27.44 / 28.09 |
| [Fastest cold decode, experimental MTP11](research/qwen4/ios_qwen4_verify/DUO_DIVERSE_CACHE.csv), trial 6 | 723.93 | 47.69 |
| [Final 64-column controls, experimental MTP11](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#verification-without-page-warming), trials 2 and 5 | 714.96 / 720.67 | 47.50 / 47.47 |
| [Fastest prefill, experimental attention](research/qwen4/ios_qwen4_verify/DUO_NAX_NORM.csv), trial 5 | 744.44 | 38.41 |

Each row pairs rates from the same signed Release launches (excluding SwiftUI drawing, timing all 47 tokens after the first token from prefill). **The 700 tok/s long-prefill target was exceeded; sustained 80 tok/s cold decode remains open** (the [same MTP11 configuration](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#repeating-the-160-slot-experiment) also measured `22.29 tok/s` under thermal/memory variance; task counters do not prove whole-device battery savings).

For warm interactive chat on **iPhone 18 Pro Max**, try **Engine Settings → Decode shared experts → GPU** (keeps ANE recurrent layers and prefill offload; see the [36-run comparison](research/qwen4/ios_qwen4_verify/TETRIS_012_VS_013.md)).

## Quick Start: Install via Public TestFlight (or Build in Xcode)

### Option 1 — Install via Public TestFlight (Recommended, No Mac Needed)
1. On your **iPhone 17 Pro / 17 Pro Max / 18 Pro / 18 Pro Max / Duo** running **iOS 27.0+** (with at least **~32 GB free**), or Apple Silicon Mac (**macOS 27.0+**), install Apple's **TestFlight** app and open: **https://testflight.apple.com/join/ThyEupev**.
2. Tap **Accept → Install**, open **Anemll Forge**, and follow **Step 5** below to download the open-source model weights directly on device (`~27.0 GB` on iPhone 17 Pro A19 Pro; `~28.4 GB` on iPhone 18 Pro / Duo A20 Pro).

### Option 2 — Build & Run from Source in Xcode

#### What You Need
- **iPhone:** **iPhone 17 Pro / 17 Pro Max (Apple A19 Pro, `h18p`)** or **iPhone 18 Pro / 18 Pro Max / Duo (Apple A20 Pro, `h19p`)** on **iOS 27.0+** *(earlier iPhones and iOS `< 27.0` are gated in the UI)*.
- **Free Storage on iPhone:** At least **~32 GB free** (~27.0–28.4 GB open-source model download + ~0.5–1.5 GB on-device CoreAI compile cache).
- **Mac:** Apple Silicon Mac with **Xcode 27.2 (`27B52`) or Xcode 27.3+** (iOS 27 CoreAI SDK).
- **Apple Developer Program Account:** Required to sign the iOS high-memory entitlements (`increased-memory-limit` and `extended-virtual-addressing`) onto your iPhone.

### Step 1 — Clone This Branch
```bash
git clone -b qwen4-35B --single-branch https://github.com/Anemll/anemll-forge.git anemll-forge-qwen4-35B
cd anemll-forge-qwen4-35B
```

### Step 2 — Open the Xcode Project
```bash
open research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj
```

### Step 3 — Configure Signing & Release Mode in Xcode
1. In the left navigator, click **`AnemllForge`** (blue project icon) → select the **`AnemllForge`** target → **Signing & Capabilities**:
   - Keep **Automatically manage signing** checked.
   - Pick your **Team** from the dropdown (`DEVELOPMENT_TEAM` is left blank in git).
   - Change **Bundle Identifier** from `com.anemll.forge` to your own unique ID (for example `com.<yourname>.anemllforge`) so Xcode can auto-provision it to your team.
   - Verify both high-memory entitlements are present (pre-configured in [`AnemllForge.entitlements`](research/qwen4/ios_qwen4_verify/AnemllForge/AnemllForge.entitlements)):
     - `com.apple.developer.kernel.increased-memory-limit` (`YES`)
     - `com.apple.developer.kernel.extended-virtual-addressing` (`YES`)
2. **Switch Build Configuration to Release** *(important—Debug builds run much slower)*:
   - Menu bar: **Product → Scheme → Edit Scheme… → Run → Info → Build Configuration → `Release`**.
3. Plug in your **iPhone 18 Pro / Pro Max** via USB, select it in Xcode's top device picker, and press **⌘R (Run)**.

### Step 4 — Trust Developer Certificate on iPhone (First Install Only)
- Ensure your iPhone is connected to **Wi-Fi** (iOS requires a quick online check to verify a developer profile).
- Open **Settings → General → VPN & Device Management → Apple Development → Trust**.

### Step 5 — Download Model Weights & First-Run Compile (On Device)
1. Open **Anemll Forge** on your iPhone.
2. Tap **Download Weights** to fetch the universal `.aimodel` + GGUF bundle directly from public Hugging Face repo **[`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)** (no HF account or token needed):
   - Runs **6× parallel workers** for CoreAI ANE bundle files and **6× parallel resumable HTTP `Range` streams** for large GGUFs.
   - Safe to pause or relaunch—downloads automatically resume where they left off.
   - **iPhone 17 Pro / 17 Pro Max (`h18p`):** Automatically fetches only the `126 MB` `shexp_all40_t6.aimodel` ANE bundle alongside shared GGUF/PLE/MTP weights (`~27.0 GB` total).
   - **iPhone 18 Pro / 18 Pro Max / Duo (`h19p`):** Fetches `p128` + `t6` + `shexp40` universal `.aimodel` bundles (`~28.4 GB` total).
   - **Optional Vision Adapter (`~450 MB`, all chips):** In **Weights**, tap **Download Vision Adapter** anytime to enable on-device CoreAI ANE image/camera/browser understanding (or remove it independently to reclaim storage).
3. Keep the app open for **~15–25 seconds** after download finishes while CoreAI compiles natively for your iPhone's chip and iOS version (`Mode-1` on A19 Pro; `Mode-2` on A20 Pro). Subsequent app launches load in **`< 1–3 seconds`**.
4. Wait for the green **`ANE h18p 40Sh`** (17 Pro) or **`ANE h19p 6L+40Sh`** (18 Pro / Duo) badge and **`Ready`** status, then tap **C11 SPSC Ring**, **Tetris HTML**, **2K/4K/8K Prefill**, or **Agent**—or type any prompt (**100% offline**, even in Airplane Mode).
   - *Note (A20 Pro `h19p`):* Your very first **2K** or **4K Prefill** compiles the 10 streamed `p128` ANE prefill chunks once (~90–120s); every 2K/4K prefill after that runs at full speed (`647–791 tok/s`). On **A19 Pro `h18p`**, 4K/8K prefill runs on Metal 4 NAX with **`0s`** extra compile (`431–456 tok/s` 4K, `396 tok/s` 8K).

> **Important — Clean Uninstall (Remove CoreAI Cache Before Deleting the App):**
> Before uninstalling **Anemll Forge** from your iPhone, open **Weights** in the app and tap **`Wipe All Weights & CoreAI Cache (Before Uninstall)`** (or **`Purge CoreAI Cache Only`** if you only want to clear compiled ANE binaries). CoreAI caches ~1–2 GB of compiled ANE binaries in `AIModelCache` keyed to the app's source bookmarks; wiping inside the app first deletes those entries cleanly while the bookmarks are still resolvable so iOS immediately reclaims 100% of storage.

<details>
<summary><strong>Optional: Build & Install via Terminal (xcodebuild + devicectl) & Troubleshooting</strong></summary>

#### Build & Install via CLI
Set `TEAM_ID` and `BUNDLE_ID` to your signing team and app identifier. Set `DEVICE` to the identifier shown by `xcrun devicectl list devices`.

```bash
cd research/qwen4/ios_qwen4_verify
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2

xcodebuild \
  -project AnemllForge.xcodeproj \
  -scheme AnemllForge \
  -configuration Release \
  -sdk iphoneos \
  DEVELOPMENT_TEAM="$TEAM_ID" \
  PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" \
  -derivedDataPath ./build_ios \
  build

# Find your connected iPhone UDID:
xcrun devicectl list devices

# Install onto iPhone:
xcrun devicectl device install app \
  --device "$DEVICE" \
  ./build_ios/Build/Products/Release-iphoneos/AnemllForge.app
```

#### Common Issues & Fixes
- **"Untrusted Developer" / cert cannot be verified:** Turn **Wi-Fi ON** on the iPhone, then trust the profile in **Settings → General → VPN & Device Management**.
- **2K/4K prefill error after reinstalling or updating iOS:** Anemll Forge automatically purges and rebuilds stale CoreAI cache entries (`AIModelCache`). If an amber **"CoreAI ANE cache needs rebuild"** banner appears, tap **Clear & Rebuild** (takes ~20s, does **not** re-download the 28.4 GB weights).
- **Low decode speed:** Make sure your Xcode Run scheme is set to **Release** (not Debug) and disconnect Xcode's debugger when benchmarking.
- **High-memory entitlement signing error:** Free Personal Teams cannot sign `increased-memory-limit`; use a paid Apple Developer Program team.

</details>

---

## Hybrid ANE + Metal 4 NAX GPU + CPU Accelerate + NVMe SSD Architecture (`v0.1.3`)

Qwen4-35B-A3B has **56.4B total parameters** (`35.9B` sparse MoE backbone + `20.5B` Engram PLE table)—nearly **5× larger** than an iPhone 18 Pro's 12 GB unified memory (`~6.44–6.98 GB` iOS app memory envelope). In `v0.1.3`, Anemll Forge distributes inference across **four hardware subsystems simultaneously** — **Dual ANE**, **Metal 4.0 NAX GPU**, **CPU Accelerate**, and **8-lane NVMe SSD streaming** — adapting the shared-expert backend, cache budget, and prefill schedule per session (see [where the work runs](research/qwen4/ios_qwen4_verify/README.md#where-the-work-runs)).

### Block-by-Block Decode & Speculative Verifier Workflow

![Qwen4-35B-A3B Decode and MTP5 Verifier Workflow: Block-by-Block ANE vs Metal 4 GPU Split](docs/images/qwen4_verifier_block_by_block.jpg)

### Long-Context Prefill: Zero-Copy Wavefront (`ANE ‖ GPU ‖ Accelerate ‖ NVMe`)

![4K Long-Context Prefill: 3-Engine Zero-Copy Wavefront ANE + Metal 4 GPU + NVMe](docs/images/qwen4_prefill_wavefront_detailed.jpg)

*(The diagrams above illustrate the original 6-layer ANE decode and 4K prefill pipeline; the table below reflects the full `v0.1.3` 4-subsystem architecture.)*

### `v0.1.3` Subsystem Distribution (Decode vs. Long-Context Prefill)

| Pipeline Stage | CoreAI ANE (`Mode-2 INT8`) | Metal 4.0 NAX GPU | CPU Accelerate (`SME2`) | NVMe SSD / Memory Strategy |
| --- | --- | --- | --- | --- |
| **Token Embed + 20.5B Engram PLE** | — | `L01` norm/conv/gate & injection | Concurrent PLE value projections (`16 MiB` scratch) | Clean `MAP_SHARED` `mmap` gather (`11.52 GB` `IQ4_NL`, `0 MB` dirty RAM) |
| **30× GDN Linear-Recurrent Mixers** | **Decode:** `6/30L` resident `t6` (`1L` experimental)<br>**Prefill:** **`30/30L`** streamed `p128+p32` w/ **batched surface transfers** | **Decode:** `24/30L` fused `simdgroup MMA`<br>**Prefill:** fused `mHC` + zero-copy handoff | — | Per-chunk ANE stream load/release in prefill (`0` memory spike) |
| **10× QSA Sparse Attention (`5K–64K` ctx)** | — | **`10/10L`** wider **256-dim QK / 64-key** NAX FlashAttention-2, paired queries & split decode | Final partial K/V projection tail block (overlapped) | Lazy demand-paged KV (`0 MB` wired unused; `22 MiB/1K` filled) + clean `MAP_SHARED` dense weights |
| **40× Shared Expert (`ShExp`)** | **Decode:** **`40/40L`** (`127 MB`, parallel w/ GPU MoE) when ANE selected<br>**Prefill:** optional **`p512` / `p3072`** (`180` calls vs `1,080`) | **Decode:** optional GPU shared experts (`Decode shared experts → GPU`)<br>**Prefill:** NAX GEMM fallback | — | Configurable per session; `p3072` cuts prefill ANE dispatch count by `83%` |
| **40× Routed MoE (`256` experts, top-8)** | — | **`40/40L`** fused gate/up + **packed 2-pass** NAX prefill & specialized grouped decode kernels | — | **Decode:** frequency-ranked SLRU + router-seeded hot experts + reactive cold-tail `MADV_FREE_REUSABLE` on memory pressure<br>**Prefill:** 2-pass ping-pong (`20.2 GB` vs `50.4 GB`, `557.7 MiB` zero-copy handoff) |
| **Speculative Drafter (`blk.40` MTP5 / exp. MTP11)** | — | **`100%`** adaptive draft + **compact `38.4 MiB` prompt-aware / retrieval draft head** + GPU argmax | — | Dedicated `216 MiB` (`128`-slot `Q4_K`) SLRU + HIT-expert overlap; exact remaining output & context budget enforcement |
| **Verification LM Head (`248K` vocab)** | — | **`100%`** `Q5_K` (`q4_mma_q5_K`) + 2-stage argmax | — | Clean `MAP_SHARED` `mmap` (`0 MB` dirty RAM) |

---

## Local Agentic Mode Architecture (`v0.1.3`)

![Anemll Forge v0.1.3-alpha Local Agent Mode: On-Device Qwen4-35B-A3B with 7.6 ms .q4state Prefix Restore, Live Web (HN + HF, arXiv, Weather, GitHub), Inline-Approved iOS Actions, and Auto-Compact](docs/images/anemll_forge_v013_local_agent.jpg)

Anemll Forge's optional **Agent Mode** runs a minimal, 100% on-device tool-calling loop directly on the Qwen4-35B-A3B hybrid engine — designed around **strictly static system prompts** and **`.q4state` prefix snapshots** so multi-step tool calls stay fast within a mobile context and memory budget.

```mermaid
flowchart LR
    U["User Prompt / Preset\n(AI Tech News, Weather, arXiv, GitHub)"] --> P{"Invariant .q4state\nPrefix Cache"}
    P -->|"HIT (~8–15 ms)"| R["Restore GDN + QSA KV +\nPLE + ANE GDN States"]
    P -->|"MISS (1st turn)"| C["Prefill Static System Prefix\n& Save .q4state"]
    C --> R
    R --> G["Qwen4-35B-A3B Turn\n(ANE + Metal 4 NAX + Accelerate)"]
    G -->|"tool_call JSON/XML"| D{"Local Swift Tool Kernel\n(Zero WKWebView)"}
    D --> W["web\nHN + HF Trending/Papers · arXiv\nOpen-Meteo · GitHub REST"]
    D --> I["ios\nDevice Info · Inline-Approved\nShortcuts & URLs"]
    D --> N["note / skill\nDocuments/agent/MEMORY.md\nProgressive Tool Docs"]
    W --> T["Tool Result Prefill\n(+ Auto-Compact @ 80% ctx)"]
    I --> T
    N --> T
    T --> G
    G -->|"Final Answer\n(Guaranteed Synthesis)"| UI["30 Hz Streaming Markdown\nClickable Source Pills → Modal Safari"]
```

- **Why it stays fast on mobile:** Dynamic fields (clock, battery, location) are **never** placed in the system prompt. That keeps the ~598-token system + tool-schema prefix byte-identical across sessions, enabling **`7.6 ms` `.q4state` restore** (vs `4.75 s` cold prefill) on iPhone 18 Pro Max.
- **Zero-captcha, zero-API-key live tools:** `🌐 AI Tech News` queries **Hacker News Algolia** (front-page AI/ML filter), **Hugging Face Trending Models**, and **Hugging Face Daily Papers** in parallel (~`0.6 s`), returning direct clickable URLs; GitHub URLs/repos use the **GitHub Public REST API** with branch listing and case-insensitive branch resolution; research queries route to the **arXiv API**.
- **Safety & persistence:** Potentially external iOS actions (`shortcut`, `open_url`) require inline tap-to-approve confirmation; links open in a native UIKit modal `SFSafariViewController` (preventing lingering audio after dismiss); chat transcripts persist to `Documents/agent/last_chat.json` across backgrounding; hitting 80% of the context window triggers fast extractive Auto-Compact (`~10 ms` prefix restore + compact summary).

---

## NVMe SSD Streaming Architecture & ANEMLL Dedup-MoE Algorithm

Running a **56.4B-parameter** MoE + Engram model inside an iPhone's `~6.44–6.98 GB` app memory limit requires eliminating redundant NVMe reads without starving iOS's memory subsystem. Anemll Forge combines two core techniques developed across our prior Flash-MoE work:

| 4K Prefill: ANEMLL Dedup-MoE (`0 ms` SSD Stall) | Decode: Exact-Slab Cache (`95–97%` Hit) |
| :---: | :---: |
| ![Prefill Load Once Reuse Across Tokens ANEMLL Dedup-MoE](docs/images/qwen4_ssd_prefill_simple.jpg) | ![Decode Keep Experts Hot Exact-Slab Cache Batch-Pinned Dedup](docs/images/qwen4_ssd_decode_simple.jpg) |

![NVMe SSD Streaming and ANEMLL Dedup-MoE Algorithm Detailed Architecture](docs/images/qwen4_ssd_dedup_moe_detailed.jpg)

### 1. ANEMLL Dedup-MoE Algorithm
First introduced and documented in our Flash-MoE fork **[`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp)** ([*Flash-MoE Layer-Major Dedup (SSD-streamed)*](https://github.com/Anemll/anemll-flash-llama.cpp/blob/master/docs/flashmoe-layer-major-dedup-single-sidecar.md), `--moe-prefill-layer-major`, plus resident Dedup-MoE & multi-bank micro-batch work in commits [`c7fcbb3`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/c7fcbb3) and [`eee53e2`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/eee53e2)):

- **Why naive MoE streaming collapses on mobile SSDs:** Processing a 4K prompt in small micro-batches or token-by-token triggers repeated random reads of the same routed experts (`4,067 tokens × 8 experts = 32,536` lookups per layer), multiplying SSD traffic by `5–16×` and stalling GPU compute.
- **Layer-Major Single-Pass Expert Deduplication (Prefill):** Anemll Forge runs long-context prefill (`T >= 1024`, up to `4,224` tokens) **one layer at a time across the entire prompt in a single pass**. For each layer, the Metal 4 router bucket-sorts all `T × 8` token-expert assignments by expert ID, reads each unique routed expert from NVMe **at most once per layer**, and executes grouped 32-token Metal 4 NAX GEMMs (`pso_moe_gu_nax` + `pso_moe_down_nax`) across every token routed to that expert. This collapses `32,536` random lookups/layer into a single sequential `~250 MB/layer` pass (`10.0 GB` total across all 40 layers, matching the `~3.1 s` NVMe sequential floor).
- **Batch-Pinned Deduplication (Decode / MTP5 Verifier, `T <= 6`):** During speculative verification of up to 6 tokens (`48` expert slots/layer), all unique expert IDs in the batch are deduplicated and pinned (`pinned[e] = pin_gen`) before cache lookup, guaranteeing each miss expert is fetched **once** per cycle and can never self-evict another expert needed by the same batch.

### 2. NVMe SSD Streaming & Exact-Slab Memory Architecture (`28.4 GB` Flash → `~5.7 GB` Active RAM)
- **Exact-Slab `4,800 MiB` ClassLRU/SLRU Expert Cache (Decode):** An `O(1)` 8-class frequency-weighted LRU cache (`CRF`, half-life `128` tokens, water-filled `86–159` slots/layer = `5,133` exact 256-byte-aligned slabs with zero padding waste) achieves **`95–97%` warm hit rates** on A20 Pro. Only the `3–5%` cache misses touch NVMe via 8-lane **`F_NOCACHE` `pread`**—bypassing iOS's unified buffer cache to prevent file-cache thrashing and Jetsam kills.
- **Dedicated `blk.40` MTP5 Pool (`216 MiB`):** A separate `128`-slot `Q4_K` ClassLRU pool serves the speculative drafter, overlapping GPU compute for cached HIT experts directly behind NVMe `pread` for rare misses.
- **Zero-Spike Borrowed-SLRU Ping-Pong Staging (Prefill):** Instead of allocating `~1.4 GB` of extra staging RAM for prefill, the engine temporarily borrows two `330 MiB` ping-pong expert banks (`660 MiB` total for `pf_slots[0/1]`) + scratch from the cold tail of the SLRU slab. An 8-lane `F_NOCACHE` thread pool streams layer `il + 1`'s experts into the background bank while CoreAI ANE + Metal 4 NAX compute layer `il` (**`0 ms` SSD I/O stall**), and releases borrowed pages back to iOS immediately via **`MADV_FREE_REUSABLE`** at `prefill_end`.
- **Zero-Dirty-RAM Clean `MAP_SHARED` `mmap`:** The `11.52 GB` `IQ4_NL` 20.5B Engram PLE n-gram table, `410 MB` `248K Q5_K` verification LM head, and `81 MB` `73K Q4_0` MTP draft head are demand-paged via clean `MAP_SHARED` `mmap`, adding **`0 MB` of dirty app footprint**.

---

## Verified Performance (iPhone A20/A19 Pro & Apple Silicon Mac)

### Apple A20 Pro (`h19p`, iPhone 18 Pro / 18 Pro Max / Duo, Mode-2 Bonded ANE, iOS 27.3)

Measured on physical **iPhone 18 Pro / Duo (`iPhone19,4`, A20 Pro `h19p`, iOS 27.3)** (`6L t6 GDN + 40L ANE ShExp` = `46 ANE calls/cyc`, `aneBondedCompileMode=2`):

| Workload | Cold / Warm Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **C11 Code (`n=128`, 16K ctx)** | **43.08 / 54.06 tok/s** | `70.6 ms` median cycle, `SLRU=96.5%`, `avail=1,036 MB`, exact tokens |
| **C11 Code (`n=64`, 32K ctx, `v0.1.4`)** | **30.00 / 39.96 tok/s** | `73.0 ms` median cycle, `avail=1,140 MB`, `pinExpertCache=off` (zero Jetsam) |
| **Tetris HTML5 (`n=256`)** | **54.52 / 64.64 tok/s** | `77.4 ms/cyc`, `87.7%` MTP5 accept (`5.06 tok/cyc`), exact HTML5 |
| **Technical Prose (`n=128`)** | **34.17 / 42.57 tok/s** | `71.0 ms/cyc`, `SLRU=96.9%`, `HeadWall=6.1 ms` |
| **4K Prefill (`4,067 tok`, Universal `.aimodel`)** | **791.14 tok/s** | `5.14 s`, `1,050` ANE calls, `thermal=nominal`, exact `FORGE-NAX-4096` (`b8c6325995af528a`) |

*(Also verified on iPhone 18 Pro Max `iPhone19,3` running iOS 27.2: **`646.61` cold / `662.75 tok/s` warm 4K prefill**, `thermal=nominal`, exact `FORGE-NAX-4096`; offline Agent `.q4state` prefix restore in **`7.6–29 ms`**.)*

### Apple A19 Pro (`h18p`, iPhone 17 Pro / 17 Pro Max, Mode-1 ANE, iOS 27.2)

Measured on physical **iPhone 17 Pro (`iPhone18,1`, A19 Pro `h18p`, iOS 27.2)** with the `v0.1.4` optimal A19 Pro split (**`0L ANE GDN + 40L Mode-1 ANE ShExp ‖ 40L Metal 4 NAX`**, `Q4H_DECODE_LAYER_VIEWS=1`, `0.25s` warm boot, `339 MB` wired / `6,104 MB` avail):

| Workload (`iPhone 17 Pro`, A19 Pro `h18p`) | Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **C11 Code (`n=64–128`, Cold / Warm)** | **19.4–24.3 / 33.0–36.7 tok/s** | `85.9–104.6 ms` warm cycle (`+17.3%` vs pure GPU via 40L ANE ShExp), `avail=973–1,010 MB` |
| **4K Prefill (`4,067 tok`, `16K ctx`)** | **430.7–455.9 tok/s** | `8.92–9.44 s`, `2.4×` lower energy vs 30L single-ANE, `avail=3.65–4.47 GB`, exact `FORGE-NAX-4096` |
| **8K Prefill (`8,034 tok`, `16K ctx`)** | **395.92 tok/s** | `20.29 s`, `-44%` energy vs 30L single-ANE, exact `FORGE-NAX-8192` (`0cc060cb111dddd5`) |

### MacBook Neo (`Apple A18 Pro h17p`, 8 GB RAM, Mode-1 ANE + Apple9 GPU + CPU AMX, macOS 27.4)

Measured on physical fanless **MacBook Neo (`Mac17,5`, Apple A18 Pro `h17p`, 8 GB unified RAM, 5-core Apple9 GPU, macOS 27.4)** out-of-the-box (`0L ANE GDN + 40L Mode-1 ANE ShExp` decode, `30L Mode-1 ANE p128 GDN + 40L CPU AMX ShExp + 10L CPU AMX QSA K/V + Apple9 GPU MoE` prefill, `KV8`, `96` MTP slots, `spin_us=0`, `preempt_prefetch=2`):

| Workload (`MacBook Neo`, 8 GB Streaming) | Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **4K Prefill (`4,067 tok`, `16K ctx`)** | **231.83 tok/s** | `17.54 s` (`+118.7%` vs `105.98 t/s` pure GPU), `930` ANE calls (`4.4 ms` host), single-pass `10.08 GB` SSD, `PASSKEY PASS` |
| **Tetris HTML5 (`n=128`, 3-run sustained)** | **12.70 / 12.35 / 11.87 tok/s** | `90.4%` MTP5 accept (`5.29 tok/cyc`), `HeadWall=25.2 ms`, `comp=205–444 MB`, zero swap cliff |
| **C11 Code (`n=128`, Cold / Warm)** | **9.53 / 9.64 tok/s** | `320 ms` warm med cycle (`10.83 tok/s` when `nominal`), `17.13 tok/s` short prefill (`+37.5%`), `HeadWall=26.3 ms` |
| **Technical Prose (`n=128`, Cold / Warm)** | **7.11 / 6.51 tok/s** | `350 ms` warm med cycle, `16.2–18.6 tok/s` short prefill, `<50 MB/run` swap across 8-run suite |

### Apple M5 Max (`h17c`, 40-core NAX GPU, 128 GB, Resident MoE + MTP7)

Measured on a physical **MacBook Pro M5 Max** in Resident mode (`-ane_layers 0 -mtp 7 -moe_cache_mib 24000 -max_ctx 65536`, warm runs, `thermal=nominal`, 60–75 s rests between runs, answers checked in every run):

| Prompt | Context | Prefill `FP16` KV | Prefill `KV8` (`-kv_fmt kv8`) |
| --- | ---: | ---: | ---: |
| **`prefill4k`** | 4,067 | **5,020–5,039 tok/s** | **5,127–5,151 tok/s** |
| **`prefill8k`** | 8,034 | **4,827–4,973 tok/s** | **4,877–5,074 tok/s** |
| **`prefill16k`** | 15,134 | **4,737–4,903 tok/s** | **4,993–5,062 tok/s** |
| **`prefill32k`** | 31,146 | **4,522–4,666 tok/s** | **4,653–4,782 tok/s** |
| **`prefill64k`** | 63,332 | **4,221–4,423 tok/s** | **4,519–4,566 tok/s** |

Decode right after these prompts runs at `185–334 tok/s` (`FP16` KV) and `236–290 tok/s` (`KV8`).

| Decode (511 tokens, `tok/s`) | `FP16` KV | `KV8` |
| --- | ---: | ---: |
| Tetris HTML5 (`16.7 ms` cycle) | **350–354** | 334–336 |
| JSON | **329** | 267–295 |
| Math proof | **267** | 225–288 |
| SQL | **242–257** | 229–236 |
| CSV data | **247** | 232–234 |
| C11 | **226** | 228–229 |
| Technical prose | **204** | 183–193 |
| Spanish | **162** | 155 |
| Travel plan | **142–146** | 128–144 |
| Story | **123–130** | 127–130 |

*(`FP16` KV is the default and the faster decode format; `KV8` is the faster prefill format and halves KV memory; `K8` sits between them (32K prefill `4,614–4,734 tok/s`). Sustained back-to-back runs throttle the GPU by up to 35% while `thermal=nominal` is still reported; see [`M5MAX_VS_SPLASH.md`](research/qwen4/M5MAX_VS_SPLASH.md).)*

### Apple M3 Ultra (`h15d`, 60-core Apple9 GPU, Resident MoE + MTP7)

Measured on physical **Mac Studio M3 Ultra (`h15d`, 60-core Apple9 GPU, `Q4H_M3U_OPT=1`)** in Resident mode (`-ane_layers 0 -mtp 7 -moe_cache_mib 24000 -max_ctx 65536`, `FP16` KV, `RUN2_WARM`, `thermal=nominal`, `0.00–0.07 GB` SSD read):

| Prompt | Context | Prefill Speed | Prefill Time | Decode Speed (`med_cyc`) | Passkey |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`tetris_ui`** | 31 | **730.2 tok/s** | `42.5 ms` | **334.1 tok/s** (`20.5 ms`) | — |
| **`tetris`** | 59 | **847.9 tok/s** | `69.6 ms` | **307.7 tok/s** (`20.9 ms`) | — |
| **`c11`** | 62 | **874.7 tok/s** | `70.9 ms` | **160.3 tok/s** (`19.0 ms`) | — |
| **`prefill2k`** | 3,236 | **2,442.7 tok/s** | `1.32 s` | **241.8 tok/s** (`22.6 ms`) | **PASS** |
| **`prefill4k`** | 4,067 | **2,475.5 tok/s** | `1.64 s` | **245.1 tok/s** (`22.7 ms`) | **PASS** |
| **`prefill8k`** | 8,034 | **2,443.0 tok/s** | `3.29 s` | **284.7 tok/s** (`23.0 ms`) | **PASS** |
| **`prefill16k`** | 15,134 | **2,416.3 tok/s** | `6.26 s` | **231.9 tok/s** (`23.4 ms`) | **PASS** |
| **`prefill32k`** | 31,146 | **2,400.5 tok/s** | `12.98 s` | **203.7 tok/s** (`24.0 ms`) | **PASS** |
| **`prefill64k`** | 63,332 | **2,373.2 tok/s** | `26.69 s` | **200.8 tok/s** (`24.0 ms`) | **PASS** |

*(KV8 4K verified with exact `token_hash=19d0bf9efcf28e9c` and `PASSKEY PASS`: `2,383 t/s` cold prefill, `235.0 t/s` decode; `Q4H_M3U_OPT=0` parity verified with identical `token_hash`.)*

### Apple M1 Max (`h13c`, 32-core Apple7 GPU, 64 GB, Resident MoE + MTP7)

Measured on physical **MacBook Pro 16" M1 Max (`h13c`, 32-core Apple7 GPU, 400 GB/s peak / 314.7 GB/s measured read, macOS 27.2.1, 94W AC, `thermal=nominal`)** in Resident mode (`-ane_layers 0 -mtp 7 -moe_cache_mib 24000 -max_ctx 65536`, matched against Inco Splash on the exact same `IQ2_S` model; full report in [`M1MAX_VS_SPLASH.md`](research/qwen4/M1MAX_VS_SPLASH.md)):

| Prompt | Context | Forge `FP16` Prefill | Forge `KV8` Prefill | Splash Prefill (`INT8`) | Forge `FP16` / `KV8` Decode | Splash Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tetris`** (512 tok) | 59 | 292.7 tok/s | 290.9 tok/s | — | **144.7 / 151.4 tok/s** | 116.2 tok/s |
| **`c11`** (512 tok) | 62 | 286.3 tok/s | 296.0 tok/s | — | **91.9 / 91.0 tok/s** | 80.7 tok/s |
| **`json`** (512 tok) | 69 | 282.8 tok/s | 285.5 tok/s | — | **145.0 / 139.5 tok/s** | 113.5 tok/s |
| **`math`** (512 tok) | 50 | 265.5 tok/s | 265.4 tok/s | — | **108.8 / 109.0 tok/s** | 112.6 tok/s |
| **`prose`** (512 tok) | 80 | 313.3 tok/s | 315.9 tok/s | — | **84.7 / 87.5 tok/s** | 81.4 tok/s |
| **5-prompt short avg** | — | — | — | — | **115.0 / 115.7 tok/s** (`+14.7%`) | 100.9 tok/s |
| **`prefill4k`** | 4,067 | **946.8 tok/s** | **1,011.1 tok/s** (`+87%`) | 540.2 tok/s | **115.9 / 121.7 tok/s** (`PASS`) | 99.9 tok/s |
| **`prefill8k`** | 8,034 | **940.7 tok/s** | **966.2 tok/s** (`+88%`) | 515.2 tok/s | **133.1 / 142.9 tok/s** (`PASS`) | 70.9 tok/s |
| **`prefill16k`** | 15,134 | **897.0 tok/s** | **933.1 tok/s** (`+90%`) | 491.9 tok/s | **138.0 / 121.5 tok/s** (`PASS`) | 70.1 tok/s |
| **`prefill32k`** | 31,146 | **901.0 tok/s** | **910.9 tok/s** (`+94%`) | 469.1 tok/s | **121.5 / 98.4 tok/s** (`PASS`) | 88.8 tok/s |

*(Run2 warm shown; `PASSKEY=OK` 16/16 across FP16 & KV8. Non-resident SLRU streaming also verified: M1 Base 8 GB sim `47.6 tok/s` `tetris`, M1 Pro 16 GB sim `743.5 tok/s` 4K prefill + `PASSKEY=OK`; **Apple Vision Pro M2 `h14g.n301`** live-verified at **`18.39 tok/s`** warm C11 decode / **`114.0 tok/s`** 2.8K prefill / `0.32 s` boot with `4096 MiB` SLRU (`5.00 GB` preset), plus Vision OCR & Agent Mode.)*

### Native CoreAI ANE INT8 Vision Adapter (`v0.2.2–v0.2.3`, 100% ANE-Placed, `mean_cos = 0.99885` vs FP32)

| Device (Chip / ANE Mode) | `n256` (64 tok) | `n576` (144 tok) | `n1024` (256 tok) | Comparison & Notes |
| --- | ---: | ---: | ---: | --- |
| **Apple M6 (`h18g`, Mode-2)** | **`14.10 ms`** | **`43.57 ms`** | **`111.72 ms`** (`124.5 ms` full) | **`1.85–3.84×` faster** than MPS FP16 (`54.1 / 104.3 / 206.2 ms`); end-to-end OCR `93.1 tok/s` decode |
| **Apple M4 Pro (`h16s`, Mode-1)** | **`24.27 ms`** | **`84.15 ms`** | **`197.20 ms`** (`209.1 ms` full) | **`1.42–3.00×` faster** & **`91–180×` less RAM** (`10.6–23.5 MB` vs `1.9–2.1 GB`) than M4 Pro 20-core GPU (`cos=0.9995`) |
| **Apple M1 Max (`h13c`, Mode-0)** | **`43.3 ms`** | **`128.9 ms`** | **`317.7 ms`** (`412.3 ms` cold 1st) | **`32%` faster** than M1 Max GPU at `n256` (`5.1×` faster cold 1st `n1024`, `-340 MB` RAM, `cos=0.9996`); end-to-end OCR `97.2 tok/s` decode |
| **iPhone Duo (`h19p`, A20 Pro, Mode-2)** | — | — | **`205.7 ms`** (full) | End-to-end OCR: Prefill `88.6 t/s`, Decode `22.06 t/s` (`MTP5 4.14 t/c`), `RAM=3.07 GB`, 100% exact OCR |
| **iPhone 17 Pro (`h18p`, A19 Pro, Mode-1)** | — | — | `342.6 ms` pre-opt (`1.90×` pipelined iOS opt) | End-to-end OCR (`iOS 27.4`): Prefill `47.1 t/s`, Decode `11.39 t/s` (`MTP5 4.40 t/c`), `RAM=3.42 GB`, 100% exact OCR |

### Key Project & Research Files
- **Xcode Project (iOS `AnemllForge` & macOS `AnemllForgeMac`):** [`research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj`](research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj)
- **SwiftUI App, Vision Runtime, OpenAI Server, Gmail Connector & Local Agent Kernel:** [`Qwen4VisionEncoder.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/Qwen4VisionEncoder.swift), [`export_qwen4_vision_coreai.py`](research/qwen4/export_qwen4_vision_coreai.py), [`HybridEngine.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift), [`OpenAIServer.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/OpenAIServer.swift), [`HardwareProfile.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/HardwareProfile.swift), [`HybridChatView.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/HybridChatView.swift), [`Qwen4AgentKernel.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/Qwen4AgentKernel.swift), [`GmailConnector.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/GmailConnector.swift), [`AgentTaskScheduler.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/AgentTaskScheduler.swift), [`ChatStream.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/ChatStream.swift), [`MTPDraftBudget.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/MTPDraftBudget.swift), [`ModelDownloader.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/ModelDownloader.swift)
- **Standalone Metal 4 NAX + ClassLRU + Resident MoE + NVMe Engine:** [`qwen4_m6_hybrid_engine.mm`](research/qwen4/m6_ane/qwen4_m6_hybrid_engine.mm), [`q4_metal4_full.inc.mm`](research/qwen4/m6_ane/q4_metal4_full.inc.mm), [`q4_dense_kernels.metal`](research/qwen4/m6_ane/q4_dense_kernels.metal), [`q4_moe_kernels.metal`](research/qwen4/m6_ane/q4_moe_kernels.metal)
- **Hugging Face Weights Bundle:** [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)
- **Optimization, Benchmark & Expert-Prefetch Studies:** [`RELEASE_NOTES_v0.2.6.md`](docs/RELEASE_NOTES_v0.2.6.md), [`RELEASE_NOTES_v0.2.5.md`](docs/RELEASE_NOTES_v0.2.5.md), [`V025_OPTIMIZATIONS.md`](research/qwen4/V025_OPTIMIZATIONS.md), [`TECHNIQUES.md`](docs/TECHNIQUES.md), [`GPU_PROFILING.md`](research/qwen4/GPU_PROFILING.md), [`profile_mac_gpu.sh`](research/qwen4/profile_mac_gpu.sh), [`M6_C_OPTIMIZE.md`](research/qwen4/M6_C_OPTIMIZE.md), [`M1MAX_VS_SPLASH.md`](research/qwen4/M1MAX_VS_SPLASH.md), [`M5MAX_VS_SPLASH.md`](research/qwen4/M5MAX_VS_SPLASH.md), [`SHARED_EXPERTS_ANE_VS_GPU_STUDY.md`](docs/SHARED_EXPERTS_ANE_VS_GPU_STUDY.md), [`HISTORY.md`](HISTORY.md), [`research/qwen4/ios_qwen4_verify/README.md`](research/qwen4/ios_qwen4_verify/README.md), [`OPTIMIZATIONS_SINCE_0.1.2.md`](research/qwen4/ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md), [`DUO_BENCHMARK.md`](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md), [`TETRIS_012_VS_013.md`](research/qwen4/ios_qwen4_verify/TETRIS_012_VS_013.md), [`research/qwen4/expert_prefetch/`](research/qwen4/expert_prefetch/), [`PROVENANCE_AND_AUDIT.md`](research/qwen4/PROVENANCE_AND_AUDIT.md)

---

## Profiling & Submitting Mac GPU Results

Want to benchmark your Apple Silicon Mac (M5 Ultra, M5 Max, M5, M6, M3 Ultra, M1 Max, etc.) and help tune kernel dispatches for your hardware? Use the standardized GPU profiling script [`research/qwen4/profile_mac_gpu.sh`](research/qwen4/profile_mac_gpu.sh) and full human + AI agent guide [`research/qwen4/GPU_PROFILING.md`](research/qwen4/GPU_PROFILING.md).

### 1. Run the Profiler
```bash
# Standardized Release Speed Card (clean uninstrumented decode c11/tetris/prose/math + 4K/16K/32K/64K FP16 & KV8, emits RELEASE_CARD.md):
./research/qwen4/profile_mac_gpu.sh --build --release

# Full kernel-profiling suite (builds cache-safe Release AnemllForgeMac, runs clean FP16/KV8 decode + 4K/16K/32K/64K prefill + isolated GPU stage profiles):
./research/qwen4/profile_mac_gpu.sh --build --qsa-rep

# Or reuse a verified cache-safe AnemllForgeMac build (no silent /Applications fallback):
./research/qwen4/profile_mac_gpu.sh --app /path/to/AnemllForgeMac.app --verified-commit <sha> --verified-sha256 <hex>

# Fast ~2-minute smoke profile (skips 64K & prose/tetris):
./research/qwen4/profile_mac_gpu.sh --build --quick
```

Every run writes a timestamped folder `forge_profile_<chip>_<timestamp>/` containing two **privacy-sanitized** files (automatically scrubbing `/Users/<name>` paths and omitting hostnames/usernames):
- **`profile_results.json`** (`schema_version: 1`) — structured decode, prefill, `PASSKEY`, 40-layer verify `by_T`, 1-step MTP drafter µs, GPU busy/idle gap, and 4K/64K prefill stage metrics.
- **`SUMMARY.md`** — human-readable Markdown tables plus an embedded collapsible copy of `profile_results.json`.

### 2. Submit Results
- **GitHub Issue (1 command via `gh`, or add `--submit` to the command above):**
  ```bash
  gh issue create -R Anemll/anemll-forge \
    --title "GPU Profile: $(sysctl -n machdep.cpu.brand_string) @ $(git rev-parse --short HEAD)" \
    --body-file ./forge_profile_*/SUMMARY.md
  ```
- **GitHub Gist (best for X / Discord replies):**
  ```bash
  gh gist create ./forge_profile_*/SUMMARY.md ./forge_profile_*/profile_results.json
  ```
- **Browser / PR / Email:** Paste `SUMMARY.md` into a [new GitHub Issue](https://github.com/Anemll/anemll-forge/issues/new), attach `profile_results.json`, or open a PR adding `results/profiles/<chip>_<cores>c_<ram>gb_<sha>.json`.

See [`research/qwen4/GPU_PROFILING.md`](research/qwen4/GPU_PROFILING.md) for thermal/power guidelines, the full JSON schema, and a copy-pasteable runbook for autonomous AI coding agents.

---

## Known Preview (`v0.2.x`) Limitations

- **Supported Hardware & OS:** Supports **iPhone 15 Pro Max (`A17 Pro`)**, **iPhone 17 Pro / Pro Max (`A19 Pro`)**, **iPhone 18 Pro / Pro Max / Duo (`A20 Pro`)**, **iPad Pro (`M1 / M2 / M4 / M5`)** on **iOS/iPadOS 27.0+**, **Apple Vision Pro (`M2`, `visionOS 27.0+` via iPad compatibility)**, and **Apple Silicon Macs (`M1 / M1 Pro / M1 Max / M1 Ultra`, `M2 / M2 Pro / M2 Max / M2 Ultra`, `MacBook Neo A18 Pro 8 GB`, `M3 Ultra`, `M4 Pro`, `M5`, `M5 Max`, `M6`)** on **macOS 27.0+** using universal `.aimodel` bundles compiled natively on-device (or pure Metal 4 NAX / GPU on M1, M2, M3 Ultra & M5 Max, with Mode-0 H13/H14 ANE Vision on M1/M2).
- **Download Footprint (`~27.0–28.4 GB`):** Includes the `11.52 GB` `IQ4_NL` Engram PLE table, `13.39 GB` `IQ2_S` routed MoE backbone, `1.58 GB` `Q4_K` MTP5 drafter, `0.51 GB` `small_weights.bin`, and `0.13 GB` (`h18p`) or `1.54 GB` (`h19p`) of universal CoreAI ANE `.aimodel` bundles.
- **Thermal & Long-Session Variance:** Sustained cold decode after very long prompts and thermal throttling under back-to-back long mobile prefills remain active areas of optimization.

---

## Acknowledgements & Upstream Work

Anemll Forge `v0.2.1` builds on prior ANEMLL research and the open-source projects, models, quantizations, and kernel implementations of the following teams and contributors:

- **GGML / `llama.cpp` — [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp):** Foundational open-source LLM inference ecosystem (MIT). Our original Flash-MoE / SSD-streamed MoE and Layer-Major Dedup work was built and validated on `llama.cpp` (`Anemll/anemll-flash-llama.cpp`), and our standalone Metal 4 runtime relies directly on the GGUF container specification, `IQ2_S` / `IQ4_NL` / `Q4_K` / `Q5_K` / `Q4_0` quantization formats, and Metal dequantization & matrix-kernel design patterns influenced by `llama.cpp` and `ggml`.
- **Prior ANEMLL Projects — [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp), [`Anemll/anemll`](https://github.com/Anemll/anemll), & [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge):** Prior ANEMLL Flash-MoE NVMe SSD streaming, Layer-Major Dedup-MoE, ClassLRU/SLRU expert caching, CoreAI/ANE conversion workflows, and hybrid ANE + GPU execution research.
- **Qwen Team (Alibaba Cloud) — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):** Base 56.4B hybrid Gated DeltaNet + QSA Sparse Attention + MoE + Engram PLE + Multi-Token Prediction (MTP) architecture and weights (Apache-2.0).
- **ISTA-DASLab — [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):** High-accuracy 2.75 bpw GSQ-RCO mixed-precision `IQ2_S` quantization (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, commit `5ad37d06`) (Apache-2.0).
- **Unsloth — [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):**
  - `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`11.52 GB`, `11,520,258,240` bytes): `IQ4_NL` quantization of the 20.5B Engram (`PLE`) n-gram table, clean-`mmap` streamed on iPhone and Mac.
  - `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`1.58 GB`, `1,578,429,920` bytes, Dec 7 standalone release, commit `252c8a4e`): `blk.40` Multi-Token Prediction (`MTP5`) speculative drafter — used directly for the `Q4_K` Metal 4 drafter MoE pool (`216 MiB` SLRU) and as the precision source for the matched `blk.40` dense/mHC/router/QSA/ShExp weights in `small_weights.bin` (Apache-2.0).
- **Salvatore Sanfilippo (`antirez`) — [`antirez/ds4`](https://github.com/antirez/ds4) & [`antirez/qwen4-35b-a3b-gguf`](https://huggingface.co/antirez/qwen4-35b-a3b-gguf):** Reference Qwen4-35B-A3B model details (`ds4`) and BF16/Q4_K reference checkpoint (`8afcea34`) used for numerical parity verification.
- **Apple CoreAI & Metal 4:** This is an independent ANEMLL research project; no endorsement by Apple, Qwen, Alibaba Cloud, ISTA-DASLab, Unsloth, or any upstream author is claimed.

---

## License & Third-Party License Separation

| Component | License | Notes |
| --- | --- | --- |
| **Anemll Forge source code & documentation** (SwiftUI iOS app, CoreAI ANE bridge/exporters, standalone Metal 4 NAX kernels, C++/ObjC++ hybrid runtime, scripts, and docs in this repository) | **[MIT License](LICENSE)** | Independently authored by ANEMLL contributors. |
| **Qwen4-35B-A3B base model & derived quantized weights** (`Qwen/Qwen4-35B-A3B`, ISTA-DASLab GSQ-RCO `IQ2_S` GGUF, Unsloth `IQ4_NL` Engram PLE & `Q4_K` MTP GGUFs, and CoreAI ANE `.aimodelc` exports derived from Qwen4 weights) | **Apache License 2.0** | Retain upstream Apache-2.0 licenses, notices, and redistribution terms; **not** relicensed under MIT. |
| **GGUF container & quantization format specifications** (`ggml`) | **MIT License** | Retain respective upstream copyright notices. |

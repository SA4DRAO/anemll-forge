# Speed of every serving branch, same benchmark (2026-12-12)

M6 Mac mini 32 GB, Ultimate-Heretic 27B (`ultimate_gptq_kv8`), 128K context, greedy, thinking off, localhost on a
private port with no other clients. `bench.py` here; raw results in the JSON files. Code and prose are the mean of two
runs of 400 and 300 tokens; the long-prompt columns are single runs of a 17,856-token prompt. "Repeat" is the same
long prompt sent again after one unrelated request.

| Branch | Commit | Code tok/s | Prose tok/s | Accepted (code / prose) | Long prompt, first read | Repeat, prefill |
|---|---|---|---|---|---|---|
| `main` | 703131e | 56.4 | 22.3 | 83% / 23% | 66.1 s | 65.1 s |
| `fix/snapshot-restore` | 1fcbe92 | 59.0 | 22.3 | 83% / 23% | 65.1 s | 64.5 s |
| `feat/cancel-on-disconnect` | b9308d2 | 58.5 | 22.6 | 83% / 23% | 65.0 s | 64.8 s |
| `integration/best` | c50b1dd | 59.0 | 22.8 | 83% / 23% | 65.1 s | 64.8 s |
| `feat/prompt-disk-cache` (disk tier on) | af7d345 | 58.9 | 22.8 | 83% / 23% | 65.6 s | 0.6 s |
| `feat/mtp-drafter` (MTP drafter on the GPU) | 5c46096 | 24.0 | 16.5 | 37% / 20% | 65.8 s | 64.6 s |
| `feat/gpu-drafter-bench`, drafter on Neural Engine | c52abb2 | 59.2 | 22.7 | 83% / 23% | 64.9 s | 65.3 s |
| `feat/gpu-drafter-bench`, drafter on GPU | c52abb2 | 44.2 | 17.2 | 83% / 23% | 66.6 s | 65.7 s |

## Reading it

- `main`, `fix/snapshot-restore`, `feat/cancel-on-disconnect`, `integration/best` and the Neural Engine run of
  `feat/gpu-drafter-bench` share one decode path. Their spread (56-59 tok/s on code) is run-to-run noise, not a gain.
- `feat/prompt-disk-cache` changes one thing: a prompt pushed out of memory comes back from disk (0.6 s instead of 65 s;
  the entry was 0.73 GB, written in 0.4 s). It stores conversations on disk and is off unless `PROMPT_DISK_DIR` is set.
- `feat/mtp-drafter` is much slower: about 24 tok/s on code, and about 10 tok/s after a long prompt.
- A GPU drafter is about 25% slower than the Neural Engine drafter on short prompts, and slower still on long ones.
- `feat/cancel-on-disconnect` once dropped a waiting request (see `../heretic_2026-12-12`); this benchmark sends one
  request at a time and does not exercise that.

## Branches with nothing to measure

- `feat/gptq-free-done`: quantization tooling; no change to the server.
- `exp/neuron-atlas`: experiments and results; its server is `main`'s. Looping results are in
  `experiments/neurons/results/`.
- `wip/box-snapshot-2026-11-04`, `backup/gpu-drafter-bench-stacked`: notes and a backup.
- `feat/idle-work` (added later): background-priority requests and `scripts/idle_worker.py`, on top of
  `fix/snapshot-restore`; no change to decode speed expected, not re-measured in this table.

# Using idle server time (2026-12-12)

M6 Mac mini 32 GB, Ultimate-Heretic 27B (`ultimate_gptq_kv8`), 128K context, DFlash2 drafter.

## Background jobs

A request with `"priority": "background"` waits for other requests and ends with `finish_reason: "preempted"` when one
arrives. `scripts/idle_worker.py` runs a folder of prompts this way, only after the server has been idle (default
10 min). `/health` gained `waiting` and `idle_s`.

```bash
python scripts/idle_worker.py ~/forge-jobs --review scripts/*.py
```

Checked on the model: a question sent 12 s into a review job was answered in 1 s; the job was preempted and finished
on the next attempt (747 tokens in 29 s).

Limits: a job's prefill is not interrupted (about 65 s for an 18k prompt), and a job replaces the server's prompt
cache, so the next request after it reads its whole prompt again. Jobs only write text; nothing is executed. The model
is a small quantized one: check its findings before acting on them.

## Copy drafting (prompt lookup): tried, not kept

Drafting from the earlier occurrence of the last N tokens instead of DFlash2, greedy, one run each (tok/s):

| Case | off | N=6 | N=10 | N=16 |
|---|---|---|---|---|
| Rewrite a file with a rename | 66.0 | 63.5 | 67.0 | 65.4 |
| Quote functions back | 58.9 | 62.1 | 61.7 | 59.9 |
| New code | 58.2 | 53.3 | 56.8 | 56.9 |
| Prose | 21.4 | 21.4 | 21.4 | 25.6 |

The differences are about the size of run-to-run noise (prose at N=16 copied nothing and still differs). DFlash2
already accepts 99% of drafts on file rewrites. With 8 tokens per verify call of about 110 ms, one request cannot go
much past 70 tok/s, so repetitive text has little left to gain; prose (23% accepted) is where the headroom is.

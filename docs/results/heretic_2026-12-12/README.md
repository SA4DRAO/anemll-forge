# Ultimate-Heretic 27B server, speed and concurrency (2026-12-12)

M6 Mac mini, 32 GB. Core AI target `ultimate_gptq_kv8` (build on an external SSD), 128K context, DFlash2 drafter on
the Neural Engine. Requests sent through a Tailscale `serve` HTTPS proxy, greedy (temperature 0), thinking off.
Each figure is a single run. The server code was `integration/best` for the single-user table and
`fix/snapshot-restore` for the concurrency results; the two differ only in cancel-on-disconnect.

## Single user

| Case | Prompt / generated tokens | Prefill | Decode | Accepted drafts | Time to first token |
|---|---|---|---|---|---|
| Code | 31 / 400 | 6.5 s (first request after start) | 51.4 tok/s | 83% | 6.7 s |
| Prose | 25 / 299 | 0.4 s | 19.1 tok/s | 23% | 0.7 s |
| Long prompt, cold | 17876 / 200 | 68.2 s (262 tok/s) | 27.4 tok/s | 37% | 68.6 s |
| Same prompt again | 17876 / 200 | 0.1 s (17869 cached) | 27.1 tok/s | 36% | 0.3 s |

Per draft cycle: verify 106-113 ms, draft 16-22 ms, everything else about 3 ms.

## Concurrency (one request at a time)

- A 22-token request sent 1 s after a 400-token one: first token after 11.5 s.
- A 17876-token prompt, repeated after one unrelated request: 0 tokens reused, first token after 67.0 s
  (69.9 s the first time).
- A client that gave up after 20 s on a 17885-token prompt: its retry reused 17878 tokens, first token after 46.5 s.

## Cancel-on-disconnect

With `integration/best`, one queued request was abandoned as "client disconnected" while its client was still
waiting. 36 repeats of the same pattern did not reproduce it. Cause unknown; the server runs without the feature.

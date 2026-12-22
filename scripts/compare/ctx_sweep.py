"""Context-length sweep through an OpenAI-compatible server (Forge Qwen or scripts/muse_server.py), drafter on.

Per size and round: the document goes in the system message with a unique first line, so the first request reads it
cold (prefill) and the second reuses it from the server's prefix cache. Two long replies per size:
  summary  ~300-word summary (free prose, low draft acceptance)
  copy     the document's first paragraphs copied verbatim (repetitive, high acceptance)
Timings come from the server's own log line for each request (prefill / decode inside the engine).

  python ctx_sweep.py --model-name qwen --port 8799 --log <server log> --think off --out ctx_sweep.jsonl
  python ctx_sweep.py --model-name muse --port 8772 --log <server log> --think low --out ctx_sweep.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from muse_long_test import haystack_text  # noqa: E402  (this repo's own source and docs, deterministic)

TASKS = {
    "summary": "Summarize the document above in about 300 words of plain prose.",
    "copy": "Copy the first 400 words of the document above exactly, word for word, with no comments.",
}


def run(a, doc, task, rnd, n_target):
    body = {"model": a.model_name, "max_tokens": a.n, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": TASKS[task]}],
            "chat_template_kwargs": {"enable_thinking": a.think != "off"}}
    if a.think != "off":
        body["reasoning_effort"] = a.think
    log = Path(a.log)
    n0 = len(log.read_text(errors="ignore").splitlines())
    t0, usage, chars, fin = time.time(), None, 0, None
    rq = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                {"content-type": "application/json"})
    with urllib.request.urlopen(rq, timeout=7200) as resp:
        for l in resp:
            if not l.startswith(b"data: ") or b"[DONE]" in l:
                continue
            d = json.loads(l[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                chars += len((c.get("delta") or {}).get("content") or "")
                fin = c.get("finish_reason") or fin
    wall = time.time() - t0
    for _ in range(20):  # the log line is written just after the stream ends
        lines = [x for x in log.read_text(errors="ignore").splitlines()[n0:] if "] prompt " in x and " gen " in x]
        if lines:
            break
        time.sleep(0.5)
    ll = lines[-1] if lines else ""
    m = re.search(r"prompt (\d+) \(cached (\d+), prefill (\d+) in ([\d.]+)s\).*?gen (\d+) in ([\d.]+)s \(([\d.]+) tok/s", ll)
    tpc = re.search(r"([\d.]+) tok/(?:check|verify)", ll)
    msc = re.search(r"ms/cycle ([\d.]+)", ll)
    think = re.search(r"think (\d+)", ll)
    if not m:
        raise SystemExit(f"no log line for {task} at {n_target}: {ll[-200:]!r}")
    gen, dec = int(m[5]), float(m[6])
    k = float(tpc[1]) if tpc else None
    row = dict(model=a.model_name, think=a.think, task=task, size=n_target, round=rnd,
               prompt_tokens=int(m[1]), cached=int(m[2]), prefilled=int(m[3]), prefill_s=float(m[4]),
               prefill_tok_s=round(int(m[3]) / float(m[4]), 1) if int(m[3]) > 1000 else None,
               gen_tokens=gen, think_tokens=int(think[1]) if think else 0, decode_s=dec, tok_s=float(m[7]),
               tok_per_check=k, ms_per_check=float(msc[1]) if msc else (round(1000 * dec / (gen / k), 1) if k else None),
               answer_chars=chars, finish=fin, wall_s=round(wall, 1), log_line=ll[-400:])
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print({x: row[x] for x in ("task", "size", "round", "prefilled", "prefill_tok_s", "gen_tokens", "think_tokens",
                               "tok_s", "tok_per_check", "ms_per_check", "answer_chars", "finish")}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--think", default="off")
    ap.add_argument("--sizes", default="1000,4000,16000,32000,64000,120000")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--chars-per-token", type=float, default=3.05, help="document chars per target token (Qwen tokenizer; Muse gets about 8%% fewer tokens from the same text)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    hay = haystack_text(int(max(sizes) * a.chars_per_token * 1.2))
    for rnd in range(1, a.rounds + 1):
        for n in sizes:
            doc = f"Run {a.model_name}-{n}-{rnd}-{time.time_ns()}.\nHere is a document:\n\n" + hay[:int(n * a.chars_per_token)]
            for task in TASKS:   # summary reads the document cold; copy reuses it from the prefix cache
                run(a, doc, task, rnd, n)


if __name__ == "__main__":
    main()

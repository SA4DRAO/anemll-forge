#!/usr/bin/env python3
"""Run queued prompts on the local server while nobody else is using it.

    python scripts/idle_worker.py QUEUE                       # works through QUEUE/*.md, then waits for more
    python scripts/idle_worker.py QUEUE --review scripts/*.py # first queues one review job per file

Each QUEUE/NAME.md is one prompt; QUEUE/_system.md, if present, is the system prompt of all of them (a shared prefix
is read once while nothing else runs). The answer goes to QUEUE/done/NAME.md and the job is removed. Requests are
sent as "background": the server makes them wait for other requests and cuts them short when one arrives; the job
then stays queued. Jobs only produce text. Nothing the model writes is executed."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

REVIEW = ("Review this file for wasted time or wasted tokens: repeated work, avoidable prefill, needless copies, "
          "poor cache reuse. List at most five findings, most valuable first, each with the line's code, why it "
          "costs, and the fix. Say so if there is nothing worth changing.\n\nFile: {name}\n\n```\n{text}\n```\n")


def get(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"content-type": "application/json"}),
                                timeout=timeout) as r:
        return json.load(r)


def jobs(queue):
    return sorted(f for f in queue.glob("*.md") if not f.name.startswith("_"))


def run(queue, job, base, max_tokens, think):
    """True when the job is finished (answer written, job removed); False leaves it queued."""
    system = queue / "_system.md"
    messages = [{"role": "system", "content": system.read_text()}] if system.exists() else []
    messages.append({"role": "user", "content": job.read_text()})
    r = get(base + "/v1/chat/completions", {"messages": messages, "priority": "background", "max_tokens": max_tokens,
                                            "chat_template_kwargs": {"enable_thinking": think}}, timeout=3600)
    c = r["choices"][0]
    if c["finish_reason"] == "preempted":
        return False
    (queue / "done").mkdir(exist_ok=True)
    note = "" if c["finish_reason"] == "stop" else f"\n\n[cut off: {c['finish_reason']}]\n"
    (queue / "done" / job.name).write_text((c["message"].get("content") or "") + note)
    job.unlink()
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--idle", type=float, default=600, help="seconds without other requests before starting a job; "
                    "a job replaces the server's prompt cache, so the next request after it reads its prompt again")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--think", action="store_true", help="let the model reason first (more tokens, slower)")
    ap.add_argument("--once", action="store_true", help="stop when the queue is empty")
    ap.add_argument("--review", nargs="+", type=Path, default=[], metavar="FILE", help="queue a review of each file")
    a = ap.parse_args()
    a.queue.mkdir(parents=True, exist_ok=True)
    for f in a.review:
        (a.queue / f"review-{f.name}.md").write_text(REVIEW.format(name=f, text=f.read_text()))
    while True:
        todo = jobs(a.queue)
        if not todo and a.once:
            return
        try:
            h = get(a.url + "/health") if todo else None
            if h and not h["waiting"] and h["idle_s"] >= a.idle and not (h["decode_live"] or {}).get("active"):
                t = time.time()
                done = run(a.queue, todo[0], a.url, a.max_tokens, a.think)
                print(f"[{time.strftime('%H:%M:%S')}] {todo[0].name}: {'done' if done else 'preempted'} "
                      f"after {time.time() - t:.0f}s, {len(jobs(a.queue))} left", flush=True)
                if done:
                    continue
        except urllib.error.HTTPError as e:   # the request itself is bad (e.g. too long): set it aside
            print(f"{todo[0].name}: {e.read().decode()[:200]}", flush=True)
            todo[0].rename(todo[0].with_suffix(".failed"))
            continue
        except OSError as e:
            print(f"server not reachable: {e}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()

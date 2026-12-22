"""Smoke test for scripts/muse_server.py: python server_smoke.py PORT
1. code prompt, low effort, non-stream: answer must equal the engine-level run in ~/muse-work/compare/runs.jsonl
2. same prompt streamed: same answer, prompt fully cached except the last token
3. follow-up turn: prefix cached
4. thinking_budget 16: thinking closed, an answer follows"""
import json
import sys
import time
import urllib.request
from pathlib import Path

PORT = int(sys.argv[1])
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
P = json.loads((Path(__file__).parent / "prompts.json").read_text())


def call(body):
    t0 = time.time()
    rq = urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(rq, timeout=1800) as r:
        if not body.get("stream"):
            return json.loads(r.read()), time.time() - t0
        rc, cc, usage, fin = [], [], None, None
        for l in r:
            if l.startswith(b"data: ") and b"[DONE]" not in l:
                d = json.loads(l[6:])
                usage = d.get("usage") or usage
                for c in d.get("choices") or []:
                    rc.append(c["delta"].get("reasoning_content") or "")
                    cc.append(c["delta"].get("content") or "")
                    fin = c.get("finish_reason") or fin
        return {"content": "".join(cc), "reasoning": "".join(rc), "usage": usage, "finish": fin}, time.time() - t0


ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


msgs = [{"role": "user", "content": P["code"]}]
r1, t = call({"messages": msgs, "reasoning_effort": "low", "temperature": 0, "max_tokens": 3072})
a1 = r1["choices"][0]["message"]["content"]
print("timings", json.dumps(r1["timings"]), f"wall {t:.1f}s")
ref = [json.loads(l) for l in open(Path.home() / "muse-work/compare/runs.jsonl")]
# the engine's own repeated runs differ now and then (Neural Engine numerics), so match any of them
ref = {x["text"].strip()[:4000].strip() for x in ref if x["model"] == "muse" and x["prompt"] == "code"
       and x["think"] == "low" and x["drafter"] == "on"}
check("1 answer equals an engine run", a1.strip() in ref, f"len {len(a1)} vs {sorted(len(x) for x in ref)}")
check("1 has reasoning", r1["choices"][0]["message"].get("reasoning_content"))
r2, t = call({"messages": msgs, "reasoning_effort": "low", "temperature": 0, "max_tokens": 3072, "stream": True,
              "stream_options": {"include_usage": True}})
u = r2["usage"]
check("2 stream same answer", r2["content"] == a1)
check("2 prompt cached", u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1, json.dumps(u))
msgs2 = msgs + [{"role": "assistant", "content": a1}, {"role": "user", "content": "Now make it work for k lists. Code only."}]
r3, t = call({"messages": msgs2, "reasoning_effort": "low", "temperature": 0, "max_tokens": 1024})
u = r3["usage"]
check("3 follow-up answers", len(r3["choices"][0]["message"]["content"]) > 50, json.dumps(r3["timings"]))
check("3 follow-up prefix cached", u["prompt_tokens_details"]["cached_tokens"] > 100)
r4, t = call({"messages": [{"role": "user", "content": P["math"]}], "reasoning_effort": "high", "temperature": 0, "thinking_budget": 16,
              "max_tokens": 1024})
m = r4["choices"][0]["message"]
check("4 budget closes thinking", r4["timings"]["forced"] and len(m["content"]) > 20,
      f"think {r4['timings']['think']} | {m['content'][:120]!r}")
print("ALL PASS" if ok else "SOME FAILED")

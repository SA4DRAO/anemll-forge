"""Feature checks for an OpenAI-compatible server (scripts/muse_server.py or Forge's Qwen server), run on the model.
    python server_features.py PORT [--log SERVER_LOG] [--phase all|restore]
Checks: health / models, non-stream and stream, tool call + tool result round trip, stop string, seeded sampling is
reproducible, client disconnect during prefill and during decode (the next request is served at once), background
priority is preempted by a foreground request, a long prompt repeated (memory cache), pushed out by another long
prompt and read back (disk tier, when the server has PROMPT_DISK_DIR), and after a restart (--phase restore)."""
import argparse
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("--phase", default="all")
ap.add_argument("--state", default=str(Path(__file__).with_name(".server_features_state.json")))
a = ap.parse_args()
BASE = f"http://127.0.0.1:{a.port}"
RES = []


def ok(cond, msg):
    RES.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def post(body, timeout=3600):
    rq = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.load(r), time.time() - t


def chat(msgs, n=256, **kw):
    body = {"model": "x", "messages": msgs, "max_tokens": n, "temperature": 0, "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    return post(body)


def stream(msgs, n=128, **kw):
    body = {"model": "x", "messages": msgs, "max_tokens": n, "temperature": 0, "stream": True, "reasoning_effort": "low",
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, **kw}
    rq = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    res = {"content": "", "reasoning": "", "chunks": 0, "finish": None, "usage": None, "tool_calls": []}
    with urllib.request.urlopen(rq, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            d = json.loads(line[6:])
            res["chunks"] += 1
            res["usage"] = d.get("usage") or res["usage"]
            for c in d.get("choices") or []:
                dl = c.get("delta") or {}
                res["content"] += dl.get("content") or ""
                res["reasoning"] += dl.get("reasoning_content") or ""
                res["tool_calls"] += dl.get("tool_calls") or []
                res["finish"] = c.get("finish_reason") or res["finish"]
    return res


def raw_disconnect(msgs, after_chunks, n=400):
    """Send a streamed request and really close the socket after `after_chunks` data lines (0: before any output)."""
    body = json.dumps({"model": "x", "stream": True, "max_tokens": n, "temperature": 0, "messages": msgs,
                       "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False}}).encode()
    s = socket.create_connection(("127.0.0.1", a.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    if after_chunks:
        got = b""
        while got.count(b"data: ") < after_chunks:
            got += s.recv(4096)
    else:
        time.sleep(3)
    s.close()


def doc(chars):
    root = Path(__file__).resolve().parents[2] / "docs"
    return "".join(p.read_text(errors="ignore") for p in sorted(root.glob("*.md")))[:chars]


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}}}]
A = [{"role": "system", "content": "Document:\n\n" + doc(60000)}, {"role": "user", "content": "In one sentence: what is this document about?"}]

if a.phase == "all":
    with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
        h = json.load(r)
    ok(h.get("status") == "ok", f"/health {json.dumps(h)[:200]}")
    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        ok(json.load(r).get("data"), "/v1/models lists a model")

    r, s = chat([{"role": "user", "content": "What is 17 * 23? Answer with the number only."}])
    msg = r["choices"][0]["message"]
    ok("391" in (msg.get("content") or ""), f"non-stream: {msg.get('content')!r} ({s:.1f}s, reasoning "
       f"{len(msg.get('reasoning_content') or '')} chars, finish {r['choices'][0]['finish_reason']})")

    st = stream([{"role": "user", "content": "Name the three primary colors, comma separated."}])
    ok(st["chunks"] > 3 and st["finish"] == "stop" and st["content"] and st["usage"],
       f"stream: {st['chunks']} chunks, finish {st['finish']}, content {st['content'][:60]!r}, usage {st['usage'] and st['usage']['completion_tokens']} tok")

    q = [{"role": "user", "content": "What's the weather in Paris for the next 3 days? Use the tool."}]
    r, s = chat(q, 512, tools=TOOLS)
    m0 = r["choices"][0]["message"]
    tc = m0.get("tool_calls") or []
    args = json.loads(tc[0]["function"]["arguments"]) if tc else {}
    ok(tc and tc[0]["function"]["name"] == "get_weather" and str(args.get("city", "")).lower() == "paris"
       and r["choices"][0]["finish_reason"] == "tool_calls", f"tool call (non-stream): {tc and tc[0]['function']} "
       f"finish {r['choices'][0]['finish_reason']} ({s:.1f}s)")
    st = stream(q, 512, tools=TOOLS)
    ok(st["tool_calls"] and st["tool_calls"][0]["function"]["name"] == "get_weather" and st["finish"] == "tool_calls",
       f"tool call (stream): {st['tool_calls'][:1]} finish {st['finish']}")
    if tc:
        hist = q + [{"role": "assistant", "content": m0.get("content"), "tool_calls": tc},
                    {"role": "tool", "tool_call_id": tc[0]["id"], "content": json.dumps(
                        {"city": "Paris", "forecast": ["sunny, 21 C", "rain, 15 C", "cloudy, 18 C"]})}]
        r, s = chat(hist, 512, tools=TOOLS)
        c = r["choices"][0]["message"].get("content") or ""
        ok(r["choices"][0]["finish_reason"] == "stop" and ("21" in c or "rain" in c.lower()),
           f"tool result round trip: {c[:120]!r}")
    r, _ = chat([{"role": "user", "content": "Hi"}], 64, tools=TOOLS, tool_choice="none")
    ok(not r["choices"][0]["message"].get("tool_calls"), "tool_choice none: no tool call")

    r, _ = chat([{"role": "user", "content": "Count from 1 to 20, separated by spaces."}], 256, stop=[" 7"])
    c = r["choices"][0]["message"].get("content") or ""
    ok(" 7" not in c and c.strip().endswith("6") and r["choices"][0]["finish_reason"] == "stop", f"stop string: {c!r}")

    samp = dict(temperature=0.9, top_p=0.95, seed=1234)
    r1, _ = chat([{"role": "user", "content": "Write one sentence about the sea."}], 256, **samp)
    r2, _ = chat([{"role": "user", "content": "Write one sentence about the sea."}], 256, **samp)
    c1, c2 = r1["choices"][0]["message"].get("content"), r2["choices"][0]["message"].get("content")
    ok(c1 and c1 == c2, f"seeded sampling reproducible: {c1!r}")

    raw_disconnect([{"role": "user", "content": "Write a long story about a lighthouse keeper."}], 6)
    t = time.time()
    r, _ = chat([{"role": "user", "content": "Say OK."}], 64)
    ok(time.time() - t < 15, f"disconnect during decode: next request done in {time.time() - t:.1f}s")
    raw_disconnect([{"role": "system", "content": "Document:\n\n" + doc(120000)},
                    {"role": "user", "content": "Summarize."}], 0)
    t = time.time()
    r, _ = chat([{"role": "user", "content": "Say OK."}], 64)
    ok(time.time() - t < 15, f"disconnect during prefill: next request done in {time.time() - t:.1f}s")

    bg = {}

    def run_bg():
        bg["r"], _ = post({"model": "x", "max_tokens": 1500, "temperature": 0, "priority": "background",
                           "reasoning_effort": "low",
                           "messages": [{"role": "user", "content": "Write a very long essay about rivers."}]})
    th = threading.Thread(target=run_bg)
    th.start()
    time.sleep(8)
    t = time.time()
    r, _ = chat([{"role": "user", "content": "Say OK."}], 64)
    fg = time.time() - t
    th.join()
    ok(bg["r"]["choices"][0]["finish_reason"] == "preempted" and fg < 15,
       f"background preempted ({bg['r']['usage']['completion_tokens']} tok) by a foreground request done in {fg:.1f}s")

    r1, s1 = chat(A, 64)
    r2, s2 = chat(A, 64)
    a1, a2 = (x["choices"][0]["message"].get("content") for x in (r1, r2))
    ok(s2 < s1 / 3 and a1 == a2, f"long prompt {r1['usage']['prompt_tokens']} tok: cold {s1:.1f}s, repeat {s2:.1f}s, same {a1 == a2}")
    A2 = A[:1] + [{"role": "user", "content": "Name one file this document mentions."}]
    _, s4 = chat(A2, 64)
    ok(s4 < s1 / 3, f"same document, another question: {s4:.1f}s (cold {s1:.1f}s)")
    B = [{"role": "system", "content": "Notes:\n\n" + doc(120000)[60000:]}, {"role": "user", "content": "List two topics."}]
    _, sb = chat(B, 64)
    r3, s3 = chat(A, 64)
    a3 = r3["choices"][0]["message"].get("content")
    print(f"INFO A after B: {s3:.1f}s (cold {s1:.1f}s); fast only with the disk tier", flush=True)
    if s3 < s1 / 3:
        ok(a3 == a1, f"A after B from disk: {s3:.1f}s, same reply {a3 == a1}")
    Path(a.state).write_text(json.dumps({"a1": a1, "s1": s1}))
else:
    stt = json.loads(Path(a.state).read_text())
    r, s = chat(A, 64)
    c = r["choices"][0]["message"].get("content")
    ok(s < stt["s1"] / 3 and c == stt["a1"], f"after restart: {s:.1f}s (cold {stt['s1']:.1f}s), same reply {c == stt['a1']}")
print(f"{sum(RES)}/{len(RES)} passed")

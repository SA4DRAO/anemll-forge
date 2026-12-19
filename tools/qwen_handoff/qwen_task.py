#!/usr/bin/env python3
"""Run one task with local Qwen as a tool-using coder inside a git worktree.
usage: qwen_task.py WORKTREE TASKFILE [--max-steps N] [--check 'cmd']
Qwen gets read_file / write_file / run / done. Everything is confined to WORKTREE.
On done (or step limit) the worktree's changes are committed on its branch; nothing is pushed."""
import json, os, subprocess, sys, time, urllib.request, argparse
BASE = os.environ.get("QWEN_URL", "http://127.0.0.1:8765/v1")
TOOLS = [
 {"type":"function","function":{"name":"read_file","description":"Read a text file (relative path). Optional 1-based start/end line.","parameters":{"type":"object","properties":{"path":{"type":"string"},"start":{"type":"integer"},"end":{"type":"integer"}},"required":["path"]}}},
 {"type":"function","function":{"name":"write_file","description":"Create or overwrite a file (relative path) with full content.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
 {"type":"function","function":{"name":"run","description":"Run a shell command in the worktree (timeout 300s). Use for ls, grep, tests, builds.","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}},
 {"type":"function","function":{"name":"done","description":"Finish. Call only when the task is complete and checks pass.","parameters":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}}},
]
def chat(msgs, temp=0.3):
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps({"model":"qwen38-27b-ane","messages":msgs,"tools":TOOLS,"max_tokens":6000,"temperature":temp}).encode(), {"content-type":"application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
def safe(wt, p):
    full = os.path.realpath(os.path.join(wt, p))
    if not full.startswith(os.path.realpath(wt) + os.sep): raise ValueError("path escapes worktree")
    return full
def tool(wt, name, a):
    try:
        if name == "read_file":
            lines = open(safe(wt, a["path"]), errors="replace").read().splitlines()
            s, e = a.get("start") or 1, a.get("end") or len(lines)
            return "\n".join(f"{i+s}: {l}" for i, l in enumerate(lines[s-1:e]))[:30000]
        if name == "write_file":
            p = safe(wt, a["path"]); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(a["content"]); return f"wrote {a['path']} ({len(a['content'])} bytes)"
        if name == "run":
            r = subprocess.run(a["cmd"], shell=True, cwd=wt, capture_output=True, text=True, timeout=300)
            return (f"exit {r.returncode}\n" + r.stdout + r.stderr)[-8000:]
    except Exception as ex:
        return f"error: {ex}"
    return "unknown tool"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("wt"); ap.add_argument("task"); ap.add_argument("--max-steps", type=int, default=80); ap.add_argument("--check", default="")
    a = ap.parse_args(); wt = os.path.realpath(a.wt)
    msgs = [{"role":"system","content":"You are a careful senior engineer working alone in a git worktree. Use the tools. Explore first, make small correct changes, run the checks, fix failures, then call done. Never touch files outside the task's scope. Do not commit; the harness does."},
            {"role":"user","content":open(a.task).read() + (f"\n\nChecks that must pass before you call done: {a.check}" if a.check else "")}]
    summary = "step limit reached"
    seen = {}; repeats = 0; wrote = False
    for step in range(a.max_steps):
        m = chat(msgs, 0.9 if repeats else 0.3); msgs.append({k: v for k, v in m.items() if v is not None})
        calls = m.get("tool_calls") or []
        if not calls:
            msgs.append({"role":"user","content":"Continue using the tools, or call done."}); continue
        for c in calls:
            n = c["function"]["name"]
            try: args = json.loads(c["function"]["arguments"] or "{}")
            except Exception: args = {}
            if n == "done": summary = args.get("summary", ""); step = 10**9; break
            sig = n + json.dumps(args, sort_keys=True); seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] >= 7:
                summary = "aborted: repeated the same call"; step = 10**9; break
            if seen[sig] >= 3 and n != "write_file":
                repeats += 1
                out = "You have already run this exact call and the result will not change. Do something different now: edit a file with write_file, run a narrower command, or call done."
            else:
                out = tool(wt, n, args)
            print(f"[{step}] {n} {str(args)[:100]}", flush=True)
            msgs.append({"role":"tool","tool_call_id":c["id"],"content":out})
            if n == "write_file": wrote = True
        if step in (12, 24) and not wrote:
            msgs.append({"role":"user","content":"You have explored enough. The task names exact files and lines. Open the first one now and make the edit with write_file."})
        if step == 10**9: break
    subprocess.run("git add -A && git commit -qm \"$MSG\" || true", shell=True, cwd=wt, env={**os.environ, "MSG": "qwen: " + summary[:200]})
    print("DONE:", summary)
main()

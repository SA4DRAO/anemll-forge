"""OpenAI-compatible server for Muse Glimmer 1.5 30B on the ANE (scripts/muse_ane_run.py engines + the DFlash-2 drafter).
    MUSE_OUT=<build dir> .venv/bin/python scripts/muse_server.py [--port 8772] [--ctx 4096] [--draft on|off] [--kv f16|i8]
Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream or not).
- Greedy decoding only (temperature / top_p are accepted and ignored), one request at a time (others wait).
- reasoning_effort low / medium / high / xhigh goes to the chat template (minimal -> low; enable_thinking false -> low,
  Muse cannot skip thinking). Thinking (to=self / commentary messages) streams as delta.reasoning_content and the
  to=user message as delta.content.
- Thinking budget, as the Forge Qwen server: low 2048, medium 6144, high / xhigh 12288 tokens, capped at
  max(max_tokens - 4096, max_tokens / 2); at the budget the server closes the thinking and opens the answer message.
- Prefix cache: the KV of the last request (prompt + output) is kept; a new prompt that starts with the same tokens
  skips that part of the prefill, if the sliding-window rings still hold it.
- --ctx <= the build's ctx (4096) uses the short-context Engine; larger uses LongEngine (segs + GPU attention)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import muse_ane_run as R  # noqa: E402

EOS, EOM, EOT, START, MSG = 200001, 200007, 200008, 200022, 200023
TO_USER = [EOM, START, 140680, 328, 76976, MSG]          # "<|eom|><|start|>assistant to=user<|message|>"
BUDGET = {"low": 2048, "medium": 6144, "high": 12288, "xhigh": 12288}
ANSWER_RESERVE = 4096


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


class Detok:
    """Incremental detokenizer for one message: emit only text that is final (no trailing partial UTF-8)."""

    def __init__(self, tok):
        self.tok, self.ids, self.p, self.r = tok, [], 0, 0

    def add(self, i):
        self.ids.append(i)
        prev = self.tok.decode(self.ids[self.p:self.r])
        new = self.tok.decode(self.ids[self.p:])
        if len(new) > len(prev) and not new.endswith("\ufffd"):
            self.p, self.r = self.r, len(self.ids)
            return new[len(prev):]
        return ""


class Muse:
    def __init__(self, a):
        from transformers import AutoTokenizer
        self.a = a
        self.tok = AutoTokenizer.from_pretrained(str(R.Ck().d))
        bm = json.loads((R.OUT / "muse_build.json").read_text())
        short = a.ctx <= max([bm["ctx"], *bm.get("ctxs", [])])   # all on the ANE (sizes from muse_coreai_build --ctxs)
        draft = a.draft == "on"
        if short:
            self.eng = R.Engine(Ts=[16, 64] if draft else [8, 64])
        else:
            self.eng = R.LongEngine(ctx=a.ctx, kv=a.kv, Ts=(8, 16, 64) if draft else (8, 64))
        self.dr = R.Drafter(self.eng) if draft else None
        self.ctx = self.eng.ctx
        self.seq = []           # tokens whose K / V are committed (positions 0 .. eng.pos - 1)
        self.lock = threading.Lock()
        log(f"loaded {R.OUT.name} in {self.eng.load_s:.1f}s | ctx {self.ctx} ({'Engine' if short else 'LongEngine ' + a.kv})"
            f" | drafter {'on' if draft else 'off'}")

    def render(self, messages, effort):
        msgs = []
        for m in messages:
            c = m.get("content") or ""
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            msgs.append({"role": m["role"], "content": c})
        kw = {"reasoning_effort": effort} if effort else {}
        s = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def _reuse(self, ids):
        """Rewind the caches to the longest usable common prefix with the last request; return its length."""
        L = 0
        for x, y in zip(self.seq, ids[:-1]):     # keep >= 1 prompt token to prefill (its logits start the decode)
            if x != y:
                break
            L += 1
        rings = [self.eng] + ([self.dr] if self.dr else [])
        if self.dr is not None and self.dr.pending is not None:   # rows not in the drafter ring yet: keep those < L
            f, p = self.dr.pending
            self.dr.pending = (f[p < L], p[p < L]) if (p < L).any() else None
        for r in rings:      # every position the window needs at L must still be in its ring
            need = np.arange(max(0, L - r.W), L)
            held = set(self.dr.pending[1].tolist()) if r is self.dr and self.dr.pending is not None else set()
            if L and not all(r.slot_pos[p % r.W] == p or p in held for p in need):
                L = 0
        if L == 0:
            self.eng.reset()
            if self.dr:
                self.dr.reset()
        else:
            self.eng.pos = L
            for r in rings:
                r.slot_pos[r.slot_pos >= L] = -10 ** 9      # drop rows of the old continuation
        self.seq = list(ids[:L])
        return L

    def generate(self, ids, max_tokens, budget, emit):
        """emit(kind, text) with kind 'reasoning' | 'content'. Returns stats."""
        eng, dr = self.eng, self.dr
        t0 = time.time()
        L = self._reuse(ids)
        lg = None
        for i in range(L, len(ids), 64):
            ch = ids[i:i + 64]
            if dr:
                lg, tp = eng.step(ch, want_taps=True)
                dr.add_context(tp, np.arange(i, i + len(ch)))
            else:
                lg = eng.step(ch, T=64)
        t_pf = time.time() - t0
        self.seq = list(ids)
        b = int(lg[-1].argmax())
        out, acc, n_think, forced = [], [], 0, False
        chan, hdr, dt = None, [], None       # chan None: in a message header (generation prompt ends "<|start|>assistant")
        finish = "length"
        eng.t_run = 0.0
        if dr:
            dr.t_run = 0.0
        t1 = time.time()

        def take(t):
            """Account one generated token; True if generation must stop."""
            nonlocal chan, hdr, dt, n_think, finish
            out.append(t)
            if t in (EOS, EOT) or (t == EOM and chan == "content"):
                finish = "stop"
                return True
            if chan is None:
                if t == MSG:
                    chan = "content" if "to=user" in self.tok.decode(hdr) else "reasoning"
                    dt, hdr = Detok(self.tok), []
                elif t != START:
                    hdr.append(t)
                return False
            if t == EOM:
                chan = None
                return False
            if chan == "reasoning":
                n_think += 1
            s = dt.add(t)
            if s:
                emit(chan, s)
            return False

        room = lambda: self.ctx - eng.pos - (16 if dr else 1)   # noqa: E731
        while len(out) < max_tokens and room() > 0:
            if budget and not forced and chan == "reasoning" and n_think >= budget:
                forced = True    # close the thinking: drop b, feed "<|eom|><|start|>assistant to=user<|message|>"
                P = eng.pos
                if dr:
                    lg, tp = eng.step(TO_USER, want_taps=True)
                    dr.add_context(tp, np.arange(P, P + len(TO_USER)))
                else:
                    lg = eng.step(TO_USER)
                self.seq += TO_USER
                for t in TO_USER:
                    take(t)
                b = int(lg[-1].argmax())
                continue
            if take(b):
                break
            P = eng.pos
            if dr is None:
                lg = eng.step([b], T=min(eng.Ts))
                self.seq.append(b)
                b = int(lg[0].argmax())
                continue
            d = dr.propose(b, P)
            lg, tp = eng.step([b] + d, commit=0, want_taps=True)
            k = 0
            while k < 15 and d[k] == int(lg[k].argmax()):
                k += 1
            eng.commit(eng.v[16], k + 1)
            dr.add_context(tp[:k + 1], np.arange(P, P + k + 1))
            self.seq += [b] + d[:k]
            acc.append(k)
            stop = False
            for t in d[:k]:
                if len(out) >= max_tokens or take(t):
                    stop = True
                    break
            if stop:
                break
            b = int(lg[k].argmax())
        t_dec = time.time() - t1
        st = dict(prompt=len(ids), cached=L, prefill=len(ids) - L, prefill_s=round(t_pf, 3), gen=len(out),
                  think=n_think, decode_s=round(t_dec, 3), tok_s=round(len(out) / t_dec, 2) if t_dec else 0,
                  checks=len(acc), tok_per_check=round((sum(acc) + len(acc)) / len(acc), 2) if acc else None,
                  target_ms=round(eng.t_run / max(len(acc), 1) * 1e3, 1), finish=finish, forced=forced)
        log(f"prompt {st['prompt']} (cached {L}, prefill {st['prefill']} in {t_pf:.2f}s) | gen {st['gen']} in {t_dec:.2f}s"
            f" ({st['tok_s']} tok/s, {st['tok_per_check']} tok/check, think {n_think}"
            f"{', budget closed' if forced else ''}) | {finish} | ctx {eng.pos}/{self.ctx}")
        return st


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    m: Muse = None

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json(200, {"status": "ok", "model": "muse", "busy": self.m.lock.locked()})
        if self.path.startswith("/v1/models"):
            return self._json(200, {"object": "list", "data": [{"id": "muse", "object": "model", "owned_by": "local"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            kw = req.get("chat_template_kwargs") or {}
            eff = req.get("reasoning_effort") or kw.get("reasoning_effort")
            if kw.get("enable_thinking") is False:
                eff = "low"
            eff = {"minimal": "low", "none": "low"}.get(eff, eff)
            if eff and eff not in BUDGET:
                eff = "medium"
            ids = self.m.render(req.get("messages", []), eff)
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": {"message": f"bad request: {e}"}})
        room = self.m.ctx - len(ids) - 16
        if room <= 0:
            return self._json(400, {"error": {"message": f"prompt is {len(ids)} tokens; context is {self.m.ctx}",
                                              "code": "context_length_exceeded"}})
        max_tokens = min(req.get("max_completion_tokens") or req.get("max_tokens") or 4096, room)
        budget = req.get("thinking_budget")
        if budget is None:
            b = BUDGET[eff or "xhigh"]
            budget = min(b, max(max_tokens - ANSWER_RESERVE, max_tokens // 2))
        rid, created, stream = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), bool(req.get("stream"))
        parts = {"reasoning": [], "content": []}

        def chunk(delta, fin=None, usage=None):
            o = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": "muse",
                 "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if usage:
                o["usage"] = usage
            b = f"data: {json.dumps(o)}\n\n".encode()
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.wfile.flush()

        def emit(kind, s):
            parts[kind].append(s)
            if stream:
                chunk({"reasoning_content": s} if kind == "reasoning" else {"content": s})

        with self.m.lock:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk({"role": "assistant", "content": ""})
            log(f"effort {eff or 'default'}, budget {budget}, max_tokens {max_tokens}")
            try:
                st = self.m.generate(ids, max_tokens, budget, emit)
            except (BrokenPipeError, ConnectionResetError):
                self.m.seq, self.m.eng.pos = [], 0     # state mid-step is unknown: next request starts clean
                self.m.eng.reset()
                if self.m.dr:
                    self.m.dr.reset()
                log("client went away")
                return
        usage = {"prompt_tokens": st["prompt"], "completion_tokens": st["gen"], "total_tokens": st["prompt"] + st["gen"],
                 "prompt_tokens_details": {"cached_tokens": st["cached"]},
                 "completion_tokens_details": {"reasoning_tokens": st["think"]}}
        if stream:
            chunk({}, fin=st["finish"])
            if (req.get("stream_options") or {}).get("include_usage"):
                chunk(None, usage=usage)
            b = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n0\r\n\r\n")
            self.wfile.flush()
        else:
            msg = {"role": "assistant", "content": "".join(parts["content"])}
            if parts["reasoning"]:
                msg["reasoning_content"] = "".join(parts["reasoning"])
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": "muse",
                             "choices": [{"index": 0, "message": msg, "finish_reason": st["finish"]}], "usage": usage,
                             "timings": st})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--kv", default="f16", choices=["f16", "i8"])
    ap.add_argument("--draft", default="on", choices=["on", "off"])
    a = ap.parse_args()
    H.m = Muse(a)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    log(f"serving OpenAI API on http://{a.host}:{a.port}/v1")
    srv.serve_forever()


if __name__ == "__main__":
    main()

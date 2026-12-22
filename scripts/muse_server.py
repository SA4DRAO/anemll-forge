"""OpenAI-compatible server for Muse Glimmer 1.5 30B on the ANE (scripts/muse_ane_run.py engines + the DFlash-2
drafter), with the same request features as Forge's Qwen server (scripts/qwen38_server.py).
    MUSE_OUT=<build dir> .venv/bin/python scripts/muse_server.py [--port 8772] [--ctx 131072] [--draft on|off]
Endpoints: GET /health (/v1/health), GET /v1/models (/models), POST /v1/chat/completions (/chat/completions),
streamed or not. One request at a time; others wait.
- Tools: OpenAI `tools` (and `tool_choice: "none"`) go to Muse's chat template; a call (a message to the function,
  `<atem:function_calls>` block) comes back as `tool_calls` (arguments typed by the tool's schema), finish_reason
  "tool_calls". Parallel calls (one per message) are all returned. History with assistant tool_calls and role "tool"
  results is rendered by the template. `response_format` json_schema goes to the template.
- Channels: "self" messages stream as delta.reasoning_content; "user" and "commentary" messages as delta.content.
- Sampling: temperature, top_p, top_k, min_p, presence_penalty, dry_multiplier, seed, stop (strings). Defaults:
  Muse's generation_config (temperature 1.0, top_p 0.95, top_k 64); temperature 0 is greedy. Speculative decoding
  keeps the sampling distribution (a draft is accepted with its probability; a rejection resamples without it).
- reasoning_effort low / medium / high / xhigh (minimal / none / enable_thinking false -> low: Muse cannot skip
  thinking). Thinking budget as Forge's Qwen server (--think-budget; at most max(max_tokens - 4096, max_tokens / 2));
  at the budget the thinking is closed. With tools the model then picks the next recipient (a tool or the user); a
  second overrun goes to the user. Pi's context-summary requests run at low effort (--summary-think keeps the client's).
- Loop guard (--loop-guard / --loop-span): an exact repetition covering the output's tail stops the reply.
- "priority": "background" requests wait for everyone else and end with finish_reason "preempted" when another
  request arrives (scripts/idle_worker.py); /health reports waiting and idle_s.
- Prefix cache: the KV of the last request (prompt + output) is kept; a new prompt that starts with the same tokens
  skips that part of the prefill, if the sliding-window rings still hold it.
- Cancel on disconnect: the prefill and the decode stop as soon as the client has closed its connection (also while
  the request waits for the lock). The work done so far stays in the prefix cache, so a retry continues from it.
- Disk tier (PROMPT_DISK_DIR, off by default; all-ANE Engine only): after a prefill of at least
  PROMPT_DISK_SAVE_GAP (8192) new tokens the prompt's state is written to disk; a later prompt that starts with it,
  in this process or after a restart, reads it back instead of prefilling, when that gains at least
  PROMPT_DISK_MIN_GAIN (2048) tokens over memory. PROMPT_DISK_GB (16) caps the folder. The files hold the
  conversation (token ids and its KV).
- OpenTelemetry: one span per request when OTEL_EXPORTER_OTLP_ENDPOINT is set (scripts/otlp_trace.py).
- --cors-origin: browser origins that may read /health and /v1/models.
- --ctx up to the build's largest context entry runs all on the ANE (Engine); larger uses LongEngine (ANE segments +
  GPU attention, --kv f16|i8)."""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import select
import socket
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
import prompt_disk_cache as PDC  # noqa: E402
import qwen38_server as Q  # noqa: E402  (shared helpers: DRY, loop guard, typed args, top-k, summary detection)
from otlp_trace import record_chat_completion  # noqa: E402

MODEL_ID = "muse"
EOS, EOM, EOT, START, MSG = 200001, 200007, 200008, 200022, 200023
TO_USER = [EOM, START, 140680, 328, 76976, MSG]          # "<|eom|><|start|>assistant to=user<|message|>"
OPEN = TO_USER[:3]                                       # "<|eom|><|start|>assistant": the model picks the recipient
ANSWER_RESERVE = 4096
INVOKE = re.compile(r'<atem:invoke name="([^"]*)">(.*?)</atem:invoke>', re.S)
PARAM = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def parse_calls(text, recipient, tools):
    """A tool message's text -> [(name, {param: typed value})]. Muse's template: one <atem:invoke> per message."""
    calls = []
    for name, body in INVOKE.findall(text):
        name = html.unescape(name) or recipient
        params = {html.unescape(k): v for k, v in PARAM.findall(body)}
        calls.append((name, Q.typed_args(name, params, tools)))
    return calls


def dist(row, temp, top_p, top_k, min_p, seen, presence, hist, dry, breakers):
    """Sampling distribution of one logits row (as Qwen's server: top-k, presence, DRY, temperature, min-p, top-p)
    -> (ids, probs); None for greedy."""
    if temp <= 0:
        return None
    k = min(top_k or len(row), len(row) - 1)
    idx = Q.top_indices(row, k)
    z = np.asarray(row[idx], np.float64)
    if presence:
        z = z - presence * seen[idx]
    if dry and dry[0] > 0 and hist is not None and len(hist) > dry[2]:
        mult, base, allowed = dry
        for t, mm in Q.dry_matches(hist, breakers).items():
            if mm >= allowed:
                hit = np.nonzero(idx == t)[0]
                if len(hit):
                    z[hit[0]] -= mult * base ** min(mm - allowed, 24)
    z = z / temp
    p = np.exp(z - z.max())
    p /= p.sum()
    if min_p > 0:
        p = np.where(p >= min_p * p.max(), p, 0.0)
        p /= p.sum()
    order = np.argsort(-p)
    keep = order[: int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1]
    return idx[keep], p[keep] / p[keep].sum()


class ClientGone(Exception):
    """The HTTP client closed its connection; the request is abandoned (the state reached so far is kept)."""


class MuseDiskCache(PDC.PromptDiskCache):
    """PromptDiskCache (atomic folders, fingerprint, LRU budget, lookup) with Muse's state:
    state.bin  full-attention K / V rows [0, pos) of the current context entry, every sliding ring, the drafter ring
    host.npz   ring slot positions (target and drafter) and the drafter's queued feature rows
    ids.npy    the prompt's token ids;  meta.json  pos, context entry, fingerprint"""

    @staticmethod
    def arrays(m, pos):
        out = []
        for k, v, sl in m.eng.kv:
            out += [k.np, v.np] if sl else [k.np[:, :pos], v.np[:, :pos]]
        if m.dr is not None:
            out += [m.dr.din[f"{n}{i}"].np for i in range(m.dr.L) for n in ("kc", "vc")]
        return out

    def save(self, m, ids):
        ids = np.asarray(ids, np.int32)
        have = max((len(e["ids"]) for e in self.entries.values()
                    if len(e["ids"]) <= len(ids) and np.array_equal(ids[:len(e["ids"])], e["ids"])), default=0)
        if len(ids) - have < self.save_gap:
            return
        size = sum(a.nbytes for a in self.arrays(m, m.eng.pos))
        if size > self.budget:
            self.log(f"[disk] not saved: {size / 1e9:.2f} GB is over PROMPT_DISK_GB")
            return
        t0, eng, dr, pos = time.perf_counter(), m.eng, m.dr, m.eng.pos
        name = f"{int(time.time())}-{len(ids)}-{PDC.hashlib.sha1(ids.tobytes()).hexdigest()[:8]}"
        tmp = self.root / (name + ".tmp")
        try:
            PDC.shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            os.chmod(tmp, 0o700)
            n = PDC._write(tmp / "state.bin", self.arrays(m, pos))
            pend = dr.pending if dr is not None and dr.pending is not None else (np.zeros((0, 0), np.float32), np.zeros(0, int))
            with open(tmp / "host.npz", "wb") as f:
                np.savez(f, eng_slot=eng.slot_pos, dr_slot=dr.slot_pos if dr is not None else np.zeros(0),
                         pend_feat=pend[0], pend_pos=pend[1])
                PDC._sync(f)
            with open(tmp / "ids.npy", "wb") as f:
                np.save(f, ids)
                PDC._sync(f)
            PDC._write_bytes(tmp / "meta.json", json.dumps({"format": PDC.FORMAT, "fp": self.fp, "pos": pos,
                                                            "cur": eng.cur, "bytes": n}).encode())
            PDC._sync_dir(tmp)
            os.rename(tmp, self.root / name)
            PDC._sync_dir(self.root)
        except Exception as ex:   # the disk tier never fails a request
            self.log(f"[disk] save failed: {ex!r}")
            PDC.shutil.rmtree(tmp, ignore_errors=True)
            return
        with self.lock:
            self.entries[name] = {"ids": ids, "bytes": n, "used": time.time()}
            for old in [k for k, e in self.entries.items() if k != name and len(e["ids"]) < len(ids)
                        and np.array_equal(ids[:len(e["ids"])], e["ids"])]:   # superseded by the new entry
                self._drop(old)
            while self.total() > self.budget and len(self.entries) > 1:
                self._drop(min((k for k in self.entries if k != name), key=lambda k: self.entries[k]["used"]))
        self.log(f"[disk] saved {pos} tok ({n / 1e9:.2f} GB) in {time.perf_counter() - t0:.2f}s | "
                 f"{len(self.entries)} entries, {self.total() / 1e9:.1f} GB")

    def restore(self, m, name):
        """Reset the engine and drafter, read the entry into them; m.seq becomes the entry's ids."""
        t0, d, eng, dr = time.perf_counter(), self.root / name, m.eng, m.dr
        meta = json.loads((d / "meta.json").read_text())
        pos = meta["pos"]
        eng.reset()
        if dr is not None:
            dr.reset()
        eng.use_ctx(meta["cur"], keep=0)
        n = PDC._read_into(d / "state.bin", self.arrays(m, pos))
        with np.load(d / "host.npz") as z:
            eng.slot_pos = z["eng_slot"].copy()
            if dr is not None:
                dr.slot_pos = z["dr_slot"].copy()
                dr.pending = (z["pend_feat"].copy(), z["pend_pos"].copy()) if len(z["pend_pos"]) else None
        eng.pos = pos
        m.seq = self.entries[name]["ids"].tolist()
        os.utime(d / "meta.json")
        with self.lock:
            self.entries[name]["used"] = time.time()
        self.log(f"[disk] loaded {pos} tok ({n / 1e9:.2f} GB) in {time.perf_counter() - t0:.2f}s")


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
        gc = R.Ck().d / "generation_config.json"
        self.gen_cfg = json.loads(gc.read_text()) if gc.exists() else {}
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
        self.snaps = []         # ring states at points of the last prompts (see _take_snap)
        self.lock = threading.Lock()
        self.waiting, self.waiting_lock, self.last_foreground = 0, threading.Lock(), time.time()
        self.prefill_stats = self.decode_stats = None
        self.budgets = {} if str(a.think_budget) in ("0", "off", "") else \
            {k: int(v) for k, v in (x.split("=") for x in a.think_budget.split(","))}
        self._breakers = None
        self.disk = None
        if os.environ.get("PROMPT_DISK_DIR") and not short:
            log("[disk] PROMPT_DISK_DIR ignored: the disk tier needs the all-ANE Engine (--ctx up to the build's largest entry)")
        elif os.environ.get("PROMPT_DISK_DIR"):
            fp = {"build": PDC.file_digest(R.OUT / "muse_build.json", *sorted(R.OUT.glob("*.aimodel/**/main.hash"))),
                  "drafter": PDC.file_digest(R.OUT / "drafter.json") if draft else None, "ctxs": self.eng.ctxs}
            self.disk = MuseDiskCache(os.environ["PROMPT_DISK_DIR"], float(os.environ.get("PROMPT_DISK_GB", "16")), fp,
                                      min_gain=int(os.environ.get("PROMPT_DISK_MIN_GAIN", "2048")),
                                      save_gap=int(os.environ.get("PROMPT_DISK_SAVE_GAP", "8192")), log=log)
        log(f"loaded {R.OUT.name} in {self.eng.load_s:.1f}s | ctx {self.ctx} ({'Engine' if short else 'LongEngine ' + a.kv})"
            f" | drafter {'on' if draft else 'off'}")

    @property
    def breakers(self):
        """DRY sequence breakers: tokens whose text has a newline, ':', '"' or '*' (built on first use)."""
        if self._breakers is None:
            n = len(self.tok)
            self._breakers = frozenset(i for i, s in enumerate(self.tok.batch_decode([[i] for i in range(n)]))
                                       if any(c in s for c in '\n:"*'))
        return self._breakers

    def think_budget(self, effort, max_tokens):
        b = self.budgets.get(effort or "xhigh", self.budgets.get("medium", 0))
        return min(b, max(max_tokens - ANSWER_RESERVE, max_tokens // 2)) if b else 0

    def render(self, messages, effort, tools=None, response_format=None):
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("reasoning") and not m.get("reasoning_content"):
                m["reasoning_content"] = m["reasoning"]
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    f = dict(c.get("function", c))
                    if isinstance(f.get("arguments"), str):
                        try:
                            f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                        except json.JSONDecodeError:
                            f["arguments"] = {"arguments": f["arguments"]}
                    calls.append({"id": c.get("id"), "type": "function", "function": f})
                m["tool_calls"] = calls
            msgs.append(m)
        kw = {"reasoning_effort": effort} if effort else {}
        if response_format:
            kw["response_format"] = response_format
        s = self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=False, **kw)
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def _common(self, ids):
        L = 0
        for x, y in zip(self.seq, ids[:-1]):
            if x != y:
                break
            L += 1
        return L

    def _reuse(self, ids):
        """Rewind the caches to the longest usable common prefix with the last request; return its length."""
        L = self._common(ids)   # keep >= 1 prompt token to prefill (its logits start the decode)
        rings = [self.eng] + ([self.dr] if self.dr else [])
        if self.dr is not None and self.dr.pending is not None:   # rows not in the drafter ring yet: keep those < L
            f, p = self.dr.pending
            self.dr.pending = (f[p < L], p[p < L]) if (p < L).any() else None
        for r in rings:      # every position the window needs at L must still be in its ring
            need = np.arange(max(0, L - r.W), L)
            held = set(self.dr.pending[1].tolist()) if r is self.dr and self.dr.pending is not None else set()
            if L and not all(r.slot_pos[p % r.W] == p or p in held for p in need):
                L = 0
        ok = [sn for sn in self.snaps if sn["pos"] <= len(ids) - 1 and self.eng.pos >= sn["pos"]
              and list(ids[:sn["pos"]]) == sn["ids"] and self.seq[:sn["pos"]] == sn["ids"]]
        self.snaps = ok          # the others no longer match the committed tokens
        if L == 0 and ok:
            sn = max(ok, key=lambda x: x["pos"])
            self._load_snap(sn)  # the rings moved on since: put back their state at that point
            L = sn["pos"]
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

    def _rings(self):
        out = [x.np for k, v, sl in self.eng.kv if sl for x in (k, v)]
        if self.dr is not None:
            out += [self.dr.din[f"{n}{i}"].np for i in range(self.dr.L) for n in ("kc", "vc")]
        return out

    def _take_snap(self, ids):
        """Copy the sliding / drafter rings at the current position (a point in the prompt being read): a later
        request that shares that prefix rewinds here, since the reply overwrites ring slots the prefix still needs."""
        dr = self.dr
        pend = dr.pending if dr is not None and dr.pending is not None else None
        keep = [x for x in self.snaps if x["pos"] < self.eng.pos][-2:]   # at most 3, ~0.1 GB each
        self.snaps = keep + [{"pos": self.eng.pos, "ids": list(ids), "rings": [a.copy() for a in self._rings()],
                     "eslot": self.eng.slot_pos.copy(), "dslot": dr.slot_pos.copy() if dr is not None else None,
                     "pend": (pend[0].copy(), pend[1].copy()) if pend is not None else None}]

    def _load_snap(self, sn):
        for a, b in zip(self._rings(), sn["rings"]):
            a[...] = b
        self.eng.slot_pos = sn["eslot"].copy()
        if self.dr is not None:
            self.dr.slot_pos = sn["dslot"].copy()
            self.dr.pending = (sn["pend"][0].copy(), sn["pend"][1].copy()) if sn["pend"] is not None else None

    def generate(self, ids, max_tokens, budget, emit, cancel=lambda: False, preempt=lambda: False, samp=None,
                 stop=(), tools=None):
        """emit(kind, payload): kind 'reasoning' / 'content' (text) or 'tool' ((name, args)). Returns stats.
        Raises ClientGone when cancel() turns true; the committed state stays reusable."""
        eng, dr = self.eng, self.dr
        samp = samp or {}
        temp, top_p, top_k = samp.get("temp", 0.0), samp.get("top_p", 1.0), samp.get("top_k", 0)
        min_p, presence = samp.get("min_p", 0.0), samp.get("presence", 0.0)
        dry = (samp.get("dry", 0.0), self.a.dry_base, self.a.dry_allowed)
        brk = self.breakers if dry[0] > 0 and temp > 0 else frozenset()
        rng = np.random.default_rng(samp.get("seed"))
        t0 = time.time()
        src = "memory"
        if self.disk is not None:
            name = self.disk.lookup(ids, self._common(ids))
            if name:
                try:
                    self.disk.restore(self, name)
                    src = "disk"
                except Exception as ex:   # a bad entry costs a cold prefill, not the request
                    log(f"[disk] load failed ({ex!r}); prefilling")
                    self.disk._drop(name)
                    self.seq = []
        L = self._reuse(ids)
        lg = None
        cuts = sorted({L} | set(range((L // 64 + 1) * 64, len(ids), 64))) + [len(ids)]   # 64-aligned, as a cold run
        starts = [k for k, t in enumerate(ids) if t == START][-2:]   # [last message, the assistant prompt]
        last_msg = starts[0] if starts else 0
        marks = {cuts[-2], last_msg // 64 * 64}
        for i, j in zip(cuts, cuts[1:]):
            if i in marks and not any(x["pos"] == i for x in self.snaps):
                # snapshot the rings here: at the last piece (a repeat or a follow-up turn recomputes only that
                # piece, exactly as now) and before the last message (another question on the same document)
                self.seq = list(ids[:i])
                self._take_snap(ids[:i])
            if j == len(ids) and self.disk is not None and i - L >= self.disk.save_gap:
                self.seq = list(ids[:i])
                self.disk.save(self, ids[:i])
            if cancel():
                self.seq = list(ids[:i])
                log(f"prefill: client disconnected at {i}/{len(ids)} tok; kept for a retry")
                raise ClientGone
            ch = ids[i:j]
            if dr:
                lg, tp = eng.step(ch, want_taps=True)
                dr.add_context(tp, np.arange(i, j))
            else:
                lg = eng.step(ch, T=64)
        t_pf = time.time() - t0
        self.seq = list(ids)
        self.prefill_stats = {"tokens": len(ids) - L, "seconds": t_pf, "cached_tokens": L, "source": src,
                              "tokens_per_second": (len(ids) - L) / max(t_pf, 1e-9)}

        seen = np.zeros(lg.shape[-1], np.float64)
        out = []
        st_ = {"chan": None, "rcpt": None, "hdr": [], "dt": None, "buf": "", "content": "", "n_think": 0,
               "calls": [], "finish": "length", "loop": 0}

        def pick(row, hist):
            d = dist(row, temp, top_p, top_k, min_p, seen, presence, hist, dry, brk)
            return int(np.argmax(row)) if d is None else int(d[0][rng.choice(len(d[0]), p=d[1])])

        def end_message():
            if st_["chan"] == "tool":
                for c in parse_calls(st_["buf"], st_["rcpt"], tools):
                    st_["calls"].append(c)
                    emit("tool", c)

        def take(t):
            """Account one generated token; True if generation must stop."""
            out.append(t)
            seen[t] = 1.0
            if t in (EOS, EOT):
                end_message()
                st_["finish"] = "tool_calls" if st_["calls"] else "stop"
                return True
            if st_["chan"] is None:
                if t == MSG:
                    h = self.tok.decode(st_["hdr"])
                    r = h.split("to=", 1)[1].strip() if "to=" in h else "user"
                    st_["rcpt"] = r
                    st_["chan"] = "reasoning" if r == "self" else "content" if r in ("user", "commentary") else "tool"
                    st_["dt"], st_["hdr"], st_["buf"] = Detok(self.tok), [], ""
                    if st_["chan"] == "content" and st_["content"]:   # a second visible message: keep them apart
                        st_["content"] += "\n\n"
                        emit("content", "\n\n")
                elif t != START:
                    st_["hdr"].append(t)
                return False
            if t == EOM:
                end_message()
                done = st_["rcpt"] == "user"
                st_["chan"] = None
                if done:
                    st_["finish"] = "tool_calls" if st_["calls"] else "stop"
                return done
            if st_["chan"] == "reasoning":
                st_["n_think"] += 1
            s = st_["dt"].add(t)
            if not s:
                return False
            if st_["chan"] == "tool":
                st_["buf"] += s
                return False
            if st_["chan"] == "content" and stop:
                prev, new = st_["content"], st_["content"] + s
                hits = [new.find(x, max(0, len(prev) - len(x) + 1)) for x in stop]
                hits = [h for h in hits if h >= 0]
                if hits:
                    cut = min(hits)
                    if cut > len(prev):
                        emit("content", new[len(prev):cut])
                    st_["content"] = new[:cut]
                    st_["finish"] = "stop"
                    return True
                st_["content"] = new
            elif st_["chan"] == "content":
                st_["content"] += s
            emit(st_["chan"], s)
            return False

        b = pick(lg[-1], out)
        acc, forced, next_check = [], 0, 64
        eng.t_run = 0.0
        if dr:
            dr.t_run = 0.0
        t1 = time.time()
        room = lambda: self.ctx - eng.pos - (16 if dr else 1)   # noqa: E731
        while len(out) < max_tokens and room() > 0:
            if cancel():
                log(f"decode: client disconnected after {len(out)} tok")
                raise ClientGone
            if preempt():
                st_["finish"] = "preempted"
                break
            if self.a.loop_guard and len(out) >= next_check:
                next_check = len(out) + 32
                per = Q.loop_period(out, self.a.loop_guard, self.a.loop_span)
                if per:
                    st_["loop"], st_["finish"] = per, "stop"
                    break
            if budget and forced < 2 and st_["chan"] == "reasoning" and st_["n_think"] >= budget:
                seq = OPEN if tools and not forced else TO_USER   # close the thinking (b is dropped)
                forced += 1
                P = eng.pos
                if dr:
                    lg, tp = eng.step(seq, want_taps=True)
                    dr.add_context(tp, np.arange(P, P + len(seq)))
                else:
                    lg = eng.step(seq)
                self.seq += seq
                for t in seq:
                    take(t)
                b = pick(lg[-1], out)
                continue
            if take(b):
                break
            P = eng.pos
            if dr is None:
                lg = eng.step([b], T=min(eng.Ts))
                self.seq.append(b)
                b = pick(lg[0], out)
                continue
            d = dr.propose(b, P)
            lg, tp = eng.step([b] + d, commit=0, want_taps=True)
            k, nxt = 0, None
            while k < 15:
                dk = d[k]
                dd = dist(lg[k], temp, top_p, top_k, min_p, seen, presence, out + d[:k], dry, brk) if temp > 0 else None
                if dd is None:
                    top = int(lg[k].argmax())
                    ok = top == dk
                else:
                    hit = np.nonzero(dd[0] == dk)[0]
                    ok = bool(len(hit)) and rng.random() < float(dd[1][hit[0]])
                if not ok:
                    if dd is None:
                        nxt = top
                    else:
                        ids_, pr = dd
                        if len(hit):
                            pr = pr.copy()
                            pr[hit[0]] = 0.0
                            pr /= pr.sum()
                        nxt = int(ids_[rng.choice(len(ids_), p=pr)])
                    break
                seen[dk] = 1.0
                k += 1
            if nxt is None:
                nxt = pick(lg[15], out + d)
            eng.commit(eng.v[16], k + 1)
            dr.add_context(tp[:k + 1], np.arange(P, P + k + 1))
            self.seq += [b] + d[:k]
            acc.append(k)
            stop_ = False
            for t in d[:k]:
                if len(out) >= max_tokens or take(t):
                    stop_ = True
                    break
            if stop_:
                break
            b = nxt
        t_dec = time.time() - t1
        st = dict(prompt=len(ids), cached=L, prefill=len(ids) - L, prefill_s=round(t_pf, 3), gen=len(out),
                  think=st_["n_think"], decode_s=round(t_dec, 3), tok_s=round(len(out) / t_dec, 2) if t_dec else 0,
                  checks=len(acc), tok_per_check=round((sum(acc) + len(acc)) / len(acc), 2) if acc else None,
                  target_ms=round(eng.t_run / max(len(acc), 1) * 1e3, 1), finish=st_["finish"], forced=forced,
                  calls=st_["calls"], loop=st_["loop"])
        self.decode_stats = {"tokens": len(out), "seconds": t_dec, "tokens_per_second": st["tok_s"],
                             "checks": len(acc), "tokens_per_check": st["tok_per_check"], "finish_reason": st["finish"]}
        log(f"prompt {st['prompt']} (cached {L}{' from disk' if src == 'disk' else ''}, prefill {st['prefill']} in "
            f"{t_pf:.2f}s) | gen {st['gen']} in {t_dec:.2f}s ({st['tok_s']} tok/s, {st['tok_per_check']} tok/check, "
            f"think {st_['n_think']}{', budget closed' if forced else ''}) | "
            + (f"LOOP period {st_['loop']} stopped | " if st_["loop"] else "")
            + (f"{len(st_['calls'])} tool call(s) | " if st_["calls"] else "")
            + f"{st['finish']} | ctx {eng.pos}/{self.ctx}")
        return st


def make_handler(m, a):
    cors = {o.strip() for o in (a.cors_origin or "").split(",") if o.strip()}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _cors(self):   # read-only status for an allowed browser origin; never on completions
            if not cors or self.command not in ("GET", "OPTIONS") or \
                    self.path.split("?")[0].rstrip("/") not in Q.CORS_PATHS:
                return False
            origin = self.headers.get("Origin")
            if "*" in cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            elif origin in cors:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            else:
                return False
            return True

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            ok = self.headers.get("Access-Control-Request-Method", "GET") == "GET"
            self.send_response(204 if ok else 403)
            if ok and self._cors():
                self.send_header("Access-Control-Allow-Methods", "GET")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/health", "/v1/health"):
                return self._json(200, {"status": "ok", "model": MODEL_ID, "context": m.ctx, "position": m.eng.pos,
                                        "active_context_entry": getattr(m.eng, "cur", m.ctx),
                                        "drafter": m.dr is not None, "busy": m.lock.locked(),
                                        "prefill": m.prefill_stats, "decode": m.decode_stats,
                                        "disk_entries": len(m.disk.entries) if m.disk else None,
                                        "waiting": m.waiting, "idle_s": round(time.time() - m.last_foreground)})
            if path in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                                                                    "owned_by": "local", "max_model_len": m.ctx}]})
            self._json(404, {"error": {"message": "not found"}})

        def client_gone(self):
            """True once the peer has closed its end (the body was read, so readable means EOF)."""
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad json: {e}"}})
            kw = req.get("chat_template_kwargs") or {}
            eff = req.get("reasoning_effort") or kw.get("reasoning_effort")
            if kw.get("enable_thinking") is False:
                eff = "low"
            eff = {"minimal": "low", "none": "low"}.get(eff, eff)
            if eff and eff not in ("low", "medium", "high", "xhigh"):
                eff = "medium"
            why = ""
            if not a.summary_think and Q.is_summary_request(req.get("messages")):
                eff, why = "low", " (context-summary request)"
            tools = req.get("tools") if req.get("tool_choice") != "none" else None
            stop = req.get("stop")
            stop = [x for x in ([stop] if isinstance(stop, str) else (stop or [])) if x]
            g = m.gen_cfg
            pick = lambda k, d: d if req.get(k) is None else float(req[k])   # noqa: E731
            samp = {"temp": pick("temperature", float(g.get("temperature", 1.0))),
                    "top_p": pick("top_p", float(g.get("top_p", 1.0))),
                    "top_k": int(req.get("top_k") or g.get("top_k") or 0),
                    "min_p": pick("min_p", a.min_p), "presence": pick("presence_penalty", a.presence),
                    "dry": pick("dry_multiplier", a.dry), "seed": req.get("seed")}
            stream = bool(req.get("stream"))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
            rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
            background, preempted = req.get("priority") == "background", []
            if background:
                while m.waiting:
                    time.sleep(0.2)
            else:
                with m.waiting_lock:
                    m.waiting += 1

            def preempt():
                if background and m.waiting:
                    preempted.append(True)
                return bool(preempted)

            parts = {"reasoning": [], "content": []}
            calls = []

            def chunk(delta, fin=None, usage=None):
                o = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                     "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": fin}]}
                if usage:
                    o["usage"] = usage
                b = f"data: {json.dumps(o)}\n\n".encode()
                self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                self.wfile.flush()

            def call_obj(i, c):
                return {"index": i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                        "function": {"name": c[0], "arguments": json.dumps(c[1])}}

            def emit(kind, s):
                if kind == "tool":
                    calls.append(call_obj(len(calls), s))
                    if stream:
                        chunk({"tool_calls": [calls[-1]]})
                    return
                parts[kind].append(s)
                if stream:
                    chunk({"reasoning_content": s} if kind == "reasoning" else {"content": s})

            t0 = time.time()
            with m.lock:
                if not background:
                    with m.waiting_lock:
                        m.waiting -= 1
                    m.last_foreground = time.time()
                if self.client_gone():
                    log("client left while waiting; request dropped")
                    return
                try:
                    ids = m.render(req.get("messages", []), eff, tools, req.get("response_format"))
                except Exception as e:  # noqa: BLE001
                    return self._json(400, {"error": {"message": f"template error: {e}"}})
                room = m.ctx - len(ids) - 16
                if room <= 0:
                    return self._json(400, {"error": {"message": f"prompt is {len(ids)} tokens; context is {m.ctx}",
                                                      "code": "context_length_exceeded"}})
                max_tokens = min(req.get("max_completion_tokens") or req.get("max_tokens") or a.max_tokens, room)
                budget = req.get("thinking_budget")
                budget = int(budget) if budget is not None else m.think_budget(eff, max_tokens)
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    chunk({"role": "assistant", "content": ""})
                log(f"effort {eff or 'default'}{why}, budget {budget}, max_tokens {max_tokens}"
                    f"{f', {len(tools)} tools' if tools else ''} | temperature {samp['temp']}, top_p {samp['top_p']}, "
                    f"top_k {samp['top_k']}, min_p {samp['min_p']}, presence {samp['presence']}")
                try:
                    st = m.generate(ids, max_tokens, budget, emit, self.client_gone, preempt, samp, stop, tools)
                except (BrokenPipeError, ConnectionResetError, ClientGone):
                    # emit only runs between engine steps, after m.seq matches the committed state: keep it
                    log(f"client went away; {len(m.seq)} tok kept for the prefix cache")
                    self.close_connection = True
                    return
                if not background:
                    m.last_foreground = time.time()
            finish = "preempted" if preempted else ("tool_calls" if calls else st["finish"])
            usage = {"prompt_tokens": st["prompt"], "completion_tokens": st["gen"],
                     "total_tokens": st["prompt"] + st["gen"],
                     "prompt_tokens_details": {"cached_tokens": st["cached"]},
                     "completion_tokens_details": {"reasoning_tokens": st["think"]}}
            try:
                if stream:
                    chunk({}, fin=finish)
                    if include_usage:
                        chunk(None, usage=usage)
                    b = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                else:
                    content = "".join(parts["content"])
                    msg = {"role": "assistant", "content": content or (None if calls else "")}
                    if parts["reasoning"]:
                        msg["reasoning_content"] = "".join(parts["reasoning"])
                    if calls:
                        msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
                    self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                                     "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                     "usage": usage, "timings": {k: v for k, v in st.items() if k != "calls"}})
            except (BrokenPipeError, ConnectionResetError):
                return
            try:   # OpenTelemetry: one span per completed request (no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set)
                record_chat_completion(
                    model_id=MODEL_ID, prompt_tokens=st["prompt"], completion_tokens=st["gen"],
                    cached_tokens=st["cached"], finish_reason=finish,
                    session_id=self.headers.get("X-Session-Id") or Q.conversation_id(req.get("messages", [])),
                    ttft_s=None, tokens_per_sec=st["tok_s"],
                    spec_accept_pct=None if st["tok_per_check"] is None else 100 * (st["tok_per_check"] - 1) / 15,
                    content=None if os.environ.get("OTEL_RECORD_CONTENT") != "1" else {
                        "prompt": " ".join(str(x.get("content", "")) for x in req.get("messages", [])[:2]),
                        "completion": "".join(parts["content"])[:512]},
                    start_ns=int(t0 * 1e9), end_ns=time.time_ns())
            except Exception:  # noqa: BLE001  tracing never affects the request
                pass

    return H


def main():
    sys.stdout, sys.stderr = Q.SurvivingStream(sys.stdout), Q.SurvivingStream(sys.stderr)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--cors-origin", default=os.environ.get("CORS_ORIGINS", ""),
                    help="comma-separated browser origins (or *) that may read GET /health and /v1/models")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--kv", default="f16", choices=["f16", "i8"])
    ap.add_argument("--draft", default="on", choices=["on", "off"])
    ap.add_argument("--max-tokens", type=int, default=4096, help="default completion limit")
    ap.add_argument("--think-budget", default="low=2048,medium=6144,high=12288,xhigh=12288",
                    help="reasoning tokens per effort before the thinking is closed (no effort: xhigh); 0 = no limit")
    ap.add_argument("--summary-think", action="store_true",
                    help="keep the client's effort for context-summary requests (default: low)")
    ap.add_argument("--presence", type=float, default=0.0, help="default presence_penalty")
    ap.add_argument("--min-p", type=float, default=0.0, help="default min_p")
    ap.add_argument("--dry", type=float, default=0.0, help="default DRY multiplier (0 = off; requests: dry_multiplier)")
    ap.add_argument("--dry-base", type=float, default=1.75)
    ap.add_argument("--dry-allowed", type=int, default=8)
    ap.add_argument("--loop-guard", type=int, default=3, help="stop on an exact repetition of this many periods (0 = off)")
    ap.add_argument("--loop-span", type=int, default=1536, help="shortest repeated tail the loop guard stops")
    a = ap.parse_args()
    m = Muse(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(m, a))
    log(f"serving OpenAI API on http://{a.host}:{a.port}/v1")
    srv.serve_forever()


if __name__ == "__main__":
    main()

"""Run Muse Glimmer 1.5 30B on the ANE from the coreai/muse_coreai_build.py packages: greedy decode, timings, and a
check against scripts/muse_ref.py.
    .venv/bin/python scripts/muse_ane_run.py gen --prompt "Hello" [--n 64]
    .venv/bin/python scripts/muse_ane_run.py check [--chunks 1]     # chunk outputs vs the fp32 reference
The host owns the KV caches (per layer: a W-slot ring for sliding layers, a CTX-row cache for full layers), embeds
tokens (INT4 rows, dequantized here), builds cos / sin and the additive masks, and writes each call's committed K / V
rows (outputs kn<j> / vn<j>) into its caches."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")   # as Forge: the ANE compile mode its builds rely on

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "coreai" / "swift_bridge"))
from muse_ref import Ck, PFX, rope_cs  # noqa: E402

OUT = Path(os.environ.get("MUSE_OUT", "/Volumes/MacOS External Drive/muse-models/coreai"))
NEG = -1e4
CACHE = Path.home() / "Library/Caches/coreai-cache"


def load_pkg(B, path, entries):
    """Open a package and all its entries. A stale cached specialization (nilError, e.g. after the ANE compiler
    service restarts) is purged and the package recompiled once, as the Forge Qwen server does."""
    try:
        m = B.Model(path, compute="ane")
        return m, {nm: m.function(nm) for nm in entries}
    except Exception as e:  # noqa: BLE001
        if "nilError" not in str(e):
            raise
        h = (Path(path) / "main.hash").read_bytes().hex()
        assert len(h) >= 32
        import shutil
        for d in CACHE.glob(f"*/python/{h}"):
            shutil.rmtree(d)
        print(f"{Path(path).name}: nilError, purged its cached specialization, recompiling", flush=True)
        m = B.Model(path, compute="ane")
        return m, {nm: m.function(nm) for nm in entries}


class Engine:
    """Ts: the row counts to bind (each a function t<T> of every chunk / the head); all share the KV caches."""

    def __init__(self, T=8, max_chunks=None, head=True, Ts=None):
        import coreai_bridge as B
        self.B = B
        self.meta = json.loads((OUT / "muse_build.json").read_text())
        self.ck = Ck()
        c = self.c = self.ck.cfg
        self.Ts = list(Ts or [T])
        self.T, self.W = self.Ts[0], c["sliding_window"]
        self.nkv, self.hd, self.hid = c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        chunks = sorted(self.meta["chunks"].values(), key=lambda i: i["layers"][0])
        if max_chunks:
            chunks = chunks[:max_chunks]
        self.chunks = chunks
        t0 = time.time()
        # one package at a time, all its entries right after opening it: opening every package first (concurrent
        # compiles) left corrupt cache entries, and later loads of those packages fail with nilError until the entry
        # (~/Library/Caches/coreai-cache/26B131/python/<main.hash hex>) is deleted
        fns, models = {}, []
        for i in chunks:
            m, fs = load_pkg(B, OUT / i["file"], i["entries"])
            fns.update({(id(m), nm): f for nm, f in fs.items()})
            models.append(m)
        hm = None
        if head and "head" in self.meta and not max_chunks:
            hm, fs = load_pkg(B, OUT / self.meta["head"]["file"], self.meta["head"]["entries"])
            fns.update({(id(hm), nm): f for nm, f in fs.items()})
        self.models = models + ([hm] if hm else [])
        # context sizes: entries t<T> at meta ctx, t<T>_c<C> for each extra C (muse_coreai_build.py --ctxs). The sliding
        # rings are shared by every entry; each C has its own full-attention caches, and step() moves to the smallest C
        # that holds the sequence (use_ctx copies the committed rows over).
        self.ctxs = [self.meta["ctx"], *self.meta.get("ctxs", [])]
        ring = {}             # sliding layer index -> (k_in, v_in)
        self.kvc, self.vc = {}, {}
        for C in self.ctxs:
            kvl, VC = [], {}
            for T in self.Ts:
                nm = f"t{T}" if C == self.ctxs[0] else f"t{T}_c{C}"
                shared, prev_y, binds, kvout, taps = None, None, [], [], []
                for ci, (info, m) in enumerate(zip(chunks, models)):
                    f = fns[(id(m), nm)]
                    if shared is None:
                        shared = {n: f.buffer("input", n) for n in ("x", "cos", "sin", "mask_s", "mask_f")}
                    ins = dict(shared)
                    if prev_y is not None:
                        ins["x"] = prev_y
                    outs = {"y": f.buffer("output", "y")}
                    for j, sl in enumerate(info["sliding"]):
                        li = sum(len(c_["sliding"]) for c_ in chunks[:ci]) + j
                        if len(kvl) <= li:
                            if sl:
                                if li not in ring:
                                    ring[li] = (f.buffer("input", f"k{j}"), f.buffer("input", f"v{j}"))
                                kvl.append((*ring[li], True))
                            else:
                                kvl.append((f.buffer("input", f"k{j}"), f.buffer("input", f"v{j}"), False))
                        ins[f"k{j}"], ins[f"v{j}"] = kvl[li][0], kvl[li][1]
                        outs[f"kn{j}"], outs[f"vn{j}"] = f.buffer("output", f"kn{j}"), f.buffer("output", f"vn{j}")
                        kvout.append((outs[f"kn{j}"], outs[f"vn{j}"]))
                    for j in info.get("taps", []):
                        outs[f"tap{j}"] = f.buffer("output", f"tap{j}")
                        taps.append(outs[f"tap{j}"])
                    binds.append(f.bind(ins, outs))
                    prev_y = outs["y"]
                logits = None
                if hm is not None:
                    f = fns[(id(hm), f"t{T}")]
                    logits = f.buffer("output", "logits")
                    binds.append(f.bind({"x": prev_y}, {"logits": logits}))
                VC[T] = dict(inp=shared, kvout=kvout, taps=taps, y=prev_y, logits=logits, plan=B.Plan(binds), C=C)
            self.kvc[C], self.vc[C] = kvl, VC
        self.cur = self.ctxs[0]
        self.kv, self.v = self.kvc[self.cur], self.vc[self.cur]   # the current context size's caches / bindings
        self.ctx = max(self.ctxs)
        self.min_ctx = 0      # tests: force a larger context entry than needed
        self.fns = fns
        self.inp, self.y, self.logits, self.plan = (self.v[self.T][k] for k in ("inp", "y", "logits", "plan"))
        eq, es, eo = self.ck.quant(PFX + "embed_tokens")      # kept in RAM: one row dequantized per token
        self.emb = (eq, es.astype(np.float32), eo.astype(np.float32))
        self.t_run = 0.0
        self.load_s = time.time() - t0
        self.reset()

    def reset(self):
        self.use_ctx(self.ctxs[0], keep=0)
        for k, v, _ in self.kv:   # larger sizes need no zeroing: rows >= pos are masked and rows < pos are copied in
            k.np[...] = 0
            v.np[...] = 0
        self.pos = 0
        self.slot_pos = np.full(self.W, -10 ** 9)   # position held by each sliding ring slot

    def use_ctx(self, C, keep=None):
        """Switch to context size C, copying the first `keep` (default pos) committed full-attention rows over."""
        if C == self.cur:
            return
        keep = self.pos if keep is None else keep
        for (k0, v0, sl), (k1, v1, _) in zip(self.kvc[self.cur], self.kvc[C]):
            if not sl and keep:
                k1.np[:, :keep] = k0.np[:, :keep]
                v1.np[:, :keep] = v0.np[:, :keep]
        self.cur = C
        self.kv, self.v = self.kvc[C], self.vc[C]

    def embed_raw(self, toks):
        eq, es, eo = self.emb
        r = np.asarray(toks)
        n = len(r)
        return ((eq[r].reshape(n, -1, 256).astype(np.float32) + eo[r][..., None]) * es[r][..., None]).reshape(n, -1)

    def step(self, toks, commit=None, T=None, want_taps=False):
        """Run len(toks) <= T tokens at positions pos.. ; commit the first `commit` rows' K / V (default all) and
        advance pos by that; return logits (n, vocab) (and taps (n, 5 * hid) if want_taps)."""
        T = T or min(t for t in self.Ts if t >= len(toks))
        n, P = len(toks), self.pos
        assert 0 < n <= T and P + n <= self.ctx, (P, n, self.ctx)
        self.use_ctx(min(C for C in self.ctxs if P + n <= C and C >= self.min_ctx))
        V = self.v[T]
        C = V["C"]
        commit = n if commit is None else commit
        e = self.embed_raw(toks)
        e = e / np.sqrt((e * e).mean(-1, keepdims=True) + self.c["rms_norm_eps"])
        x = np.zeros((self.hid, T), np.float32)
        x[:, :n] = e.T
        V["inp"]["x"].np[...] = x.reshape(1, self.hid, 1, T)
        pos = np.arange(P, P + T)
        cs, sn = rope_cs(pos, self.hd, self.c["rope_parameters"]["rope_theta"])
        V["inp"]["cos"].np[...] = cs.numpy()
        V["inp"]["sin"].np[...] = sn.numpy()
        mf = np.full((T, C), NEG, np.float32)
        mf[:, :P] = 0
        V["inp"]["mask_f"].np[...] = mf
        sp = self.slot_pos[None, :]
        ok = (sp >= 0) & (sp < P) & (sp > pos[:, None] - self.W)
        V["inp"]["mask_s"].np[...] = np.where(ok, 0, NEG)
        t0 = time.perf_counter()
        V["plan"].run()
        self.t_run += time.perf_counter() - t0
        self.commit(V, commit)
        lg = None if V["logits"] is None else np.asarray(V["logits"].np, np.float32)[:n]
        if want_taps:
            tp = np.concatenate([np.asarray(t.np, np.float32).reshape(self.hid, T)[:, :n].T for t in V["taps"]], 1)
            return lg, tp
        return lg

    def commit(self, V, n):
        P = self.pos
        if n:
            for (k, v, sl), (kn, vn) in zip(self.kv, V["kvout"]):
                knew, vnew = np.asarray(kn.np)[:, :n], np.asarray(vn.np)[:, :n]
                if sl:
                    slots = (P + np.arange(n)) % self.W
                    k.np[:, slots] = knew
                    v.np[:, slots] = vnew
                else:
                    k.np[:, P:P + n] = knew
                    v.np[:, P:P + n] = vnew
            self.slot_pos[(P + np.arange(n)) % self.W] = P + np.arange(n)
        self.pos += n


class LongEngine:
    """Long-context engine: ANE segments (coreai/muse_coreai_build.py segs) + the 13 full-attention layers' attention
    on the GPU (scripts/gpu_attn.py) over a cache of up to `ctx` tokens (kv 'f16' or 'i8'). Same interface as Engine."""

    def __init__(self, ctx=65536, Ts=(16, 64), kv="f16"):
        import coreai_bridge as B
        from gpu_attn import FullCache
        self.B = B
        self.meta = json.loads((OUT / "segs.json").read_text())
        self.ck = Ck()
        c = self.c = self.ck.cfg
        self.Ts = list(Ts)
        self.T, self.ctx, self.W = self.Ts[0], ctx, c["sliding_window"]
        self.nkv, self.hd, self.hid = c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        self.G = c["num_attention_heads"] // self.nkv
        segs = [self.meta["segs"][k] for k in sorted(self.meta["segs"])]
        assert [s["k"] for s in segs] == list(range(len(segs))), "build every segment first"
        self.segs = segs
        t0 = time.time()
        fns, models = {}, []
        for s in segs:                      # one package at a time, all entries (see Engine)
            m, fs = load_pkg(B, OUT / s["file"], s["entries"])
            fns.update({(id(m), nm): f for nm, f in fs.items()})
            models.append(m)
        hm, fs = load_pkg(B, OUT / self.meta["head"]["file"], self.meta["head"]["entries"])
        fns.update({(id(hm), nm): f for nm, f in fs.items()})
        self.models, self.fns = models + [hm], fns
        self.kv = []      # sliding layers: (k_in, v_in) shared by every T
        self.v = {}
        nf = sum(1 for s in segs if s["pre"] is not None)
        for T in self.Ts:
            shared, prev_y, plans, kvout, taps, qkv, obuf = None, None, [], [], [], [], []
            li = 0
            for si, (s, m) in enumerate(zip(segs, models)):
                f = fns[(id(m), f"t{T}")]
                if shared is None:
                    shared = {n: f.buffer("input", n) for n in ("x", "cos", "sin", "mask_s")}
                ins = {n: shared[n] for n in ("cos", "sin", "mask_s")}
                ins["x"] = shared["x"] if prev_y is None else prev_y
                if s["post"] is not None:
                    ins["o"] = f.buffer("input", "o")
                    obuf.append(ins["o"])
                outs = {"y": f.buffer("output", "y")}
                if s["pre"] is not None:
                    for n in ("q", "kf", "vf"):
                        outs[n] = f.buffer("output", n)
                    qkv.append((outs["q"], outs["kf"], outs["vf"]))
                for j in range(len(s["sliding"])):
                    if len(self.kv) <= li:
                        self.kv.append((f.buffer("input", f"k{j}"), f.buffer("input", f"v{j}"), True))
                    ins[f"k{j}"], ins[f"v{j}"] = self.kv[li][0], self.kv[li][1]
                    outs[f"kn{j}"], outs[f"vn{j}"] = f.buffer("output", f"kn{j}"), f.buffer("output", f"vn{j}")
                    kvout.append((outs[f"kn{j}"], outs[f"vn{j}"]))
                    li += 1
                for j in s["taps"]:
                    outs[f"tap{j}"] = f.buffer("output", f"tap{j}")
                    taps.append(outs[f"tap{j}"])
                binds = [f.bind(ins, outs)]
                prev_y = outs["y"]
                if si == len(segs) - 1:
                    hf = fns[(id(hm), f"t{T}")]
                    logits = hf.buffer("output", "logits")
                    binds.append(hf.bind({"x": prev_y}, {"logits": logits}))
                plans.append(B.Plan(binds))
            self.v[T] = dict(inp=shared, kvout=kvout, taps=taps, y=prev_y, logits=logits, plans=plans, qkv=qkv, o=obuf)
        self.cache = FullCache(nf, self.nkv, ctx, self.hd, dtype=kv)
        eq, es, eo = self.ck.quant(PFX + "embed_tokens")
        self.emb = (eq, es.astype(np.float32), eo.astype(np.float32))
        self.t_run = self.t_ane = self.t_gpu = 0.0
        self.load_s = time.time() - t0
        self.reset()

    def reset(self):
        for k, v, _ in self.kv:
            k.np[...] = 0
            v.np[...] = 0
        self.pos = 0
        self.slot_pos = np.full(self.W, -10 ** 9)

    embed_raw = Engine.embed_raw

    def step(self, toks, commit=None, T=None, want_taps=False):
        import torch
        T = T or min(t for t in self.Ts if t >= len(toks))
        V = self.v[T]
        n, P = len(toks), self.pos
        commit = n if commit is None else commit
        assert 0 < n <= T and P + n <= self.ctx, (P, n, self.ctx)
        e = self.embed_raw(toks)
        e = e / np.sqrt((e * e).mean(-1, keepdims=True) + self.c["rms_norm_eps"])
        x = np.zeros((self.hid, T), np.float32)
        x[:, :n] = e.T
        V["inp"]["x"].np[...] = x.reshape(1, self.hid, 1, T)
        pos = np.arange(P, P + T)
        cs, sn = rope_cs(pos, self.hd, self.c["rope_parameters"]["rope_theta"])
        V["inp"]["cos"].np[...] = cs.numpy()
        V["inp"]["sin"].np[...] = sn.numpy()
        sp = self.slot_pos[None, :]
        ok = (sp >= 0) & (sp < P) & (sp > pos[:, None] - self.W)
        V["inp"]["mask_s"].np[...] = np.where(ok, 0, NEG)
        t0 = time.perf_counter()
        for si, plan in enumerate(V["plans"]):
            ta = time.perf_counter()
            plan.run()
            self.t_ane += time.perf_counter() - ta
            if si < len(V["qkv"]):
                tg = time.perf_counter()
                qb, kb, vb = V["qkv"][si]
                self.cache.write(si, P, np.asarray(kb.np)[:, :n], np.asarray(vb.np)[:, :n])
                # attention for the n real rows only (padding rows would cost as much as real ones)
                q = np.asarray(qb.np).reshape(self.nkv, self.G, T, self.hd)[:, :, :n].reshape(self.nkv, self.G * n, self.hd)
                o = np.zeros((self.nkv, self.G, T, self.hd), np.float32)
                o[:, :, :n] = self.cache.attend(si, q, P, n).cpu().numpy().reshape(self.nkv, self.G, n, self.hd)
                V["o"][si].np[...] = o.reshape(self.nkv, self.G * T, self.hd)
                self.t_gpu += time.perf_counter() - tg
        self.t_run += time.perf_counter() - t0
        self.commit(V, commit)
        lg = np.asarray(V["logits"].np, np.float32)[:n]
        if want_taps:
            tp = np.concatenate([np.asarray(t.np, np.float32).reshape(self.hid, T)[:, :n].T for t in V["taps"]], 1)
            return lg, tp
        return lg

    def commit(self, V, n):
        """Sliding rings get the first n rows; the full-layer cache already holds them (written at P during the step)."""
        P = self.pos
        if n:
            for (k, v, _), (kn, vn) in zip(self.kv, V["kvout"]):
                slots = (P + np.arange(n)) % self.W
                k.np[:, slots] = np.asarray(kn.np)[:, :n]
                v.np[:, slots] = np.asarray(vn.np)[:, :n]
            self.slot_pos[(P + np.arange(n)) % self.W] = P + np.arange(n)
        self.pos += n


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Ck().d / "tokenizer.json"))


def gen(a):
    tok = tokenizer()
    ids = json.loads(a.ids) if a.ids else tok.encode(a.prompt).ids
    eng = Engine(Ts=sorted({a.rows, a.prefill}))
    print(f"loaded {len(eng.chunks)} chunks + head in {eng.load_s:.1f}s; prompt {len(ids)} tokens", flush=True)
    t0 = time.time()
    lg = None
    for i in range(0, len(ids), a.prefill):
        lg = eng.step(ids[i:i + a.prefill])
    t_pf = time.time() - t0
    out = []
    nxt = int(lg[-1].argmax())
    t1 = time.time()
    eng.t_run = 0.0
    for _ in range(a.n):
        out.append(nxt)
        if nxt in (200001, 200008):
            break
        lg = eng.step([nxt], T=a.rows)
        nxt = int(lg[-1].argmax())
    t_dec = time.time() - t1
    print(tok.decode(out))
    print(json.dumps({"prompt_tokens": len(ids), "prefill_s": round(t_pf, 2), "prefill_tok_s": round(len(ids) / t_pf, 1),
                      "decode_tokens": len(out), "decode_s": round(t_dec, 2), "decode_tok_s": round(len(out) / t_dec, 2),
                      "ms_per_call": round(t_dec / max(len(out), 1) * 1e3, 1),
                      "ane_ms_per_call": round(eng.t_run / max(len(out), 1) * 1e3, 1), "ids": out}))


def check(a):
    import torch
    from muse_ref import Model
    eng = Engine(T=a.rows, max_chunks=a.chunks)
    toks = [200000, 9906, 11, 1268, 527, 499, 3432, 30, 1102, 374, 279]
    ref = Model(eng.ck, n_layers=4 * a.chunks)
    rows = []
    with torch.no_grad():
        for i in range(0, len(toks), eng.T):
            part = toks[i:i + eng.T]
            eng.step(part)
            y = np.asarray(eng.y.np, np.float32).reshape(eng.hid, eng.T)[:, :len(part)].T
            r = ref.hidden(part, list(range(i, i + len(part))))[-1].numpy()
            err = np.abs(y - r).max() / np.abs(r).max()
            cos = (y * r).sum(-1) / np.linalg.norm(y, axis=-1) / np.linalg.norm(r, axis=-1)
            rows.append({"rows": [i, i + len(part)], "max_rel_err": float(err), "min_cos": float(cos.min()),
                         "ref_max": float(np.abs(r).max())})
            print(json.dumps(rows[-1]), flush=True)


def bench(a):
    """Median ANE time of the first --chunks chunks (no head) per T-row call."""
    eng = Engine(T=a.rows, max_chunks=a.chunks)
    eng.step(list(range(1000, 1000 + eng.T)))
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        eng.plan.run()
        ts.append(time.perf_counter() - t0)
    print(json.dumps({"out": str(OUT), "chunks": a.chunks, "rows": a.rows, "ms": round(float(np.median(ts)) * 1e3, 2)}))


class Drafter:
    """The DFlash-2 drafter package (draft / ctx64) + the target head's r16 entry, chained in one plan. Host: the K/V
    ring (slot = pos % W), cos / sin, masks, and the predecessor-conditioned selector walk."""

    def __init__(self, eng: Engine):
        B = eng.B
        self.eng = eng
        self.meta = json.loads((OUT / "drafter.json").read_text())
        self.W, self.T, self.R, self.RP = (self.meta[k] for k in ("W", "T", "R", "RP"))
        self.fs = self.meta["feat_scale"]
        dck = Ck(Path(os.environ.get("MUSE_DRAFTER", "/Volumes/MacOS External Drive/muse-models/int4-assistant")))
        c = dck.cfg
        self.L, self.hd, self.theta = c["num_hidden_layers"], c["head_dim"], c["rope_parameters"]["rope_theta"]
        self.mask_id, self.topk = c["dflash_config"]["mask_token_id"], c["dflash_config"]["selector_top_k"]
        self.pc = dck.raw("candidate_selector.predecessor_codebook").astype(np.float32)
        self.sc = dck.raw("candidate_selector.successor_codebook").astype(np.float32)
        m, dfs = load_pkg(B, OUT / "drafter.aimodel", ["draft", "ctx64"])
        self.model = m
        f = dfs["draft"]
        ins_d, outs_d = self.meta["entries"]["draft"]["inputs"], self.meta["entries"]["draft"]["outputs"]
        self.din = {n: f.buffer("input", n) for n in ins_d}
        self.dout = {n: f.buffer("output", n) for n in outs_d}
        hf = eng.fns[(id(eng.models[-1]), "r16")]
        self.logits = hf.buffer("output", "logits")
        self.plan = B.Plan([f.bind(self.din, self.dout), hf.bind({"x": self.dout["hidden"]}, {"logits": self.logits})])
        g = dfs["ctx64"]
        self.cin = {n: g.buffer("input", n) for n in ("feat", "ctx_cos", "ctx_sin")}
        self.cout = {n: g.buffer("output", n) for n in self.meta["entries"]["ctx64"]["outputs"]}
        self.cplan = B.Plan([g.bind(self.cin, self.cout)])
        self.t_run = 0.0
        self.reset()

    def reset(self):
        for i in range(self.L):
            self.din[f"kc{i}"].np[...] = 0
            self.din[f"vc{i}"].np[...] = 0
        self.slot_pos = np.full(self.W, -10 ** 9)
        self.pending = None   # (feats (n, F), positions) committed by the target, not yet in the ring

    def _write(self, outs, pos):
        slots = np.asarray(pos) % self.W
        n = len(pos)
        for i in range(self.L):
            self.din[f"kc{i}"].np[:, slots] = np.asarray(outs[f"k_new{i}"].np)[:, :n]
            self.din[f"vc{i}"].np[:, slots] = np.asarray(outs[f"v_new{i}"].np)[:, :n]
        self.slot_pos[slots] = pos

    def add_context(self, feats, pos):
        """Queue target features (n, F) at absolute positions; > R rows go through ctx64 now."""
        feats, pos = np.asarray(feats, np.float32), np.asarray(pos)
        if len(pos) > self.W:
            feats, pos = feats[-self.W:], pos[-self.W:]
        if self.pending is not None:
            feats, pos = np.concatenate([self.pending[0], feats]), np.concatenate([self.pending[1], pos])
            self.pending = None
        while len(pos) > self.R:
            n = min(self.RP, len(pos))
            x = np.zeros((feats.shape[1], self.RP), np.float32)
            x[:, :n] = feats[:n].T * self.fs
            self.cin["feat"].np[...] = x.reshape(1, -1, 1, self.RP)
            cs, sn = rope_cs(np.arange(pos[0], pos[0] + self.RP), self.hd, self.theta)
            self.cin["ctx_cos"].np[...], self.cin["ctx_sin"].np[...] = cs.numpy(), sn.numpy()
            t0 = time.perf_counter()
            self.cplan.run()
            self.t_run += time.perf_counter() - t0
            self._write(self.cout, pos[:n])
            feats, pos = feats[n:], pos[n:]
        if len(pos):
            self.pending = (feats, pos)

    def _topk(self, lg):
        """Row-wise top-k indices, as a set (order unspecified, as argpartition's). A row's k-th largest value is >= the
        smallest of k disjoint block maxima, so only the few dozen entries >= that bound need partitioning (~1 ms for
        15 x 202048 vs ~18 ms for argpartition over the full rows)."""
        k, (n, V) = self.topk, lg.shape
        if V % k:
            return np.argpartition(-lg, k, axis=1)[:, :k]
        thr = lg.reshape(n, k, V // k).max(2).min(1)
        cand = np.empty((n, k), np.intp)
        for i in range(n):
            idx = np.flatnonzero(lg[i] >= thr[i])
            cand[i] = idx[np.argpartition(-lg[i, idx], k - 1)[:k]]
        return cand

    def propose(self, anchor, p0):
        """Draft T - 1 tokens after `anchor` at position p0 (pending context rows go in with this call)."""
        T, R, W = self.T, self.R, self.W
        feats, pos = self.pending if self.pending is not None else (np.zeros((0, self.eng.hid * 5), np.float32), np.zeros(0, int))
        nr = len(pos)
        x = np.zeros((feats.shape[1] if nr else self.eng.hid * 5, R), np.float32)
        x[:, :nr] = feats.T * self.fs
        self.din["feat"].np[...] = x.reshape(1, -1, 1, R)
        cpos = np.arange(R) + (pos[0] if nr else p0)
        cs, sn = rope_cs(cpos, self.hd, self.theta)
        self.din["ctx_cos"].np[...], self.din["ctx_sin"].np[...] = cs.numpy(), sn.numpy()
        self.din["anchor"].np[...] = self.eng.embed_raw([anchor]).reshape(1, -1, 1, 1)
        qpos = np.arange(p0, p0 + T)
        cs, sn = rope_cs(qpos, self.hd, self.theta)
        self.din["q_cos"].np[...], self.din["q_sin"].np[...] = cs.numpy(), sn.numpy()
        sp = self.slot_pos[None, :]
        ring_ok = (sp >= 0) & (np.abs(qpos[:, None] - sp) < W)
        new_ok = np.broadcast_to(np.arange(R)[None, :] < nr, (T, R))
        mask = np.concatenate([np.where(ring_ok, 0, NEG), np.where(new_ok, 0, NEG), np.zeros((T, T))], 1)
        self.din["mask"].np[...] = mask
        t0 = time.perf_counter()
        self.plan.run()
        self.t_run += time.perf_counter() - t0
        if nr:
            self._write(self.dout, pos)
            self.pending = None
        lg = np.asarray(self.logits.np, np.float32)[1:T]
        hp = np.asarray(self.dout["hp"].np, np.float32).reshape(-1, T)[:, 1:T].T
        cand = self._topk(lg)
        unary = np.take_along_axis(lg, cand, 1)
        prev, out = int(anchor), []
        for i in range(T - 1):
            s = unary[i] + self.sc[cand[i]] @ (self.pc[prev] * hp[i])
            prev = int(cand[i, int(np.argmax(s))])
            out.append(prev)
        return out


def spec(a):
    """--prompts FILE: JSON {name: ids} run in one process (one load); else --prompt / --ids. --plain: no drafter."""
    tok = tokenizer()
    if a.prompts:
        jobs = json.loads(Path(a.prompts).read_text())
    else:
        jobs = {"prompt": json.loads(a.ids) if a.ids else tok.encode(a.prompt).ids}
    eng = LongEngine(ctx=a.ctx, kv=a.kv, Ts=(8, 16, 64)) if a.long else Engine(Ts=[8, 64] if a.plain else [16, 64])
    dr = Drafter(eng)
    print(f"loaded in {eng.load_s:.1f}s", flush=True)
    for name, ids in jobs.items():
        eng.reset()
        dr.reset()
        r = spec_one(eng, dr, ids, a.n, a.plain)
        r["name"] = name
        ids_out = r.pop("ids")
        text = tok.decode(ids_out)
        print(text[:300].replace("\n", " | "))
        print(json.dumps({k: v for k, v in r.items() if k not in ("acc", "acc_at", "ts")}), flush=True)
        r["ids"] = ids_out
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps({"name": name, "text": text, **r}) + "\n")


def spec_one(eng, dr, ids, n_new, plain=False):
    t0 = time.time()
    lg = None
    for i in range(0, len(ids), 64):
        lg, tp = eng.step(ids[i:i + 64], want_taps=True)
        dr.add_context(tp, np.arange(i, i + len(ids[i:i + 64])))
    t_pf = time.time() - t0
    b = int(lg[-1].argmax())
    out, acc, at, ts = [], [], [], []   # at: output index where each check starts; ts: arrival time of each token
    plain_now, n_plain = plain, 0
    t1 = time.time()
    eng.t_run = dr.t_run = 0.0
    while len(out) < n_new:
        out.append(b)
        ts.append(time.time() - t1)
        if b in (200001, 200008):
            break
        P = eng.pos
        if P + 16 > eng.ctx:
            break
        # long context: the 16-row verify's attention grows ~8x faster with P than a 1-row step's (gpu_attn.py
        # timings, per full layer: 0.9 + 1.69e-4 P ms vs 0.18 + 2.1e-5 P ms); draft only while it is cheaper per token
        # sticky: plain steps feed the drafter no context, so once plain, stay plain (the gap only grows with P)
        tpc = (sum(acc) + len(acc)) / len(acc) if acc else 2.5
        nfull = 13 if isinstance(eng, LongEngine) else 0
        spec_ms = 25 + 182 + nfull * (0.9 + 1.69e-4 * P)
        plain_ms = 152 + nfull * (0.18 + 2.1e-5 * P)
        plain_now = plain_now or bool(nfull and spec_ms / tpc > plain_ms)
        if plain_now:
            lg = eng.step([b], T=min(eng.Ts))
            n_plain += 1
            b = int(lg[0].argmax())
            continue
        d = dr.propose(b, P)
        lg, tp = eng.step([b] + d, commit=0, want_taps=True)
        k = 0   # argmax only the rows the acceptance walk reaches (k + 1 of 16)
        while k < 15 and d[k] == int(lg[k].argmax()):
            k += 1
        eng.commit(eng.v[16], k + 1)
        dr.add_context(tp[:k + 1], np.arange(P, P + k + 1))
        acc.append(k)
        at.append(len(out) - 1)
        stop = False
        for t in d[:k]:
            out.append(t)
            ts.append(time.time() - t1)
            if t in (200001, 200008):
                stop = True
                break
        if stop:
            break
        b = int(lg[k].argmax())
    t_dec = time.time() - t1
    return ({"prompt_tokens": len(ids), "prefill_s": round(t_pf, 2), "decode_tokens": len(out),
                      "decode_s": round(t_dec, 2), "decode_tok_s": round(len(out) / t_dec, 2), "cycles": len(acc),
                      "plain_steps": n_plain,
                      "mean_accepted": round(float(np.mean(acc)), 2) if acc else 0, "tokens_per_cycle": round(len(out) / max(len(acc), 1), 2),
                      "target_ms_per_cycle": round(eng.t_run / max(len(acc), 1) * 1e3, 1),
                      "drafter_ms_per_cycle": round(dr.t_run / max(len(acc), 1) * 1e3, 1), "ids": out,
                      "acc": acc, "acc_at": at, "ts": [round(t, 3) for t in ts]})


def evalkl(a):
    """Teacher-forced next-token log-probs over --ids-file text (first --n tokens): --save ref.npy, or compare to --ref."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Ck().d))
    text = Path(a.text).read_text()
    ids = tok(text, add_special_tokens=True)["input_ids"][:a.n]
    eng = Engine(T=64)
    lps = []
    for i in range(0, len(ids), 64):
        lg = eng.step(ids[i:i + 64]).astype(np.float64)
        lg -= lg.max(1, keepdims=True)
        lps.append((lg - np.log(np.exp(lg).sum(1, keepdims=True))).astype(np.float16))
    lp = np.concatenate(lps)
    if a.save:
        np.save(a.save, lp)
        print(json.dumps({"saved": a.save, "tokens": len(ids)}))
        return
    ref = np.load(a.ref).astype(np.float32)
    lp = lp.astype(np.float32)
    pr = np.exp(ref)
    kl = (pr * (ref - lp)).sum(1)
    nxt = np.array(ids[1:])
    print(json.dumps({"out": str(OUT), "tokens": len(ids), "kl_mean": round(float(kl.mean()), 4),
                      "kl_p99": round(float(np.quantile(kl, 0.99)), 3),
                      "top1_agree": round(float((ref.argmax(1) == lp.argmax(1)).mean()), 4),
                      "ref_nll": round(float(-ref[np.arange(len(nxt)), nxt].mean()), 4),
                      "nll": round(float(-lp[np.arange(len(nxt)), nxt].mean()), 4)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "check", "bench", "spec", "evalkl"])
    ap.add_argument("--prompt", default="Write a haiku about the ocean.")
    ap.add_argument("--ids", default=None, help="JSON list of prompt token ids (instead of --prompt)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--text", default=str(ROOT / "docs/QUANTIZATION.md"))
    ap.add_argument("--save", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--out", default=None, help="spec: append {name, text, stats} JSON lines here")
    ap.add_argument("--long", action="store_true", help="long-context engine (segs + GPU attention)")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--kv", default="f16", choices=["f16", "i8"])
    ap.add_argument("--prefill", type=int, default=64, help="rows per prefill call (a built entry)")
    a = ap.parse_args()
    {"gen": gen, "check": check, "bench": bench, "spec": spec, "evalkl": evalkl}[a.cmd](a)


if __name__ == "__main__":
    main()

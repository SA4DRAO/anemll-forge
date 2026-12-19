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


class Engine:
    def __init__(self, T=8, max_chunks=None, head=True):
        import coreai_bridge as B
        self.B = B
        self.meta = json.loads((OUT / "muse_build.json").read_text())
        self.ck = Ck()
        c = self.c = self.ck.cfg
        self.T, self.ctx, self.W = T, self.meta["ctx"], c["sliding_window"]
        self.nkv, self.hd, self.hid = c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        chunks = sorted(self.meta["chunks"].values(), key=lambda i: i["layers"][0])
        if max_chunks:
            chunks = chunks[:max_chunks]
        self.chunks = chunks
        t0 = time.time()
        self.fns, self.binds, self.kv = [], [], []   # kv: per layer (k_in, v_in, k_out, v_out, sliding)
        shared = None
        prev_y = None
        for info in chunks:
            m = B.Model(OUT / info["file"], compute="ane")
            f = m.function(f"t{T}")
            self.fns.append((m, f))
            if shared is None:
                shared = {n: f.buffer("input", n) for n in ("x", "cos", "sin", "mask_s", "mask_f")}
                self.inp = shared
            ins = dict(shared)
            if prev_y is not None:
                ins["x"] = prev_y
            outs = {"y": f.buffer("output", "y")}
            for j, sl in enumerate(info["sliding"]):
                ins[f"k{j}"], ins[f"v{j}"] = f.buffer("input", f"k{j}"), f.buffer("input", f"v{j}")
                outs[f"kn{j}"], outs[f"vn{j}"] = f.buffer("output", f"kn{j}"), f.buffer("output", f"vn{j}")
                self.kv.append((ins[f"k{j}"], ins[f"v{j}"], outs[f"kn{j}"], outs[f"vn{j}"], sl))
            self.binds.append(f.bind(ins, outs))
            prev_y = outs["y"]
        self.y = prev_y
        if head and "head" in self.meta and not max_chunks:
            m = B.Model(OUT / self.meta["head"]["file"], compute="ane")
            f = m.function(f"t{T}")
            self.fns.append((m, f))
            self.logits = f.buffer("output", "logits")
            self.binds.append(f.bind({"x": prev_y}, {"logits": self.logits}))
        else:
            self.logits = None
        self.plan = B.Plan(self.binds)
        eq, es, eo = self.ck.quant(PFX + "embed_tokens")      # kept in RAM: one row dequantized per token
        self.emb = (eq, es.astype(np.float32), eo.astype(np.float32))
        self.t_run = 0.0
        self.load_s = time.time() - t0
        self.reset()

    def reset(self):
        for k, v, *_ in self.kv:
            k.np[...] = 0
            v.np[...] = 0
        self.pos = 0
        self.slot_pos = np.full(self.W, -10 ** 9)   # position held by each sliding ring slot

    def step(self, toks):
        """Run up to T tokens at positions pos.. ; commit their K / V; return logits (n, vocab) or None."""
        T, n, P = self.T, len(toks), self.pos
        assert 0 < n <= T and P + n <= self.ctx
        eq, es, eo = self.emb
        r = np.asarray(toks)
        e = ((eq[r].reshape(n, -1, 256).astype(np.float32) + eo[r][..., None]) * es[r][..., None]).reshape(n, -1)
        e = e / np.sqrt((e * e).mean(-1, keepdims=True) + self.c["rms_norm_eps"])
        x = np.zeros((self.hid, T), np.float32)
        x[:, :n] = e.T
        self.inp["x"].np[...] = x.reshape(1, self.hid, 1, T)
        pos = np.arange(P, P + T)
        cs, sn = rope_cs(pos, self.hd, self.c["rope_parameters"]["rope_theta"])
        self.inp["cos"].np[...] = cs.numpy()
        self.inp["sin"].np[...] = sn.numpy()
        mf = np.full((T, self.ctx), NEG, np.float32)
        mf[:, :P] = 0
        self.inp["mask_f"].np[...] = mf
        sp = self.slot_pos[None, :]
        ok = (sp >= 0) & (sp < P) & (sp > pos[:, None] - self.W)
        self.inp["mask_s"].np[...] = np.where(ok, 0, NEG)
        t0 = time.perf_counter()
        self.plan.run()
        self.t_run += time.perf_counter() - t0
        for k, v, kn, vn, sl in self.kv:
            knew, vnew = np.asarray(kn.np)[:, :n], np.asarray(vn.np)[:, :n]
            if sl:
                slots = (P + np.arange(n)) % self.W
                k.np[:, slots] = knew
                v.np[:, slots] = vnew
            else:
                k.np[:, P:P + n] = knew
                v.np[:, P:P + n] = vnew
        if any(sl for *_, sl in self.kv):
            self.slot_pos[(P + np.arange(n)) % self.W] = P + np.arange(n)
        self.pos += n
        return None if self.logits is None else np.asarray(self.logits.np, np.float32)[:n]


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Ck().d / "tokenizer.json"))


def gen(a):
    tok = tokenizer()
    ids = json.loads(a.ids) if a.ids else tok.encode(a.prompt).ids
    eng = Engine(T=a.rows)
    print(f"loaded {len(eng.chunks)} chunks + head in {eng.load_s:.1f}s; prompt {len(ids)} tokens", flush=True)
    t0 = time.time()
    lg = None
    for i in range(0, len(ids), eng.T):
        lg = eng.step(ids[i:i + eng.T])
    t_pf = time.time() - t0
    out = []
    nxt = int(lg[-1].argmax())
    t1 = time.time()
    eng.t_run = 0.0
    for _ in range(a.n):
        out.append(nxt)
        if nxt in (200001, 200008):
            break
        lg = eng.step([nxt])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "check", "bench"])
    ap.add_argument("--prompt", default="Write a haiku about the ocean.")
    ap.add_argument("--ids", default=None, help="JSON list of prompt token ids (instead of --prompt)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--chunks", type=int, default=1)
    a = ap.parse_args()
    {"gen": gen, "check": check, "bench": bench}[a.cmd](a)


if __name__ == "__main__":
    main()

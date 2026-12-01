"""Looped depth on the frozen 27B, no training: layers 24-39 run P times per token (each pass with its own fresh
DeltaNet / attention state, as a looped model's per-pass caches would be), with two training-free helpers from the
Looped-Qwen3.8 write-up:

  anchor b  between passes the next pass's input is h0 + b * (m_p - h0), h0 = layer 23's output (pulls the loop back
            toward the pre-loop state so it does not drift)
  cd w      LoopCD: after the last pass, h = rms_match(m_T + w * (m_T - m_{T-1}), m_T), m_0 = h0 (pushes a bit further
            along the last pass's change; with P = 1 it is the same as scaling layers 24-39's update by 1 + w)

Every variant shares the weight loads: layers 0-23 and 40-63 are filled once per forward, each loop layer once per pass.

    MODE=eval python loop.py   next-token NLL, KL(stock || variant) and top-1 agreement on prose / code / math / chinese
                               -> loop_eval.json
    MODE=gen  python loop.py   greedy replies (thinking off) for stock and the variants eval ranked best -> loop_gen.json
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import stream
from stream import DEVICE, P, chat, layer_args, pad, tokenizer

HERE = Path(__file__).resolve().parent
LOOP = range(*map(int, os.environ.get("LOOP", "24,40").split(",")))  # tests: LOOP=1,3 NL=4
VARIANTS = [
    dict(name="stock (1 pass)", P=1),
    dict(name="2 passes", P=2),
    dict(name="3 passes", P=3),
    dict(name="4 passes", P=4),
    dict(name="2 passes, anchor 0.5", P=2, anchor=0.5),
    dict(name="3 passes, anchor 0.5", P=3, anchor=0.5),
    dict(name="1 pass + CD 0.15", P=1, cd=0.15),
    dict(name="2 passes + CD 0.25", P=2, cd=0.25),
    dict(name="3 passes + CD 0.15", P=3, cd=0.15),
    dict(name="3 passes, anchor 0.5 + CD 0.15", P=3, anchor=0.5, cd=0.15),
]
GEN_PROMPTS = [
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? "
    "Answer briefly.",
    "I have 3 apples, buy 2 boxes with 6 apples each, then eat 4. How many apples do I have? Show the steps.",
    "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.",
    "Explain why the sky is blue in two sentences.",
]


def rms_match(x, ref):
    x, ref = x.float(), ref.float()
    s = ref.pow(2).mean(-1, keepdim=True).sqrt() / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return x * s


@torch.no_grad()
def run(groups, variants):
    """groups[v]: list of (B, T) id batches for variant v (the same list object when variants share inputs).
    Returns the final hidden states per variant (list of (B, T, H)), the final norm and lm_head."""
    model, text, fill = stream.build()
    V = len(variants)

    def apply(i, which, H):
        layer = text.layers[i]
        fill(layer, f"{P}layers.{i}.")
        kind = text.config.layer_types[i]
        for v in which:
            out = []
            for h in H[v]:
                masks, pe, pos = layer_args(text, h)
                out.append(layer(h, position_embeddings=pe, attention_mask=masks[kind], position_ids=pos,
                                 past_key_values=None, use_cache=False))
            H[v] = out
        layer.to("meta")
        torch.mps.empty_cache() if DEVICE.type == "mps" else None

    # variants that share an input list share layers 0-23 too
    uniq = list({id(g): g for g in groups}.values())
    owner = [next(k for k, g in enumerate(uniq) if g is groups[v]) for v in range(V)]
    fill(text.embed_tokens, P + "embed_tokens.")
    U = [[text.embed_tokens(b.to(DEVICE)) for b in g] for g in uniq]
    text.embed_tokens.to("meta")
    for i in range(LOOP.start):
        apply(i, range(len(U)), U)
    h0 = [U[owner[v]] for v in range(V)]
    H, m_prev = list(h0), list(h0)
    for p in range(1, max(v["P"] for v in variants) + 1):
        act = [v for v in range(V) if variants[v]["P"] >= p]
        for i in LOOP:
            apply(i, act, H)
        for v in act:
            var = variants[v]
            if p == var["P"]:
                if var.get("cd"):
                    H[v] = [rms_match(m + var["cd"] * (m.float() - r.float()), m).to(m.dtype)
                            for m, r in zip(H[v], m_prev[v])]
            else:
                m_prev[v] = H[v]
                if var.get("anchor") is not None:
                    b = var["anchor"]
                    H[v] = [(a.float() + b * (m.float() - a.float())).to(m.dtype) for a, m in zip(h0[v], H[v])]
        print(f"  pass {p} done ({len(act)} variants)", flush=True)
    m_prev = h0 = U = None
    for i in range(LOOP.stop, stream.NL or len(text.layers)):
        apply(i, range(V), H)
    fill(text.norm, P + "norm.")
    fill(model.lm_head, "lm_head.")
    return H, text.norm, model.lm_head


def eval_rows():
    """(name, rows): 16 WikiText rows of 512 (offsets the atlas did not use) and the atlas corpus's code, math and
    Chinese rows."""
    wiki = np.load(Path.home() / "Models/wikitext/qwen38_test_ids.npy")
    c = np.load(HERE / "atlas" / "corpus.npz")
    names = [str(x) for x in c["names"]]
    by = lambda k: [list(c["ids"][r, :c["lengths"][r]]) for r in range(len(c["cats"])) if names[c["cats"][r]] == k]
    return [("prose", [list(wiki[2500 + i * 9000:2500 + i * 9000 + 512]) for i in range(16)]),
            ("code", by("code")), ("math", by("math")), ("chinese", by("chinese"))]


@torch.no_grad()
def main_eval():
    B = stream.BATCH
    sets = eval_rows()
    batches, meta = [], []                       # meta: (set name, lengths) per batch
    for name, rows in sets:
        for s in range(0, len(rows), B):
            ids, lengths = pad(rows[s:s + B])
            batches.append(ids)
            meta.append((name, lengths))
    groups = [batches] * len(VARIANTS)           # one shared list: layers 0-23 run once
    t0 = time.time()
    H, norm, head = run(groups, VARIANTS)
    print(f"forward {time.time() - t0:.0f}s", flush=True)
    acc = {v["name"]: {} for v in VARIANTS}
    for bi, (name, lengths) in enumerate(meta):
        ids = batches[bi]
        for r, n in enumerate(lengths.tolist()):
            tgt = ids[r, 1:n].to(DEVICE)
            lp0 = torch.log_softmax(head(norm(H[0][bi][r, :n - 1])).float(), -1)
            for v, var in enumerate(VARIANTS):
                lp = lp0 if v == 0 else torch.log_softmax(head(norm(H[v][bi][r, :n - 1])).float(), -1)
                nll = -lp.gather(-1, tgt[:, None])[:, 0]
                kl = (lp0.exp() * (lp0 - lp)).sum(-1)
                agree = (lp.argmax(-1) == lp0.argmax(-1)).float()
                a = acc[var["name"]].setdefault(name, dict(nll=0.0, kl=0.0, agree=0.0, n=0))
                a["nll"] += float(nll.sum()); a["kl"] += float(kl.sum()); a["agree"] += float(agree.sum())
                a["n"] += n - 1
    out = []
    for var in VARIANTS:
        sets_out = {k: dict(ppl=round(float(np.exp(a["nll"] / a["n"])), 3), nll=round(a["nll"] / a["n"], 4),
                            kl=round(a["kl"] / a["n"], 4), top1_agree=round(a["agree"] / a["n"], 4), tokens=a["n"])
                    for k, a in acc[var["name"]].items()}
        tot = {k: sum(a[k] for a in acc[var["name"]].values()) for k in ("nll", "kl", "agree", "n")}
        out.append(dict(**var, sets=sets_out, all=dict(nll=round(tot["nll"] / tot["n"], 4),
                                                      kl=round(tot["kl"] / tot["n"], 4),
                                                      top1_agree=round(tot["agree"] / tot["n"], 4))))
        print(f"{var['name']:34s} nll {out[-1]['all']['nll']:.4f}  kl {out[-1]['all']['kl']:.4f}  "
              f"agree {out[-1]['all']['top1_agree']:.3f}  " +
              "  ".join(f"{k} ppl {s['ppl']}" for k, s in sets_out.items()), flush=True)
    path = Path(os.environ.get("OUT", HERE / "loop_eval.json"))
    path.write_text(json.dumps(dict(loop=[LOOP.start, LOOP.stop - 1], variants=out, seconds=round(time.time() - t0)),
                               indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {path}", flush=True)


@torch.no_grad()
def main_gen():
    ev = json.load(open(HERE / "loop_eval.json"))["variants"]
    ranked = sorted(ev[1:], key=lambda v: v["all"]["nll"])
    pick = [ev[0]] + ranked[:3]
    if not any(v["name"] == "3 passes" for v in pick):
        pick.append(next(v for v in ev if v["name"] == "3 passes"))
    variants = [{k: v[k] for k in ("name", "P", "anchor", "cd") if k in v} for v in pick]
    tok = tokenizer()
    rows = [[tok.encode(chat(p)).ids for p in GEN_PROMPTS] for _ in variants]
    start = [len(r) for r in rows[0]]
    stream.BATCH = len(GEN_PROMPTS)
    ngen = int(os.environ.get("NGEN", "40"))
    t0 = time.time()
    path = Path(os.environ.get("OUT", HERE / "loop_gen.json"))
    for step in range(ngen):
        padded = [pad(r) for r in rows]
        H, norm, head = run([[ids] for ids, _ in padded], variants)
        for v, (ids, lengths) in enumerate(padded):
            h = H[v][0][torch.arange(len(lengths)), torch.from_numpy(lengths - 1).to(DEVICE)]
            for r, t in enumerate(head(norm(h)).float().argmax(-1).tolist()):
                rows[v][r].append(t)
        res = [dict(**var, replies=[dict(prompt=p, reply=tok.decode(rows[v][pi][start[pi]:]))
                                    for pi, p in enumerate(GEN_PROMPTS)]) for v, var in enumerate(variants)]
        path.write_text(json.dumps(dict(ngen=ngen, step=step + 1, variants=res), ensure_ascii=False, indent=1))
        print(f"step {step} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    (main_gen if os.environ.get("MODE") == "gen" else main_eval)()

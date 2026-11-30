"""Sorts every neuron of the atlas into spaces and writes the visualization's data (atlas.json).

Spaces:
  output  what the neuron writes, from the logit lens of W_down[:, n]: the token class most of its top-12 tokens share
          (english word, word piece, number, code, punctuation, CJK, other script), or "mixed"
  role    "token writer" when the lens is sharp (top token z >= Z_WRITER), else "latent" (writes into a direction the
          unembedding doesn't read directly; it feeds later layers)
  input   the corpus category the neuron fires on most, relative to its spread (selectivity >= SEL), else "general"

    ATLAS=<atlas dir> python classify.py
"""
import json
import os
import re
from pathlib import Path

import numpy as np

from stream import tokenizer

ATLAS = Path(os.environ.get("ATLAS", Path(__file__).resolve().parent / "atlas"))
Z_WRITER, SEL, PER_LAYER = 9.0, 1.0, 320
OUT_CLASSES = ["word", "word piece", "number", "code", "punctuation", "CJK", "other script", "mixed"]


def token_class(s):
    t = s.strip()
    if not t:
        return "punctuation"
    if re.fullmatch(r"[一-鿿぀-ヿ가-힯　-〿＀-￯]+", t):
        return "CJK"
    if re.fullmatch(r"[0-9.,]+", t):
        return "number"
    if re.fullmatch(r"[^\w\s]+", t):
        return "punctuation"
    if re.search(r"[_(){}\[\]=<>;#$\\/|`]", t) or re.fullmatch(r"[a-z]+[A-Z]\w*", t):
        return "code"
    if re.fullmatch(r"[A-Za-z']+", t):
        return "word" if s[:1] == " " else "word piece"
    if re.search(r"[^\x00-\x7f]", t):
        return "other script"
    return "mixed"


def main():
    tok = tokenizer()
    c = np.load(ATLAS / "corpus.npz")
    names = [str(x) for x in c["names"]]
    ids, cats = c["ids"], c["cats"]
    files = sorted(ATLAS.glob("layer_*.npz"))
    vocab_cache, vocab = {}, []

    def v(t):
        t = int(t)
        if t not in vocab_cache:
            vocab_cache[t] = len(vocab)
            vocab.append(tok.decode([t]).replace("�", "▯"))  # a partial UTF-8 byte of a multi-byte char
        return vocab_cache[t]

    cls_cache = {}

    def tclass(t):
        t = int(t)
        if t not in cls_cache:
            cls_cache[t] = token_class(tok.decode([t]))
        return cls_cache[t]

    diff = np.load(ATLAS / "diff.npz") if (ATLAS / "diff.npz").exists() else None
    layers, neurons = [], []
    for f in files:
        L = np.load(f)
        li = int(f.stem.split("_")[1])
        # how much the fine-tune moved each neuron's write direction, relative to the layer's median neuron
        ftc = None
        if diff is not None and f"dnorm_{li}" in diff:
            dn = diff[f"dnorm_{li}"]
            ftc = dn / np.median(dn)
        z = L["lens_z"].astype(np.float32)
        top = L["lens_top_i"]
        # output class: majority of the top-8 lens tokens, needing 5 of 8
        oc = []
        for n in range(len(z)):
            cl = [tclass(t) for t in top[n, :8]]
            best = max(set(cl), key=cl.count)
            oc.append(best if cl.count(best) >= 5 else "mixed")
        oc = np.array(oc)
        cm = L["cat_mean"].astype(np.float32)                         # (C, F)
        sd = np.maximum(L["std"].astype(np.float32), 1e-4)
        rel = (cm - cm.mean(0)) / sd                                  # category mean vs the neuron's overall spread
        inc = rel.argmax(0)
        sel = rel.max(0)
        inp = np.where(sel >= SEL, inc, -1)
        writer = z >= Z_WRITER
        layers.append(dict(
            layer=li, z_mean=float(z.mean()), z_p99=float(np.percentile(z, 99)),
            out_counts={k: int(((oc == k) & writer).sum()) for k in OUT_CLASSES},
            in_counts={names[k]: int((inp == k).sum()) for k in range(len(names))} | {"general": int((inp < 0).sum())},
            writers=int(writer.sum()), act_max=float(np.percentile(L["max"].astype(np.float32), 99)),
            # do the neurons the fine-tune moved most lean toward one input category? mean selectivity per category
            # of the top 2% most-changed neurons, against all neurons
            ft_in=None if ftc is None else {names[k]: round(float(rel[k, ftc >= np.percentile(ftc, 98)].mean()
                                                                 - rel[k].mean()), 3) for k in range(len(names))}))
        # neurons exported with full cards: the sharpest writers, the most selective, the strongest firing
        pick = set(np.argsort(-z)[:PER_LAYER // 2]) | set(np.argsort(-sel)[:PER_LAYER // 3]) \
            | set(np.argsort(-L["max"].astype(np.float32))[:PER_LAYER - PER_LAYER // 2 - PER_LAYER // 3])
        w = L["where"]
        for n in sorted(pick):
            ctx = []
            for k in range(3):
                r, p = w[L["act_top_p"][n, k]]
                s = max(0, p - 12)
                ctx.append([[v(t) for t in ids[r, s:p + 1]], int(cats[r]), round(float(L["act_top_v"][n, k]), 2)])
            neurons.append([li, int(n), round(float(z[n]), 1), OUT_CLASSES.index(oc[n]), int(inp[n]),
                            round(float(sel[n]), 2), [v(t) for t in top[n]], [v(t) for t in L["lens_bot_i"][n]],
                            [round(float(x), 2) for x in rel[:, n]], round(float(L["max"][n]), 2),
                            round(float(L["down_norm"][n]), 3), ctx,
                            None if ftc is None else round(float(ftc[n]), 2)])
        print(f.stem, int(writer.sum()), "writers", flush=True)
    if (ATLAS / "diff.json").exists():
        rows = {r["layer"]: r["changed"] for r in json.load(open(ATLAS / "diff.json")) if "layer" in r}
        for l in layers:
            ch = rows.get(l["layer"], {})
            grp = lambda f: [v["rel"] for k, v in ch.items() if f(k) and "sv" in v]
            l["ft_rel"] = {g: round(float(np.mean(x)), 4) if x else 0.0 for g, x in (
                ("MLP out", grp(lambda k: "down_proj" in k)),
                ("MLP in", grp(lambda k: "gate_proj" in k or "up_proj" in k)),
                ("mixer", grp(lambda k: "attn" in k)))}
            l["ft_rank1"] = ch.get("mlp.down_proj.weight", {}).get("rank1")
    out = dict(cats=names, out_classes=OUT_CLASSES, z_writer=Z_WRITER, sel=SEL, layers=layers, vocab=vocab,
               fields=["layer", "neuron", "z", "out", "in", "sel", "up", "down", "profile", "max", "wnorm", "ctx", "ft_change"],
               neurons=neurons)
    (ATLAS / "atlas.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"{len(neurons)} neuron cards, {len(vocab)} tokens -> {ATLAS / 'atlas.json'} "
          f"({(ATLAS / 'atlas.json').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

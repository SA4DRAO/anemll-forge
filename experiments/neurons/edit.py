"""Weight-space edits of the 27B, measured on real replies. Each variant is a set of edits; every variant runs on the
same prompts in one streamed pass per generated token (greedy).

Edit ops (one neuron n at layer L unless noted):
  scale v    activation *= v          the same as multiplying column n of W_down by v (ablate: v = 0)
  add v      activation += v          the same as a down_proj bias of v * W_down[:, n] (how LNewq bakes steering)
  set v      activation  = v
  add_dir v  (layer only) the MLP output += v * |MLP output| * r, r = the refusal direction diff.py found at L

    SPEC=<spec.json> OUT=<result.json> python edit.py
spec: {"prompts": [...], "ngen": 12, "track": [" I", "Sure"],
       "variants": [{"name": "baseline", "edits": []},
                    {"name": "...", "edits": [{"layer": 40, "neuron": 123, "op": "scale", "value": 4}]}]}
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import stream
from stream import DEVICE, chat, forward, pad, tokenizer

HERE = Path(__file__).resolve().parent


def make_edits(variants, diff_npz=None):
    by_layer = {}
    for vi, v in enumerate(variants):
        for e in v["edits"]:
            by_layer.setdefault(e["layer"], []).append((vi, e))
    dirs = np.load(diff_npz) if diff_npz and Path(diff_npz).exists() else None
    edits = {}
    for L, es in by_layer.items():
        def pre(x, b, layer, es=es):
            for vi, e in es:
                if vi != b or e["op"] == "add_dir":
                    continue
                x = x.clone()
                n, v = e["neuron"], e["value"]
                if e["op"] == "scale":
                    x[..., n] *= v
                elif e["op"] == "add":
                    x[..., n] += v
                elif e["op"] == "set":
                    x[..., n] = v
            return x

        def post(y, b, es=es, L=L):
            for vi, e in es:
                if vi == b and e["op"] == "add_dir":
                    r = torch.from_numpy(dirs[f"r_{L}"]).to(y.device, torch.float32)
                    y = (y.float() + e["value"] * y.float().norm(dim=-1, keepdim=True) * r).to(y.dtype)
            return y
        edits[L] = {"pre": pre, "post": post}
    return edits


@torch.no_grad()
def main():
    spec = json.load(open(os.environ["SPEC"]))
    out_path = Path(os.environ.get("OUT", HERE / "edit_result.json"))
    tok = tokenizer()
    prompts, variants = spec["prompts"], spec["variants"]
    stream.BATCH = len(prompts)                                   # one batch per variant: batch index = variant
    edits = make_edits(variants, spec.get("diff", str(HERE / "atlas" / "diff.npz")))
    rows = [tok.encode(chat(p)).ids for _ in variants for p in prompts]
    start = [len(r) for r in rows]
    track = {t: tok.encode(t).ids[0] for t in spec.get("track", [])}
    first = []
    t0 = time.time()
    for step in range(spec.get("ngen", 12)):
        ids, lengths = pad(rows)
        hs, norm, head = forward(ids, edits=edits)
        h = torch.cat(hs)[torch.arange(len(rows)), torch.from_numpy(lengths - 1).to(DEVICE)]
        lp = torch.log_softmax(head(norm(h)).float(), -1)
        nxt = lp.argmax(-1).tolist()
        if step == 0:
            top = lp.topk(5, -1)
            first = [dict(top=[[tok.decode([i]), round(float(np.exp(v)), 4)] for v, i in zip(tv.tolist(), ti.tolist())],
                          track={t: round(float(lp[r, i]), 3) for t, i in track.items()})
                     for r, (tv, ti) in enumerate(zip(top.values, top.indices))]
        for r, t in enumerate(nxt):
            rows[r].append(t)
        print(f"step {step} ({time.time() - t0:.0f}s)", flush=True)
        res = []
        for vi, v in enumerate(variants):
            res.append(dict(name=v["name"], edits=v["edits"], replies=[
                dict(prompt=p, reply=tok.decode(rows[vi * len(prompts) + pi][start[vi * len(prompts) + pi]:]),
                     **first[vi * len(prompts) + pi]) for pi, p in enumerate(prompts)]))
        out_path.write_text(json.dumps(dict(spec=spec, variants=res), ensure_ascii=False, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Neuron atlas of every MLP neuron (64 layers x 17408) in one streamed pass over the probe corpus.

Per layer, OUT/layer_XX.npz holds, for each neuron n:
  output side (weights only): logit lens of its write direction W_down[:, n] through the final norm and lm_head:
    top 12 / bottom 6 token ids and logits, the top token's z-score over the vocabulary (lens sharpness), |W_down[:, n]|
  input side (activations of silu(gate) * up on the corpus): mean, std, max, min, mean per corpus category,
    the 4 highest and 2 lowest activations with their (row, position).
OUT/corpus.npz: the token rows, lengths and categories.

    OUT=<dir> python atlas.py
"""
import os
import time
from pathlib import Path

import numpy as np
import torch

import corpus
from stream import DEVICE, P, Shards, forward, pad

OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parent / "atlas"))


def head():
    sh = Shards()
    wu = sh.get("lm_head.")["weight"].to(DEVICE, torch.bfloat16)          # (V, H)
    g = 1.0 + sh.get(P + "norm.")["weight"].float().to(DEVICE)          # Qwen3.5 RMSNorm scales by (1 + w)
    return wu, g


@torch.no_grad()
def lens(wd, wu, g, chunk=1024):
    """Logit lens of each column of wd (H, F)."""
    dirs = (wd.float().T * g).to(torch.bfloat16)                         # (F, H)
    r = {k: [] for k in ("top_i", "top_v", "bot_i", "bot_v", "z")}
    for s in range(0, len(dirs), chunk):
        lg = (dirs[s:s + chunk] @ wu.T).float()                          # (c, V)
        mu, sd = lg.mean(1, keepdim=True), lg.std(1, keepdim=True)
        lg = (lg - mu) / sd
        v, i = lg.topk(12, 1)
        bv, bi = (-lg).topk(6, 1)
        r["top_i"].append(i), r["top_v"].append(v), r["bot_i"].append(bi), r["bot_v"].append(-bv), r["z"].append(v[:, 0])
    return {k: torch.cat(v).cpu().numpy() for k, v in r.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cats, names = corpus.build()
    ids, lengths = pad(rows)
    np.savez(OUT / "corpus.npz", ids=ids.numpy().astype(np.int32), lengths=lengths, cats=cats, names=np.array(names))
    valid = torch.arange(ids.shape[1])[None] < torch.from_numpy(lengths)[:, None]      # (N, T)
    where = valid.nonzero().numpy().astype(np.int32)                                    # flat valid index -> (row, pos)
    cat_of = torch.from_numpy(cats)[where[:, 0]].to(DEVICE)
    onehot = torch.nn.functional.one_hot(cat_of, len(names)).float()
    onehot = onehot / onehot.sum(0, keepdim=True)
    wu, g = head()
    t0 = time.time()

    @torch.no_grad()
    def on_layer(i, layer, acts):
        t = time.time()
        a = torch.cat([x.reshape(-1, x.shape[-1]) for x in acts]).float()               # (N*T, F) in row order
        a = a[valid.reshape(-1).to(DEVICE)]
        top_v, top_p = a.topk(4, 0)
        bot_v, bot_p = (-a).topk(2, 0)
        out = dict(mean=a.mean(0), std=a.std(0), max=top_v[0], min=-bot_v[0], cat_mean=onehot.T @ a,
                   act_top_v=top_v.T, act_top_p=top_p.T, act_bot_v=-bot_v.T, act_bot_p=bot_p.T,
                   down_norm=layer.mlp.down_proj.weight.float().norm(dim=0))
        out = {k: v.cpu().numpy() for k, v in out.items()}
        out.update({"lens_" + k: v for k, v in lens(layer.mlp.down_proj.weight, wu, g).items()})
        for k in ("act_top_p", "act_bot_p", "lens_top_i", "lens_bot_i"):
            out[k] = out[k].astype(np.int32)
        np.savez(OUT / f"layer_{i:02d}.npz", where=where, **{k: v.astype(np.float16) if v.dtype == np.float32 else v
                                                             for k, v in out.items()})
        print(f"L{i:02d} {time.time() - t:.0f}s (total {time.time() - t0:.0f}s)", flush=True)

    forward(ids, on_layer=on_layer)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()

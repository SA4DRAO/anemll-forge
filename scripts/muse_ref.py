"""Muse Glimmer 1.5 30B (text) reference in torch fp32 from Meta's packed INT4 checkpoint, layer by layer.
Semantics follow llama.cpp src/models/muse-glimmer.cpp (+ conversion/muse_glimmer.py):
  x = rmsnorm(embed[tok])                                   (no weight, eps 1e-5)
  per layer:  h = rmsnorm(x) * (1 + w_in)
              q, k, v, g = proj(h);  q = rmsnorm_head(q) * qk_scale_factor;  k = rmsnorm_head(k)
              rope (rotate_half, HF layout) on sliding layers only; full layers have no position encoding
              o = softmax(q k^T / sqrt(hd) + mask) v      (sliding window 2048 / full causal), GQA 32 / 2
              x = x + rmsnorm(o_proj(o * sigmoid(g)), eps 1e-8) * (1 + w_post_attn)
              x = x + rmsnorm(down(silu(gate(h2)) * up(h2)), eps 1e-8) * (1 + w_post_ff),  h2 = rmsnorm(x) * (1 + w_pre_ff)
  logits = tanh(lm_head(rmsnorm(x) * w_norm) * output_multiplier / 20) * 20
    python scripts/muse_ref.py --tokens 1,2,3 [--layers 4]     # prints top-5 of the last row
Weights stream from MUSE_INT4 (default: the external SSD copy); each layer is dequantized when used."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

MUSE_INT4 = Path(os.environ.get("MUSE_INT4", "/Volumes/MacOS External Drive/muse-models/int4"))
PFX = "model.language_model."


class Ck:
    """Lazy access to the packed INT4 safetensors: raw tensors, and (q, scale, offset) of quantized modules."""

    def __init__(self, d: Path = MUSE_INT4):
        from safetensors import safe_open
        self.d = d = Path(d)
        c = json.loads((d / "config.json").read_text())
        self.cfg = c.get("text_config", c)
        wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.where = wm
        self.files = {f: safe_open(str(d / f), "pt") for f in sorted(set(wm.values())) if (d / f).exists()}
        self.names = set(wm)

    def raw(self, name: str) -> np.ndarray:
        t = self.files[self.where[name]].get_tensor(name)
        return (t.float() if t.dtype == torch.bfloat16 else t).numpy()

    def quant(self, mod: str):
        """mod e.g. 'model.language_model.layers.0.mlp.up_proj' -> q (N, K) uint8 in 0..15, scale, offset (N, K/256) fp16."""
        p = self.raw(mod + ".weight_packed")
        q = np.empty((p.shape[0], p.shape[1] * 2), np.uint8)
        q[:, 0::2], q[:, 1::2] = p & 0x0F, p >> 4
        return q, self.raw(mod + ".weight_scale"), self.raw(mod + ".weight_offset")

    def dense(self, mod: str, rows=None) -> np.ndarray:
        q, s, o = self.quant(mod) if rows is None else (x[rows] for x in self.quant(mod))
        n, k = q.shape
        w = (q.reshape(n, k // 256, 256).astype(np.float32) + o.astype(np.float32)[..., None]) * s.astype(np.float32)[..., None]
        return w.reshape(n, k)

    def embed(self, toks) -> np.ndarray:
        return self.dense(PFX + "embed_tokens", rows=np.asarray(toks))


def rms(x, eps):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def rope_cs(pos, hd=128, theta=500000.0):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    f = torch.as_tensor(pos, dtype=torch.float64)[:, None] * inv[None]
    e = torch.cat([f, f], -1)
    return e.cos().float(), e.sin().float()


def rot_half(t):
    h = t.shape[-1] // 2
    return torch.cat([-t[..., h:], t[..., :h]], -1)


class Layer:
    def __init__(self, ck: Ck, i: int):
        c = ck.cfg
        p = f"{PFX}layers.{i}."
        self.i, self.sliding = i, c["layer_types"][i] == "sliding_attention"
        W = lambda m: torch.from_numpy(ck.dense(p + m))
        N = lambda m: 1 + torch.from_numpy(ck.raw(p + m + ".weight").astype(np.float32))
        self.q, self.k, self.v, self.g, self.o = (W(f"self_attn.{m}_proj") for m in ("q", "k", "v", "gate", "o"))
        self.gate, self.up, self.down = (W(f"mlp.{m}_proj") for m in ("gate", "up", "down"))
        self.n_in, self.n_pa, self.n_pf, self.n_po = (N(m) for m in ("input_layernorm", "post_attention_layernorm",
                                                                       "pre_feedforward_layernorm", "post_feedforward_layernorm"))
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.qs, self.eps, self.peps, self.win = c["qk_scale_factor"], c["rms_norm_eps"], c["post_norm_eps"], c["sliding_window"]
        self.K = self.V = None   # (nkv, S, hd) cache
        self.P = []

    def __call__(self, x, pos):
        T = x.shape[0]
        h = rms(x, self.eps) * self.n_in
        q = (h @ self.q.T).view(T, self.nh, self.hd)
        k = (h @ self.k.T).view(T, self.nkv, self.hd)
        v = (h @ self.v.T).view(T, self.nkv, self.hd)
        q, k = rms(q, self.eps) * self.qs, rms(k, self.eps)
        if self.sliding:
            c, s = rope_cs(pos)
            c, s = c[:, None], s[:, None]
            q, k = q * c + rot_half(q) * s, k * c + rot_half(k) * s
        k, v = k.transpose(0, 1), v.transpose(0, 1)
        self.K = k if self.K is None else torch.cat([self.K, k], 1)
        self.V = v if self.V is None else torch.cat([self.V, v], 1)
        self.P += list(pos)
        P = torch.as_tensor(self.P)
        qp = torch.as_tensor(pos)[:, None]
        ok = P[None] <= qp
        if self.sliding:
            ok &= P[None] > qp - self.win
        g = self.nh // self.nkv
        qh = q.transpose(0, 1).reshape(self.nkv, g * T, self.hd)
        sc = qh @ self.K.transpose(1, 2) / self.hd ** 0.5 + torch.where(ok, 0.0, -1e30).repeat(g, 1)
        o = (torch.softmax(sc, -1) @ self.V).view(self.nh, T, self.hd).transpose(0, 1).reshape(T, -1)
        o = o * torch.sigmoid(h @ self.g.T)
        x = x + rms(o @ self.o.T, self.peps) * self.n_pa
        h2 = rms(x, self.eps) * self.n_pf
        a = torch.nn.functional.silu(h2 @ self.gate.T) * (h2 @ self.up.T)
        return x + rms(a @ self.down.T, self.peps) * self.n_po


class Model:
    def __init__(self, ck: Ck, n_layers=None, keep=True):
        self.ck, self.c = ck, ck.cfg
        self.n = n_layers or self.c["num_hidden_layers"]
        self.keep = keep
        self.layers = {}

    def layer(self, i):
        if i not in self.layers:
            self.layers[i] = Layer(self.ck, i)
        return self.layers[i]

    def hidden(self, toks, pos, upto=None):
        """Residual after layers [0, upto) for the given tokens / positions (layers keep their KV between calls)."""
        x = rms(torch.from_numpy(self.ck.embed(toks)), self.c["rms_norm_eps"])
        outs = [x]
        for i in range(upto if upto is not None else self.n):
            x = self.layer(i)(x, pos)
            outs.append(x)
        return outs

    def logits(self, x):
        w = torch.from_numpy(self.ck.raw(PFX + "norm.weight").astype(np.float32))
        h = rms(x, self.c["rms_norm_eps"]) * w
        lm = torch.from_numpy(self.ck.dense("lm_head"))
        return torch.tanh(h @ lm.T * self.c["output_multiplier"] / self.c["final_logit_softcapping"]) * self.c["final_logit_softcapping"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="200000,9906,11,1268,527,499")
    ap.add_argument("--layers", type=int, default=None)
    a = ap.parse_args()
    toks = [int(t) for t in a.tokens.split(",")]
    ck = Ck()
    m = Model(ck, a.layers)
    with torch.no_grad():
        outs = m.hidden(toks, list(range(len(toks))))
        for i, h in enumerate(outs):
            print(f"after {i:2d} layers: max|x| {h.abs().max():.1f}  rms {h.pow(2).mean().sqrt():.3f}")
        if a.layers is None:
            lg = m.logits(outs[-1][-1:])
            top = torch.topk(lg[0], 5)
            print("top5", top.indices.tolist(), [round(v, 3) for v in top.values.tolist()])


if __name__ == "__main__":
    main()

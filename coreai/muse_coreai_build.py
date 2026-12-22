"""Core AI (ANE) build of Muse Glimmer 1.5 30B (text) from Meta's packed INT4 checkpoint, weights kept exact.

Meta's INT4 (w = (q + offset) * scale per (row, 256-input block)) does not reach the ANE as Core AI's own blockwise
INT4 or as per-block LUTs (both land on the GPU: coreai/probes/muse_int4_probe.py). It does as QLin: one grouped 1x1
conv over the K/256 input blocks whose weights are the integer codes q - 8 (a per-tensor LUT {-8..7}, stored exactly
at 4 bits), times the per-(block, row) scale, summed over blocks, plus the offset term scale * (offset + 8) applied to
the per-block input sums. Same values as Meta's dequant, in fp16.

Layers follow scripts/muse_ref.py (llama.cpp muse-glimmer.cpp). A chunk holds 4 layers (3 sliding + 1 full: the
model's own period) and has one entry per row count T:
  inputs   x (1, hid, 1, T), cos / sin (T, 128), mask_s (T, W) over the sliding ring, mask_f (T, CTX) over the full
           cache, then per layer j: k<j> / v<j> (nkv, L, hd) with L = W (sliding) or CTX (full)
  outputs  y (1, hid, 1, T), per layer kn<j> / vn<j> (nkv, T, hd): the host writes the committed rows into its caches
The head: final RMSNorm + lm_head (INT4, in parts) + output multiplier + tanh softcap -> logits (T, vocab).
    .venv-convert/bin/python coreai/muse_coreai_build.py chunk 0-3 [--ctx 4096] [--rows 8]
    .venv-convert/bin/python coreai/muse_coreai_build.py head
    .venv-convert/bin/python coreai/muse_coreai_build.py all
Env: MUSE_INT4 (checkpoint), MUSE_OUT (default: external SSD muse-models/coreai)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from muse_ref import Ck, PFX  # noqa: E402

OUT = Path(os.environ.get("MUSE_OUT", "/Volumes/MacOS External Drive/muse-models/coreai"))
HERETIC_R = np.load(os.environ["HERETIC_R"]) if os.environ.get("HERETIC_R") else None
HEAD_PARTS = int(os.environ.get("HEAD_PARTS", "8"))
ATT_BLOCK = int(os.environ.get("ATT_BLOCK", "2048"))
# ATT_BLOCK_LONG / ATT_LONG_FROM: history slice width of entries with ctx > ATT_LONG_FROM (fewer, wider slices keep the
# graph of 64K-128K entries small; Forge does the same)
ATT_BLOCK_LONG = int(os.environ.get("ATT_BLOCK_LONG", str(ATT_BLOCK)))
ATT_LONG_FROM = int(os.environ.get("ATT_LONG_FROM", "32768"))
QLIN_SPLIT = int(os.environ.get("QLIN_SPLIT", "13"))  # output-row parts of the MLP QLins (13: 1536 / 512 rows, fastest)
QLIN_ROWS = int(os.environ.get("QLIN_ROWS", "512"))     # if set: every QLin split into parts of about this many rows
KNOWN: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # sha1(fp16 weight) -> (lut (16, 1), idx)
CFG: dict = {}


def wkey(a) -> str:
    a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a
    return hashlib.sha1(np.ascontiguousarray(a, np.float16).tobytes()).hexdigest()


class QLin(nn.Module):
    """Exact Meta INT4 linear (cout, cin) on (1, cin, 1, T) -> (1, cout, 1, T); see the module docstring."""

    def __init__(self, q: np.ndarray, sc: np.ndarray, off: np.ndarray, split: int = 1):
        super().__init__()
        cout, cin = q.shape
        if QLIN_ROWS:
            split = max(1, round(cout / QLIN_ROWS))
        nb = cin // 256
        self.nb, self.cout = nb, cout
        edges = np.linspace(0, cout, split + 1).astype(int)
        self.parts = nn.ModuleList()
        self.sizes = []
        lut = np.arange(-8, 8, dtype=np.float16).reshape(16, 1)
        for a, b in zip(edges[:-1], edges[1:]):
            n = b - a
            qi = (q[a:b].astype(np.int16) - 8).reshape(n, nb, 256).transpose(1, 0, 2).reshape(nb * n, 256)
            w = qi.astype(np.float16)
            KNOWN[wkey(w)] = (lut, (qi + 8).astype(np.uint8))
            c = nn.Conv2d(cin, nb * n, 1, groups=nb, bias=False)
            c.weight = nn.Parameter(torch.from_numpy(w).view(nb * n, 256, 1, 1), requires_grad=False)
            self.parts.append(c)
            self.sizes.append(n)
            self.register_buffer(f"sc{len(self.sizes) - 1}", torch.from_numpy(sc[a:b].T.copy().astype(np.float16)).view(1, nb, n, 1))
        ow = (sc.astype(np.float32) * (off.astype(np.float32) + 8)).astype(np.float16)   # (cout, nb), stays fp16
        self.oc = nn.Conv2d(nb, cout, 1, bias=False)
        self.oc.weight = nn.Parameter(torch.from_numpy(ow).view(cout, nb, 1, 1), requires_grad=False)

    def forward(self, x):
        t = x.shape[-1]
        ys = [(c(x).view(1, self.nb, n, t) * getattr(self, f"sc{i}")).sum(1) for i, (c, n) in enumerate(zip(self.parts, self.sizes))]
        y = (ys[0] if len(ys) == 1 else torch.cat(ys, 1)).view(1, self.cout, 1, t)
        bsum = x.view(1, self.nb, 256, t).sum(2).view(1, self.nb, 1, t)
        return y + self.oc(bsum)


QUANT = os.environ.get("QUANT", "int4")   # int4: Meta's exact INT4 (QLin) | lut4: Forge's LUT4 per tensor + row scale


def _kmeans(samp, n, iters=25):
    """k-means of (N, cd) samples with n centers (torch, MPS if present)."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    x = torch.from_numpy(samp).float().to(dev)
    c = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:n].to(dev)].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        s = torch.zeros_like(c).index_add_(0, a, x)
        k = torch.bincount(a, minlength=n).float()[:, None]
        c = torch.where(k > 0, s / k.clamp_min(1), c)
    return c.cpu().numpy()


def _assign(u, c, rows=4096):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ct = torch.from_numpy(c).float().to(dev)
    out = np.empty(len(u), np.uint8)
    for a in range(0, len(u), rows * 256):
        out[a:a + rows * 256] = torch.cdist(torch.from_numpy(u[a:a + rows * 256]).float().to(dev), ct).argmin(1).cpu().numpy()
    return out


GPTQ_OUT = Path(os.environ.get("GPTQ_OUT", "/Volumes/MacOS External Drive/muse-models/gptq-vq3"))


def gptq_tensors(layer, m):
    from safetensors.numpy import load_file
    f = GPTQ_OUT / ("head.safetensors" if layer == "head" else f"layer_{layer:02d}.safetensors")
    t = load_file(str(f))
    return t[f"{m}.lut"], t[f"{m}.idx"], t[f"{m}.rs"]


class LutLin(nn.Module):
    """Forge-style LUT weights fit to the dequantized INT4 weights, then a per-output-row scale:
    cd=1, n=16: LUT4 per tensor (4 bits / weight); cd=2: vector LUT over pairs of output rows, n=64 (3 bits) or n=16
    (2 bits). A plain palettized 1x1 conv the ANE runs natively."""

    def __init__(self, q: np.ndarray, sc: np.ndarray, off: np.ndarray, split: int = 1, cd: int = 1, n: int = 16, pre=None):
        super().__init__()
        cout, cin = q.shape
        w = ((q.reshape(cout, -1, 256).astype(np.float32) + off[..., None]) * sc[..., None]).reshape(cout, cin)
        if pre is not None:          # (lut (n, cd), idx (cout/cd, cin), rs (cout,)) from scripts/muse_gptq.py
            c, idx, rs = pre[0].astype(np.float16), pre[1], pre[2].astype(np.float32).reshape(-1, 1)
            n, cd = c.shape
        else:
            rs = np.sqrt((w * w).mean(1, keepdims=True)).clip(1e-8)
            u = w / rs
            vec = u.reshape(cout // cd, cd, cin).transpose(0, 2, 1).reshape(-1, cd)        # (cout/cd * cin, cd)
            samp = vec[np.random.default_rng(0).choice(len(vec), 400000)]
            c = _kmeans(samp, n).astype(np.float16)
            idx = _assign(vec, c).reshape(cout // cd, cin)
        wq = c[idx].transpose(0, 2, 1).reshape(cout, cin)
        self.err = float(np.linalg.norm(wq.astype(np.float32) * rs - w) / max(np.linalg.norm(w), 1e-12))
        parts = max(1, round(cout / QLIN_ROWS)) if QLIN_ROWS else 1
        edges = (np.linspace(0, cout // cd, parts + 1).astype(int)) * cd
        self.parts = nn.ModuleList()
        for a, b in zip(edges[:-1], edges[1:]):
            wp = np.ascontiguousarray(wq[a:b])
            KNOWN[wkey(wp)] = (c.reshape(n, cd), idx[a // cd:b // cd])
            cv = nn.Conv2d(cin, b - a, 1, bias=False)
            cv.weight = nn.Parameter(torch.from_numpy(wp).view(b - a, cin, 1, 1), requires_grad=False)
            self.parts.append(cv)
        self.register_buffer("rs", torch.from_numpy(rs.astype(np.float16)).view(1, cout, 1, 1))

    def forward(self, x):
        y = self.parts[0](x) if len(self.parts) == 1 else torch.cat([c(x) for c in self.parts], 1)
        return y * self.rs


def rms_c(x, w, eps):
    """Scale-free RMSNorm over channels of (1, C, 1, T): x / max|x| keeps the squares in [0, 1] in fp16."""
    m = x.abs().amax(1, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(1, keepdim=True) + eps / (m * m)) * w


def rms_last(x, eps):
    m = x.abs().amax(-1, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + eps / (m * m))


def silu(x):  # tanh form (the ANE's native silu has ~1e-3 absolute error near 0)
    return x * 0.5 * (1 + torch.tanh(x * 0.5))


class Layer(nn.Module):
    def __init__(self, ck: Ck, i: int):
        super().__init__()
        c = CFG
        p = f"{PFX}layers.{i}."
        self.i, self.sliding = i, c["layer_types"][i] == "sliding_attention"
        # QUANT: int4 (exact) | lut4 (all LUT4) | vq3 / vq2 (MLP 3- / 2-bit vector LUT, attention LUT4)
        def Q(m, s=1):
            if QUANT == "int4":
                return QLin(*ck.quant(p + m), split=s)
            if QUANT == "gptq3":
                return LutLin(*ck.quant(p + m), pre=gptq_tensors(i, m))
            mlp = m.startswith("mlp.")
            if QUANT in ("vq3", "vq2") and mlp:
                return LutLin(*ck.quant(p + m), cd=2, n=64 if QUANT == "vq3" else 16)
            return LutLin(*ck.quant(p + m))
        self.q, self.k, self.v, self.g, self.o = (Q(f"self_attn.{m}_proj") for m in ("q", "k", "v", "gate", "o"))
        self.gate, self.up, self.down = (Q(f"mlp.{m}_proj", QLIN_SPLIT) for m in ("gate", "up", "down"))
        for m in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            w = (1 + ck.raw(p + m + ".weight").astype(np.float32)).astype(np.float16)
            self.register_buffer(m.split("_")[0] + "_" + m.split("_")[1][:4], torch.from_numpy(w).view(1, -1, 1, 1))
        # HERETIC_R: (52, hidden) refusal directions (scripts/heretic_directions.py). The Heretic model is the base with
        # W' = (I - r r^T) W on o_proj and down_proj, so projecting r out of those outputs gives it with these weights.
        self.register_buffer("r", None if HERETIC_R is None else torch.from_numpy(HERETIC_R[i].astype(np.float16)).view(1, -1, 1, 1))
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.qs, self.eps, self.peps = float(c["qk_scale_factor"]), float(c["rms_norm_eps"]), float(c["post_norm_eps"])

    def attend(self, qg, kt, vt, kh, vh, mask, T):
        """qg (nkv, G*T, hd) rows (g, t); block kt / vt (nkv, T, hd); history kh / vh (nkv, L, hd); mask (T, L).
        Exact softmax over [history | block]: one global max, then exp(s - m) per ATT_BLOCK history slice."""
        G = self.nh // self.nkv
        scale = self.hd ** -0.5
        causal = (1 - torch.tril(torch.ones(T, T, dtype=torch.float16))) * -1e4
        s_b = (qg @ kt.transpose(1, 2)) * scale + causal.repeat(G, 1)
        L = kh.shape[1]
        blk = ATT_BLOCK_LONG if L > ATT_LONG_FROM else ATT_BLOCK
        spans = [(a, min(a + blk, L)) for a in range(0, L, blk)]
        s_h = [(qg @ kh[:, a:b].transpose(1, 2)) * scale + mask[:, a:b].repeat(G, 1) for a, b in spans]
        m = s_b.amax(-1, keepdim=True)
        for s in s_h:
            m = torch.maximum(m, s.amax(-1, keepdim=True))
        e = torch.exp(s_b - m)
        num, den = e @ vt, e.sum(-1, keepdim=True)
        for (a, b), s in zip(spans, s_h):
            e = torch.exp(s - m)
            num = num + e @ vh[:, a:b]
            den = den + e.sum(-1, keepdim=True)
        return num / den

    def pre(self, x, cos, sin):
        """-> qg (nkv, G*T, hd) rows (g, t), kt / vt (nkv, T, hd)."""
        T = x.shape[-1]
        nh, nkv, hd = self.nh, self.nkv, self.hd
        G = nh // nkv
        h = rms_c(x, self.input_laye, self.eps)
        tm = lambda y, c: y.reshape(c, T).transpose(0, 1)
        q = rms_last(tm(self.q(h), nh * hd).reshape(T, nh, hd), self.eps) * self.qs
        k = rms_last(tm(self.k(h), nkv * hd).reshape(T, nkv, hd), self.eps)
        v = tm(self.v(h), nkv * hd).reshape(T, nkv, hd)
        if self.sliding:
            c3, s3 = cos.reshape(T, 1, hd), sin.reshape(T, 1, hd)
            rot = lambda t: torch.cat([-t[..., hd // 2:], t[..., :hd // 2]], -1)
            q, k = q * c3 + rot(q) * s3, k * c3 + rot(k) * s3
        qg = q.reshape(T, nkv, G, hd).permute(1, 2, 0, 3).reshape(nkv, G * T, hd)
        return qg, k.permute(1, 0, 2), v.permute(1, 0, 2)

    def post(self, x, o):
        """x: this layer's residual input, o (nkv, G*T, hd) attention output -> the layer's output."""
        T = x.shape[-1]
        nh, nkv, hd = self.nh, self.nkv, self.hd
        G = nh // nkv
        h = rms_c(x, self.input_laye, self.eps)
        o = o.reshape(nkv, G, T, hd).permute(2, 0, 1, 3).reshape(T, nh * hd)
        o = o.transpose(0, 1).reshape(1, nh * hd, 1, T)
        o = o * torch.sigmoid(self.g(h))
        x = x + rms_c(self.unr(self.o(o)), self.post_atte, self.peps)
        h2 = rms_c(x, self.pre_feed, self.eps)
        a = silu(self.gate(h2)) * self.up(h2)
        return x + rms_c(self.unr(self.down(a)), self.post_feed, self.peps)

    def unr(self, y):
        return y if self.r is None else y - self.r * (y * self.r).sum(1, keepdim=True)

    def forward(self, x, cos, sin, mask, kh, vh):
        qg, kt, vt = self.pre(x, cos, sin)
        o = self.attend(qg, kt, vt, kh, vh, mask, x.shape[-1])
        return self.post(x, o), kt, vt


class Seg(nn.Module):
    """Long-context segment: [post-attention half of full layer F] + sliding layers + [pre-attention half of the next
    full layer]. The full layers' attention runs outside (scripts/gpu_attn.py), so nothing here depends on the context
    length. Inputs x (the residual entering F, or the embedding), o (F's attention output), cos, sin, mask_s, k<j> /
    v<j> (sliding rings); outputs y (the residual entering the next full layer, or the last hidden state), q / kf / vf
    (its q (nkv, G*T, hd), k / v (nkv, T, hd)), kn<j> / vn<j>, tap<j>."""

    def __init__(self, post, sliding: nn.ModuleList, pre, T: int):
        super().__init__()
        self.postl, self.sl, self.prel, self.T = post, sliding, pre, T
        self.W = CFG["sliding_window"]
        self.taps = [j for j, l in enumerate(sliding) if l.i in TAPS]

    def input_names(self):
        return ["x"] + (["o"] if self.postl is not None else []) + ["cos", "sin", "mask_s"] + \
            [f"{s}{j}" for j in range(len(self.sl)) for s in "kv"]

    def output_names(self):
        return ["y"] + (["q", "kf", "vf"] if self.prel is not None else []) + \
            [f"{s}n{j}" for j in range(len(self.sl)) for s in "kv"] + [f"tap{j}" for j in self.taps]

    def forward(self, x, *args):
        if self.postl is not None:
            o, args = args[0], args[1:]
            x = self.postl.post(x, o)
        cos, sin, mask_s, kv = args[0], args[1], args[2], args[3:]
        outs, taps = [], []
        for j, layer in enumerate(self.sl):
            x, kt, vt = layer(x, cos, sin, mask_s, kv[2 * j], kv[2 * j + 1])
            outs += [kt, vt]
            if j in self.taps:
                taps.append(x * 1)
        pre = list(self.prel.pre(x, cos, sin)) if self.prel is not None else []
        return (x * 1, *pre, *outs, *taps)

    def example(self):
        T, hd, nkv, nh = self.T, CFG["head_dim"], CFG["num_key_value_heads"], CFG["num_attention_heads"]
        z = lambda *s: torch.zeros(*s, dtype=torch.float16)
        ex = [z(1, CFG["hidden_size"], 1, T)] + ([z(nkv, nh // nkv * T, hd)] if self.postl is not None else [])
        ex += [z(T, hd), z(T, hd), z(T, self.W)]
        for _ in self.sl:
            ex += [z(nkv, self.W, hd), z(nkv, self.W, hd)]
        return tuple(ex)


TAPS = (1, 13, 25, 37, 49)   # DFlash-2 drafter features: residual after these layers (0-based)


class Entry(nn.Module):
    def __init__(self, layers: nn.ModuleList, T: int, ctx: int):
        super().__init__()
        self.layers, self.T, self.ctx = layers, T, ctx
        self.W = CFG["sliding_window"]
        self.taps = [j for j, l in enumerate(layers) if l.i in TAPS]

    def input_names(self):
        return ["x", "cos", "sin", "mask_s", "mask_f"] + [f"{s}{j}" for j in range(len(self.layers)) for s in "kv"]

    def output_names(self):
        return ["y"] + [f"{s}n{j}" for j in range(len(self.layers)) for s in "kv"] + [f"tap{j}" for j in self.taps]

    def forward(self, x, cos, sin, mask_s, mask_f, *kv):
        outs, taps = [], []
        for j, layer in enumerate(self.layers):
            x, kt, vt = layer(x, cos, sin, mask_s if layer.sliding else mask_f, kv[2 * j], kv[2 * j + 1])
            outs += [kt, vt]
            if j in self.taps:
                taps.append(x * 1)
        return (x, *outs, *taps)

    def example(self):
        T, hd, nkv = self.T, CFG["head_dim"], CFG["num_key_value_heads"]
        z = lambda *s: torch.zeros(*s, dtype=torch.float16)
        ex = [z(1, CFG["hidden_size"], 1, T), z(T, hd), z(T, hd), z(T, self.W), z(T, self.ctx)]
        for layer in self.layers:
            L = self.W if layer.sliding else self.ctx
            ex += [z(nkv, L, hd), z(nkv, L, hd)]
        return tuple(ex)


class Head(nn.Module):
    """raw=True: lm_head(norm(x)) only (the DFlash-2 drafter's selector reads raw logits, as llama.cpp with Meta's
    drafter GGUF); else with the output multiplier and the tanh softcap (the target's logits)."""
    def __init__(self, ck: Ck, T: int, raw: bool = False, normw=None):
        super().__init__()
        self.T, self.raw = T, raw
        nw = ck.raw(PFX + "norm.weight") if normw is None else normw
        self.register_buffer("normw", torch.from_numpy(nw.astype(np.float16)).view(1, -1, 1, 1))
        q, sc, off = ck.quant("lm_head")
        v = self.vocab = q.shape[0]
        step = -(-v // (HEAD_PARTS * 512)) * 512        # parts of whole 512-row QLin pieces: pad the vocab
        pad = step * HEAD_PARTS - v
        q = np.concatenate([q, np.full((pad, q.shape[1]), 8, np.uint8)])            # q - 8 = 0
        sc = np.concatenate([sc, np.zeros((pad, sc.shape[1]), sc.dtype)])
        off = np.concatenate([off, np.zeros((pad, off.shape[1]), off.dtype)])
        if QUANT == "gptq3":       # per-part exports (rows a .. a + step of the unpadded head); padding rows: scale 0
            parts = []
            for a in range(0, v, step):
                lut, idx, rs = gptq_tensors("head", f"lm_head.{a}")
                padn = step - idx.shape[0]
                idx = np.concatenate([idx, np.zeros((padn, idx.shape[1]), np.uint8)])
                rs = np.concatenate([rs, np.zeros(padn, rs.dtype)])
                parts.append(LutLin(q[a:a + step], sc[a:a + step], off[a:a + step], pre=(lut, idx, rs)))
            self.parts = nn.ModuleList(parts)
        else:
            Lin = QLin if QUANT == "int4" else LutLin
            self.parts = nn.ModuleList(Lin(q[a:a + step], sc[a:a + step], off[a:a + step]) for a in range(0, v, step))
        self.mult = float(CFG["output_multiplier"]) / float(CFG["final_logit_softcapping"])
        self.cap = float(CFG["final_logit_softcapping"])

    def forward(self, x):
        h = x if self.raw else rms_c(x, self.normw, float(CFG["rms_norm_eps"]))   # raw: x is already normed
        lg = torch.cat([p(h).reshape(-1, self.T).transpose(0, 1) for p in self.parts], 1)[:, :self.vocab]
        return lg if self.raw else torch.tanh(lg * self.mult) * self.cap

    def example(self):
        return (torch.zeros(1, CFG["hidden_size"], 1, self.T, dtype=torch.float16),)


_PAL_BITS = None


def patch_palettizer():
    """Store the registered weights exactly (their LUT / indices); leave every other weight uncompressed fp16."""
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    if getattr(wp, "_muse_patched", False):
        return

    def compress(original_data, mode, *args, **kwargs):
        global _PAL_BITS
        known = KNOWN.get(wkey(original_data))
        _PAL_BITS = None if known is None else int(np.log2(known[0].shape[0]))
        if known is None:
            return None
        lut, idx = known
        extra = (1,) * (original_data.ndim - 2)
        return LutParams(indices=idx.reshape(*idx.shape, *extra).astype(np.uint8),
                         lut=lut.reshape(*(1,) * original_data.ndim, *lut.shape), vector_axis=0 if lut.shape[1] > 1 else None)
    wp._blockwise_compress = compress
    it = wp.IntegerType

    class _IndexType:  # index width from the LUT just compressed (as qwen38_coreai_build): 16 -> 4 bits, 64 -> 6
        get_signed = staticmethod(it.get_signed)

        @staticmethod
        def get_unsigned(n):
            return it.get_unsigned(n if _PAL_BITS is None else _PAL_BITS)
    wp.IntegerType = _IndexType
    wp._is_cluster_dim_valid = lambda op, cluster_dim, channel_axis: list(op.result.type.shape)[channel_axis] % cluster_dim == 0
    wp._muse_patched = True


def save_program(entries, out: Path) -> float:
    import coreai_torch
    from coreai_opt.casting import cast_to_16_bit_precision
    from coreai_opt.coreai_utils.common import CompressionGranularity
    from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    for name, mod, ins, outs in entries:
        ep = torch.export.export(mod, mod.example(), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=name)
    prog = conv.to_coreai()
    patch_palettizer()
    prog = palettize_weights(prog, lut_dtype=None, n_bits=4, granularity=CompressionGranularity.PER_TENSOR,
                             cluster_dim=2 if QUANT in ('vq3', 'vq2', 'gptq3') else 1, weight_num_threshold=1024, enable_fast_kmeans_mode=False)
    prog.optimize()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out, ignore_errors=True)
    prog.save_asset(out)
    del prog, conv
    gc.collect()
    mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"   saved {out.name}: {mb:.0f} MB", flush=True)
    return mb


def build_chunk(ck, layers, ctx, rows, name=None, ctxs=()):
    """Entries t<T> at the base ctx, plus t<T>_c<C> for every extra context size C (same weights, one package)."""
    t0 = time.time()
    KNOWN.clear()
    mods = nn.ModuleList(Layer(ck, i) for i in layers).eval().to(torch.float16)
    entries = []
    for C in [ctx, *ctxs]:
        for T in rows:
            e = Entry(mods, T, C)
            entries.append((f"t{T}" if C == ctx else f"t{T}_c{C}", e, e.input_names(), e.output_names()))
    errs = [m.err for m in mods.modules() if isinstance(m, LutLin)]
    if errs:
        print(f"   fit rel err vs INT4: mean {np.mean(errs):.4f} max {np.max(errs):.4f}", flush=True)
    name = name or f"chunk_L{layers[0]:02d}-{layers[-1]:02d}"
    mb = save_program(entries, OUT / f"{name}.aimodel")
    print(f"chunk {layers[0]}-{layers[-1]} in {time.time() - t0:.0f}s", flush=True)
    return {"file": f"{name}.aimodel", "layers": [layers[0], layers[-1]], "sliding": [m.sliding for m in mods],
            "entries": [x[0] for x in entries], "taps": entries[0][1].taps, "mb": round(mb)}


def build_seg(ck, k, rows):
    """Segment k: post of full layer 4k-1 (k > 0), sliding layers 4k..4k+2, pre of full layer 4k+3 (if it exists)."""
    t0 = time.time()
    KNOWN.clear()
    n = CFG["num_hidden_layers"]
    post = Layer(ck, 4 * k - 1).eval().to(torch.float16) if k > 0 else None
    sl = nn.ModuleList(Layer(ck, i) for i in range(4 * k, min(4 * k + 3, n))).eval().to(torch.float16)
    pre = Layer(ck, 4 * k + 3).eval().to(torch.float16) if 4 * k + 3 < n else None
    for l in [post, pre, *sl]:
        assert l is None or l.sliding == (l.i % 4 != 3), l.i
    entries = []
    for T in rows:
        e = Seg(post, sl, pre, T)
        entries.append((f"t{T}", e, e.input_names(), e.output_names()))
    name = f"seg_{k:02d}"
    mb = save_program(entries, OUT / f"{name}.aimodel")
    print(f"{name} in {time.time() - t0:.0f}s", flush=True)
    return {"file": f"{name}.aimodel", "k": k, "post": None if post is None else post.i, "sliding": [l.i for l in sl],
            "pre": None if pre is None else pre.i, "entries": [x[0] for x in entries], "taps": entries[0][1].taps,
            "inputs": entries[0][1].input_names(), "outputs": entries[0][1].output_names(), "mb": round(mb)}


def build_head(ck, rows):
    t0 = time.time()
    KNOWN.clear()
    entries = []
    for T in rows:
        h = Head(ck, T).eval().to(torch.float16)
        entries.append((f"t{T}", h, ["x"], ["logits"]))
    hr = Head(ck, 16, raw=True).eval().to(torch.float16)   # drafter rows (drafter-normed hidden in, raw logits out)
    entries.append(("r16", hr, ["x"], ["logits"]))
    mb = save_program(entries, OUT / "head.aimodel")
    print(f"head in {time.time() - t0:.0f}s", flush=True)
    return {"file": "head.aimodel", "entries": [x[0] for x in entries], "mb": round(mb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["chunk", "head", "all", "segs"])
    ap.add_argument("layers", nargs="?", default="0-3")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--rows", default="8")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ctxs", default="", help="extra context sizes, e.g. 16384,32768,65536,131072")
    a = ap.parse_args()
    ck = Ck()
    CFG.update(ck.cfg)
    rows = [int(r) for r in a.rows.split(",")]
    ctxs = [int(c) for c in a.ctxs.split(",") if c]
    if a.cmd == "segs":   # long-context layout: OUT/segs.json, packages seg_00..seg_13 + head
        sp = OUT / "segs.json"
        meta = json.loads(sp.read_text()) if sp.exists() else {}
        if meta.get("rows") != rows:
            meta = {"rows": rows, "segs": {}}
        todo = [int(v) for v in a.layers.split(",")] if a.layers != "0-3" else list(range(CFG["num_hidden_layers"] // 4 + 1))
        with torch.no_grad():
            for k in todo:
                meta["segs"][f"{k:02d}"] = build_seg(ck, k, rows)
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(json.dumps(meta, indent=1))
                gc.collect()
            if not (OUT / "head.aimodel").exists() or set(json.loads((OUT / "muse_build.json").read_text())["head"]["entries"]) < {f"t{r}" for r in rows} | {"r16"}:
                meta["head"] = build_head(ck, rows)
            else:
                meta["head"] = json.loads((OUT / "muse_build.json").read_text())["head"]
            sp.write_text(json.dumps(meta, indent=1))
        return
    meta_p = OUT / "muse_build.json"
    fresh = {"chunks": {}, "ctx": a.ctx, "rows": rows, "ctxs": ctxs}
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else fresh
    if meta.get("ctx") != a.ctx or meta.get("rows") != rows or meta.get("ctxs", []) != ctxs:
        meta = {**fresh, **({"head": meta["head"]} if "head" in meta else {})}
    plans = []
    if a.cmd == "chunk":
        lo, hi = (int(v) for v in a.layers.split("-"))
        plans = [list(range(lo, hi + 1))]
    elif a.cmd == "all":
        plans = [list(range(i, i + 4)) for i in range(0, CFG["num_hidden_layers"], 4)]
    with torch.no_grad():
        for layers in plans:
            info = build_chunk(ck, layers, a.ctx, rows, a.name, ctxs)
            meta["chunks"][info["file"]] = info
            meta_p.parent.mkdir(parents=True, exist_ok=True)
            meta_p.write_text(json.dumps(meta, indent=1))
            gc.collect()
        if a.cmd in ("head", "all"):
            meta["head"] = build_head(ck, rows)
            meta_p.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

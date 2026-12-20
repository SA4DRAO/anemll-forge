"""Core AI build of Meta's Muse Glimmer 1.5 DFlash-2 drafter (-INT4-assistant, 5 layers): coreai/dflash2_coreai_build.py's
graph (host-owned K/V ring of W = 2048 slots, new context rows' K/V returned for the host to commit, attention over
[ring | new context rows | block]) with Muse's sizes and Meta's INT4 weights stored exactly (muse_coreai_build.QLin).
Block = 16 rows [anchor, mask x 15], raw target embedding rows (as llama.cpp). The draft logits come from the target
head package's r16 entry (raw lm_head of the drafter-normed hidden); the selector walk runs on the host.
Entries: draft (R = 16 new context rows + the block) and ctx64 (64 context rows, prompt ingestion).
    .venv-convert/bin/python coreai/muse_drafter_build.py      # -> $MUSE_OUT/drafter.aimodel + drafter.json"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coreai"))
sys.path.insert(0, str(ROOT / "scripts"))
import muse_coreai_build as M  # noqa: E402
from muse_ref import Ck, PFX  # noqa: E402

DRAFTER = Path(os.environ.get("MUSE_DRAFTER", "/Volumes/MacOS External Drive/muse-models/int4-assistant"))
W, T, R, RP = 2048, 16, 16, 64
FEAT_SCALE = float(os.environ.get("FEAT_SCALE", "0.03125"))   # host scales the target features (fc -> RMSNorm: invariant)
f16 = torch.float16
torch.set_grad_enabled(False)


def lin(qso, mlp):
    """M.QUANT: int4 exact (QLin) | lut4 | vq3 / vq2 (MLP vector LUT), as the target."""
    if M.QUANT == "int4":
        return M.QLin(*qso)
    if M.QUANT in ("vq3", "vq2") and mlp:
        return M.LutLin(*qso, cd=2, n=64 if M.QUANT == "vq3" else 16)
    return M.LutLin(*qso)


def rms_robust(x, w, dim, eps):
    m = x.abs().amax(dim, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(dim, keepdim=True) + eps / (m * m)) * w


def rope(t, cos, sin):
    h = t.shape[-1] // 2
    return t * cos + torch.cat([-t[..., h:], t[..., :h]], -1) * sin


def heads(x, n, rows, hd=128):
    return x.reshape(n, hd, rows).permute(0, 2, 1)


class Layer(nn.Module):
    def __init__(self, ck: Ck, cfg, i):
        super().__init__()
        p = f"layers.{i}."
        self.i, self.eps = i, float(cfg["rms_norm_eps"])
        self.nh, self.nkv, self.hd, self.C = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["hidden_size"]
        self.g = self.C // cfg["dflash_config"]["conv_group_size"]
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, n, lin(ck.quant(p + "self_attn." + n), False))
        for n in ("gate_proj", "up_proj", "down_proj"):
            setattr(self, n, lin(ck.quant(p + "mlp." + n), True))
        for n, k in (("akp", "attention_conv"), ("mkp", "mlp_conv")):
            w = ck.raw(p + k + ".kernel_projection.weight")
            c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
            c.weight = nn.Parameter(torch.from_numpy(w.astype(np.float16)).view(*w.shape, 1, 1), requires_grad=False)
            setattr(self, n, c)
        t = lambda k, *s: torch.from_numpy(ck.raw(p + k).astype(np.float16)).reshape(*s)  # noqa: E731
        self.register_buffer("in_ln", t("input_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("post_ln", t("post_attention_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("q_norm", t("self_attn.q_norm.weight", -1))
        self.register_buffer("k_norm", t("self_attn.k_norm.weight", -1))
        self.register_buffer("abase", t("attention_conv.base_kernel", 2, 2, self.C))
        self.register_buffer("mbase", t("mlp_conv.base_kernel", 2, 2, self.C))

    def gconv(self, u, coef, base, rows):
        """out[t] = (base0 + coef0[t]) u[t] + (base1 + coef1[t]) u[t - 1], u[-1] = 0, 16 channels per group."""
        g = self.g
        u3 = u.reshape(g, 16, rows)
        b = base.reshape(2, g, 16, 1)
        shifted = torch.cat([torch.zeros(g, 16, 1, dtype=u.dtype), u3[..., :rows - 1]], 2)
        return ((coef[0] + b[0]) * u3 + (coef[1] + b[1]) * shifted).reshape(1, self.C, 1, rows)

    def ctx_kv(self, fused, cos, sin, rows):
        k = rope(rms_robust(heads(self.k_proj(fused), self.nkv, rows), self.k_norm, -1, self.eps), cos, sin)
        return k, heads(self.v_proj(fused), self.nkv, rows)

    def forward(self, x, kc, vc, kx, vx, q_cos, q_sin, mask):
        nh, nkv, hd, g = self.nh, self.nkv, self.hd, self.g
        grp = nh // nkv
        n = rms_robust(x, self.in_ln, 1, self.eps)
        dyn = self.akp(n).reshape(2, 2, g, 1, T)
        a = self.gconv(n, dyn[0], self.abase[0], T)
        q = rope(rms_robust(heads(self.q_proj(a), nh, T), self.q_norm, -1, self.eps), q_cos, q_sin)
        kb = rope(rms_robust(heads(self.k_proj(a), nkv, T), self.k_norm, -1, self.eps), q_cos, q_sin)
        vb = heads(self.v_proj(a), nkv, T)
        qg = q.reshape(nkv, grp * T, hd)
        nr = kx.shape[1]
        s = torch.cat([qg @ kc.transpose(1, 2), qg @ kx.transpose(1, 2), qg @ kb.transpose(1, 2)], 2) * hd ** -0.5
        s = s.reshape(nkv, grp, T, W + nr + T) + mask
        pr = torch.softmax(s, -1).reshape(nkv, grp * T, W + nr + T)
        o = pr[..., :W] @ vc + pr[..., W:W + nr] @ vx + pr[..., W + nr:] @ vb
        o = self.o_proj(o.reshape(nh, T, hd).permute(0, 2, 1).reshape(1, nh * hd, 1, T))
        x = x + self.gconv(o, dyn[1], self.abase[1], T)
        n = rms_robust(x, self.post_ln, 1, self.eps)
        dyn = self.mkp(n).reshape(2, 2, g, 1, T)
        m = self.gconv(n, dyn[0], self.mbase[0], T)
        y = self.down_proj(M.silu(self.gate_proj(m)) * self.up_proj(m))
        return x + self.gconv(y, dyn[1], self.mbase[1], T)


class Core(nn.Module):
    def __init__(self, ck: Ck, cfg, mask_emb):
        super().__init__()
        self.L, self.C, self.eps = cfg["num_hidden_layers"], cfg["hidden_size"], float(cfg["rms_norm_eps"])
        self.F = len(cfg["dflash_config"]["target_layer_ids"]) * self.C
        # DRAFT_FC_INT4=1: keep the wide fc (5 x hidden inputs) in exact INT4 when the rest is a LUT format
        self.fc = M.QLin(*ck.quant("fc")) if os.environ.get("DRAFT_FC_INT4") == "1" else lin(ck.quant("fc"), False)
        self.register_buffer("hidden_norm", torch.from_numpy(ck.raw("hidden_norm.weight").astype(np.float16)).view(1, -1, 1, 1))
        self.layers = nn.ModuleList(Layer(ck, cfg, i) for i in range(self.L))
        self.register_buffer("norm", torch.from_numpy(ck.raw("norm.weight").astype(np.float16)).view(1, -1, 1, 1))
        w = ck.raw("candidate_selector.hidden_projection.weight")
        self.sel = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        self.sel.weight = nn.Parameter(torch.from_numpy(w.astype(np.float16)).view(*w.shape, 1, 1), requires_grad=False)
        self.register_buffer("mask_emb", torch.from_numpy(mask_emb.astype(np.float16)).view(1, -1, 1, 1))

    def context(self, feat, cos, sin, rows):
        fused = rms_robust(self.fc(feat), self.hidden_norm, 1, self.eps)
        return [l.ctx_kv(fused, cos, sin, rows) for l in self.layers]


class DraftEntry(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def names(self):
        L = self.core.L
        ins = ["feat", "ctx_cos", "ctx_sin", "anchor", "q_cos", "q_sin", "mask"] + [f"{s}{i}" for i in range(L) for s in ("kc", "vc")]
        return ins, [f"{s}_new{i}" for i in range(L) for s in ("k", "v")] + ["hp", "hidden"]

    def example(self):
        c = self.core
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        return (z(1, c.F, 1, R), z(R, 128), z(R, 128), z(1, c.C, 1, 1), z(T, 128), z(T, 128), z(T, W + R + T),
                *[z(8, W, 128) for _ in range(2 * c.L)])

    def forward(self, feat, ctx_cos, ctx_sin, anchor, q_cos, q_sin, mask, *ring):
        c = self.core
        kv = c.context(feat, ctx_cos, ctx_sin, R)
        x = torch.cat([anchor, c.mask_emb.expand(1, c.C, 1, T - 1)], 3)
        for i, l in enumerate(c.layers):
            x = l(x, ring[2 * i], ring[2 * i + 1], kv[i][0], kv[i][1], q_cos, q_sin, mask)
        h = rms_robust(x, c.norm, 1, c.eps)
        return (*[t for k, v in kv for t in (k, v)], c.sel(h), h)


class CtxEntry(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def names(self):
        return ["feat", "ctx_cos", "ctx_sin"], [f"{s}_new{i}" for i in range(self.core.L) for s in ("k", "v")]

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        return z(1, self.core.F, 1, RP), z(RP, 128), z(RP, 128)

    def forward(self, feat, ctx_cos, ctx_sin):
        return tuple(t for k, v in self.core.context(feat, ctx_cos, ctx_sin, RP) for t in (k, v))


def main():
    t0 = time.time()
    ck = Ck(DRAFTER)
    cfg = ck.cfg
    assert cfg["sliding_window"] == W and cfg["dflash_config"]["block_size"] == T
    tck = Ck()
    q, s, o = tck.quant(PFX + "embed_tokens")
    mid = cfg["dflash_config"]["mask_token_id"]
    mask_emb = ((q[mid].reshape(-1, 256).astype(np.float32) + o[mid][:, None]) * s[mid][:, None]).reshape(-1)
    M.KNOWN.clear()
    core = Core(ck, cfg, mask_emb).eval().to(f16)
    print(f"modules built ({time.time() - t0:.0f}s)", flush=True)
    entries = []
    for name, e in (("draft", DraftEntry(core)), ("ctx64", CtxEntry(core))):
        ins, outs = e.names()
        entries.append((name, e, ins, outs))
    mb = M.save_program(entries, M.OUT / "drafter.aimodel")
    (M.OUT / "drafter.json").write_text(json.dumps({
        "W": W, "T": T, "R": R, "RP": RP, "feat_scale": FEAT_SCALE, "taps": cfg["dflash_config"]["target_layer_ids"],
        "mb": round(mb), "entries": {n: {"inputs": i, "outputs": o} for n, _, i, o in entries}}, indent=1))
    print(f"built drafter.aimodel ({mb:.0f} MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

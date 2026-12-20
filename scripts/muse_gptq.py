"""GPTQ for Muse Glimmer 1.5 into Forge's ANE formats, starting from Meta's INT4 weights (dequantized exactly):
MLP gate / up / down -> vector LUT over pairs of output rows (2 x 64 = 3 bits / weight); attention q / k / v / gate /
o and the LM head -> LUT4 per tensor; per-output-row scales everywhere. Calibration activations come from the INT4
model itself (fp32, GPU), layer by layer; each layer's inputs are the INT4 model's outputs (not the quantized ones).
    .venv/bin/python scripts/muse_gptq.py [--seqs 48 --len 512] [--layers 0-51] [--head]
Output: $GPTQ_OUT/layer_XX.safetensors (+ head.safetensors) with <name>.lut (n, cd) fp16, .idx (rows/cd, cols) uint8,
.rs (rows,) fp16; read by coreai/muse_coreai_build.py with QUANT=gptq3."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from muse_ref import Ck, PFX, rope_cs, rot_half  # noqa: E402

DEV = "mps"
GOUT = Path(os.environ.get("GPTQ_OUT", "/Volumes/MacOS External Drive/muse-models/gptq-vq3"))
torch.set_grad_enabled(False)


def calib_ids(n_seq, L, tok, extra=()):
    """n_seq sequences of L tokens (BOS + text): from this repo's docs and code, interleaved; with extra text files, half
    of the sequences come from those files instead."""
    if extra:
        ids = []
        for f in extra:
            ids += tok(Path(f).read_text(), add_special_tokens=False)["input_ids"]
        n_x = n_seq // 2
        step = len(ids) // n_x
        return [[200000] + ids[i * step:i * step + L - 1] for i in range(n_x)] + calib_ids(n_seq - n_x, L, tok)
    files = sorted(p for p in ROOT.rglob("*") if p.suffix in (".md", ".py") and ".venv" not in p.parts and "vendor" not in p.parts)
    md = [p for p in files if p.suffix == ".md"]
    py = [p for p in files if p.suffix == ".py"]
    order = [f for pair in zip(md, py) for f in pair] + md[len(py):] + py[len(md):]
    ids = []
    for p in order:
        try:
            ids += tok(p.read_text(), add_special_tokens=False)["input_ids"] + [200001]
        except Exception:
            continue
        if len(ids) > n_seq * L * 2:
            break
    step = len(ids) // n_seq
    return [[200000] + ids[i * step:i * step + L - 1] for i in range(n_seq)]


def rms(x, eps):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def fit_codebook(w, cd, n):
    """Per-row scale (RMS) + k-means codebook (n entries of dim cd) on the scaled weights, as LutLin."""
    rs = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    u = w / rs
    vec = u.reshape(-1, cd, u.shape[1]).permute(0, 2, 1).reshape(-1, cd)
    g = torch.Generator(device="cpu").manual_seed(0)
    samp = vec[torch.randint(len(vec), (400000,), generator=g).to(vec.device)]
    c = samp[torch.randperm(len(samp), generator=g)[:n].to(vec.device)].clone()
    for _ in range(25):
        a = torch.cdist(samp, c).argmin(1)
        s = torch.zeros_like(c).index_add_(0, a, samp)
        k = torch.bincount(a, minlength=n).float()[:, None]
        c = torch.where(k > 0, s / k.clamp_min(1), c)
    return rs, c.half().float()


def gptq(w, H, cd, n, block=128, damp=0.01):
    """w (rows, cols) fp32 on DEV, H (cols, cols) = sum x x^T. Returns lut (n, cd), idx (rows/cd, cols), rs (rows,),
    and the relative output error proxy (rtn_err, gptq_err) = tr(dW H dW^T) / tr(W H W^T)."""
    rows, cols = w.shape
    assert rows % cd == 0 and n <= 256, (rows, cd, n)   # idx is uint8, rows grouped in cd's
    rs, c = fit_codebook(w, cd, n)
    W = (w / rs).clone()
    Hd = H.clone()
    dead = torch.diag(Hd) == 0
    Hd[dead, dead] = 1
    W[:, dead] = 0
    Hd += damp * torch.mean(torch.diag(Hd)) * torch.eye(cols, device=DEV)
    perm = torch.argsort(torch.diag(Hd), descending=True)   # act-order: largest-activation columns first
    W, Hd = W[:, perm], Hd[perm][:, perm]
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd.cpu())), upper=True).to(DEV)
    idx = torch.empty(rows // cd, cols, dtype=torch.uint8, device=DEV)
    cc = (c * c).sum(1)

    def quant_col(col):                       # col (rows,) -> indices (rows/cd,), quantized col
        v = col.view(rows // cd, cd)
        d = (v * v).sum(1, keepdim=True) - 2 * v @ c.T + cc[None]
        a = d.argmin(1)
        return a, c[a].reshape(rows)

    for b0 in range(0, cols, block):
        b1 = min(b0 + block, cols)
        Wb = W[:, b0:b1].clone()
        Eb = torch.zeros_like(Wb)
        Hb = Hinv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            a, q = quant_col(Wb[:, j])
            idx[:, b0 + j] = a.to(torch.uint8)
            e = (Wb[:, j] - q) / Hb[j, j]
            Wb[:, j:] -= e[:, None] * Hb[j, j:][None]
            Eb[:, j] = e
        W[:, b1:] -= Eb @ Hinv[b0:b1, b1:]
    idx = idx[:, torch.argsort(perm)]
    lut = c.half()
    wq = c[idx.long()].permute(0, 2, 1).reshape(rows, cols) * rs
    wrtn = torch.empty_like(w)
    for b0 in range(0, cols, 256):            # plain rounding, for the error comparison
        u = (w[:, b0:b0 + 256] / rs)
        bc = u.shape[1]
        v = u.reshape(rows // cd, cd, bc).permute(0, 2, 1).reshape(-1, cd)
        a_r = ((v * v).sum(1, keepdim=True) - 2 * v @ c.T + cc[None]).argmin(1)
        wrtn[:, b0:b0 + bc] = c[a_r].reshape(rows // cd, bc, cd).permute(0, 2, 1).reshape(rows, bc) * rs
    tr = lambda d: float(((d @ H) * d).sum())  # noqa: E731
    base = tr(w)
    return lut.cpu().numpy(), idx.cpu().numpy(), rs[:, 0].half().cpu().numpy(), (tr(w - wrtn) / base, tr(w - wq) / base)


class Acc:
    """Running H = sum x x^T for one input."""

    def __init__(self, d):
        self.H = torch.zeros(d, d, device=DEV)
        self.n = 0

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        self.H += x.T @ x
        self.n += len(x)


def layer_forward(c, Wt, norms, x, sliding, accs=None):
    """One Muse layer on one sequence x (T, hid), fp32. Wt: dense weights (out, in) on DEV. accs: dict of Acc."""
    T = x.shape[0]
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    eps, peps = c["rms_norm_eps"], c["post_norm_eps"]
    h = rms(x, eps) * norms["in"]
    if accs:
        accs["attn_in"].add(h)
    q = (h @ Wt["q"].T).view(T, nh, hd)
    k = (h @ Wt["k"].T).view(T, nkv, hd)
    v = (h @ Wt["v"].T).view(T, nkv, hd)
    q, k = rms(q, eps) * c["qk_scale_factor"], rms(k, eps)
    if sliding:
        cs, sn = rope_cs(list(range(T)))
        cs, sn = cs[:, None].to(DEV), sn[:, None].to(DEV)
        q, k = q * cs + rot_half(q) * sn, k * cs + rot_half(k) * sn
    pos = torch.arange(T, device=DEV)
    ok = pos[None] <= pos[:, None]
    if sliding:
        ok &= pos[None] > pos[:, None] - c["sliding_window"]
    g = nh // nkv
    qh = q.permute(1, 0, 2).reshape(nkv, g, T, hd)
    kh, vh = k.permute(1, 0, 2)[:, None], v.permute(1, 0, 2)[:, None]
    sc = qh @ kh.transpose(-1, -2) / hd ** 0.5 + torch.where(ok, 0.0, -1e30)
    o = (torch.softmax(sc, -1) @ vh).reshape(nh, T, hd).permute(1, 0, 2).reshape(T, nh * hd)
    o = o * torch.sigmoid(h @ Wt["g"].T)
    if accs:
        accs["o_in"].add(o)
    x = x + rms(o @ Wt["o"].T, peps) * norms["pa"]
    h2 = rms(x, eps) * norms["pf"]
    if accs:
        accs["mlp_in"].add(h2)
    a = F.silu(h2 @ Wt["gate"].T) * (h2 @ Wt["up"].T)
    if accs:
        accs["down_in"].add(a)
    return x + rms(a @ Wt["down"].T, peps) * norms["po"]


MATS = {"q": ("self_attn.q_proj", "attn_in", 1, 16), "k": ("self_attn.k_proj", "attn_in", 1, 16),
        "v": ("self_attn.v_proj", "attn_in", 1, 16), "g": ("self_attn.gate_proj", "attn_in", 1, 16),
        "o": ("self_attn.o_proj", "o_in", 1, 16), "gate": ("mlp.gate_proj", "mlp_in", 2, 64),
        "up": ("mlp.up_proj", "mlp_in", 2, 64), "down": ("mlp.down_proj", "down_in", 2, 64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=48)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--layers", default=None, help="e.g. 0-51 (default all)")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--calib", nargs="*", default=[], help="extra calibration text files (half of the sequences)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    ck = Ck()
    c = ck.cfg
    tok = AutoTokenizer.from_pretrained(str(ck.d))
    GOUT.mkdir(parents=True, exist_ok=True)
    seqs = calib_ids(a.seqs, a.len, tok, a.calib)
    n_layers = c["num_hidden_layers"]
    lo, hi = (0, n_layers - 1) if a.layers is None else (int(v) for v in a.layers.split("-"))
    xs = [rms(torch.from_numpy(ck.embed(s)).to(DEV), c["rms_norm_eps"]) for s in seqs]
    log = []
    for i in range(0, hi + 1):
        t0 = time.time()
        p = f"{PFX}layers.{i}."
        Wt = {k: torch.from_numpy(ck.dense(p + m)).to(DEV) for k, (m, _, _, _) in MATS.items()}
        N = lambda m: (1 + torch.from_numpy(ck.raw(p + m + ".weight").astype(np.float32))).to(DEV)  # noqa: E731
        norms = {"in": N("input_layernorm"), "pa": N("post_attention_layernorm"), "pf": N("pre_feedforward_layernorm"),
                 "po": N("post_feedforward_layernorm")}
        sliding = c["layer_types"][i] == "sliding_attention"
        todo = i >= lo and not (GOUT / f"layer_{i:02d}.safetensors").exists()
        accs = {k: Acc(d) for k, d in (("attn_in", c["hidden_size"]), ("o_in", c["num_attention_heads"] * c["head_dim"]),
                                       ("mlp_in", c["hidden_size"]), ("down_in", c["intermediate_size"]))} if todo else None
        xs = [layer_forward(c, Wt, norms, x, sliding, accs) for x in xs]
        if todo:
            out, errs = {}, {}
            for k, (m, src, cd, n) in MATS.items():
                lut, idx, rs, e = gptq(Wt[k], accs[src].H, cd, n)
                out[f"{m}.lut"], out[f"{m}.idx"], out[f"{m}.rs"] = lut.reshape(n, cd), idx, rs
                errs[k] = [round(e[0], 5), round(e[1], 5)]
            save_file(out, str(GOUT / f"layer_{i:02d}.safetensors"))
            log.append({"layer": i, "s": round(time.time() - t0, 1), "err_rtn_gptq": errs})
            print(json.dumps(log[-1]), flush=True)
            with open(GOUT / "log.jsonl", "a") as f:
                f.write(json.dumps(log[-1]) + "\n")
        del Wt, accs
        torch.mps.empty_cache()
    if a.head and not (GOUT / "head.safetensors").exists():
        nw = torch.from_numpy(ck.raw(PFX + "norm.weight").astype(np.float32)).to(DEV)
        acc = Acc(c["hidden_size"])
        for x in xs:
            acc.add(rms(x, c["rms_norm_eps"]) * nw)
        q, s, o = ck.quant("lm_head")
        out, errs = {}, []
        step = 25600
        for a0 in range(0, q.shape[0], step):   # row blocks (rows are independent in GPTQ)
            w = torch.from_numpy(((q[a0:a0 + step].reshape(-1, q.shape[1] // 256, 256).astype(np.float32) + o[a0:a0 + step, :, None])
                                  * s[a0:a0 + step, :, None]).reshape(-1, q.shape[1])).to(DEV)
            lut, idx, rs, e = gptq(w, acc.H, 1, 16)
            out[f"lm_head.{a0}.lut"], out[f"lm_head.{a0}.idx"], out[f"lm_head.{a0}.rs"] = lut, idx, rs
            errs.append([round(e[0], 5), round(e[1], 5)])
        save_file(out, str(GOUT / "head.safetensors"))
        print(json.dumps({"head": errs}), flush=True)


if __name__ == "__main__":
    main()

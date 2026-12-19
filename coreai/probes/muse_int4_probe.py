"""Does the ANE run Muse Glimmer 1.5's INT4 format (per-block 4-bit, block 256 along the input, scale + offset)?
One Muse-sized MLP block (hidden 6656 -> 19968 -> 6656, SiLU gate) is built per weight format and run on the ANE
with the ane_caps_smoke harness (placement from the cached specialization, error vs numpy, median call time):
    int4blk   UINT4, PER_BLOCK 256, scale + offset per block (Meta's Muse-Glimmer-1.5-30B-INT4 layout)
    int4ch    UINT4, PER_CHANNEL (one scale per output row): the cheap 4-bit control
    int8ch    INT8, PER_CHANNEL
    lut4      scalar 16-entry LUT per tensor + per-channel scale (Forge's 4-bit form)
    vq3       2-weight vector LUT, 64 entries (3 bits / weight, Forge's ultimate_gptq form)
    .venv-convert/bin/python coreai/probes/muse_int4_probe.py [--cases int4blk,lut4,vq3] [--hid 6656] [--inter 19968]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ane_caps_smoke as S  # noqa: E402

T = 8
HID, INTER = 6656, 19968


CASE = ""


def weights(seed=0):
    """gate / up (INTER, HID), down (HID, INTER) as fp16, ~unit-variance outputs. For lut4 / vq3 the weights are
    built from a random LUT + indices (registered in S.KNOWN so the palettizer stores them exactly, no k-means)."""
    rng = np.random.default_rng(seed)
    if CASE in ("lutblk", "grp", "lutrow"):
        out = []
        for cout, cin in ((INTER, HID), (INTER, HID), (HID, INTER)):
            if CASE == "lutrow":   # per-row 16-entry LUT (placement / speed only: not Meta's exact values)
                lut = (rng.standard_normal((cout, 16)) * 2 / np.sqrt(cin)).astype(np.float16)
                idx = rng.integers(0, 16, (cout, cin), dtype=np.uint8)
                w = np.take_along_axis(lut, idx.astype(np.int64), 1).astype(np.float16)
                META[S.wkey(w)] = ("row", lut, idx)
            else:
                q = rng.integers(0, 16, (cout, cin), dtype=np.uint8)
                sc = (rng.uniform(0.5, 1.5, (cout, cin // 256)) * 2 / np.sqrt(cin) / 8).astype(np.float16)
                off = rng.uniform(-8.5, -6.5, (cout, cin // 256)).astype(np.float16)   # Meta: fractional zero point
                w = meta_dense(q, sc, off)
                META[S.wkey(w)] = ("blk", q, sc, off)
            out.append(w)
        return tuple(out)
    if CASE in ("lut4", "vq3"):
        cd, n = (1, 16) if CASE == "lut4" else (2, 64)
        out = []
        for cout, cin in ((INTER, HID), (INTER, HID), (HID, INTER)):
            lut = (rng.standard_normal((n, cd)) * 2 / np.sqrt(cin)).astype(np.float16)
            idx = rng.integers(0, n, (cout // cd, cin), dtype=np.uint8)
            w = S.dense(lut, idx)
            S.KNOWN[S.wkey(w)] = (lut, idx)
            out.append(w)
        return tuple(out)
    g = (rng.standard_normal((INTER, HID)) / np.sqrt(HID)).astype(np.float16)
    u = (rng.standard_normal((INTER, HID)) / np.sqrt(HID)).astype(np.float16)
    d = (rng.standard_normal((HID, INTER)) / np.sqrt(INTER)).astype(np.float16)
    return g, u, d


META: dict[str, tuple] = {}


def meta_dense(q, sc, off, bs=256):
    """Meta's dequant: (q + offset) * scale per (row, 256-block), as the fp16 weight the ANE sees."""
    r, k = q.shape
    lut = lut_blk(sc, off)                                   # (r, k / bs, 16)
    return np.take_along_axis(lut.astype(np.float32), q.reshape(r, k // bs, bs).astype(np.int64), 2).reshape(r, k).astype(np.float16)


def lut_blk(sc, off):
    """Exact per-(row, block) 16-entry LUT of Meta's format, in fp16."""
    return ((np.arange(16, dtype=np.float32)[None, None, :] + off[..., None].astype(np.float32))
            * sc[..., None].astype(np.float32)).astype(np.float16)


def patch_meta():
    """Palettizer hook for the exact cases: per-(row, 256-block) LUTs (lutblk) or per-row LUTs (lutrow)."""
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    S.patch_palettizer()
    inner = wp._blockwise_compress

    def compress(original_data, mode, *args, **kwargs):
        m = META.get(S.wkey(original_data))
        if m is None:
            if CASE == "grp" and S.wkey(original_data) not in S.KNOWN:
                return None   # small fp16 weights (the offset conv) stay uncompressed
            return inner(original_data, mode, *args, **kwargs)
        extra = (1,) * (original_data.ndim - 2)
        if m[0] == "row":
            _, lut, idx = m
            return LutParams(indices=idx.reshape(*idx.shape, *extra), lut=lut.reshape(lut.shape[0], 1, *extra, 16, 1),
                             vector_axis=None)
        _, q, sc, off = m
        lut = lut_blk(sc, off)
        return LutParams(indices=q.reshape(*q.shape, *extra), lut=lut.reshape(*lut.shape[:2], *extra, 16, 1),
                         vector_axis=None)
    wp._blockwise_compress = compress


def blk_int4(w, bs=256):
    """Meta-style asymmetric 4-bit per (row, 256-block): w ~ scale * q + offset, q in 0..15."""
    r, k = w.shape
    b = w.astype(np.float32).reshape(r, k // bs, bs)
    lo, hi = b.min(-1, keepdims=True), b.max(-1, keepdims=True)
    scale = np.maximum(hi - lo, 1e-8) / 15
    q = np.clip(np.round((b - lo) / scale), 0, 15).astype(np.uint8)
    return q.reshape(r, k), scale[..., 0].astype(np.float16), lo[..., 0].astype(np.float16)


def dense_of(case, w):
    if case == "int4blk":
        q, s, o = blk_int4(w)
        r, k = w.shape
        return (q.reshape(r, k // 256, 256) * s[..., None].astype(np.float32) + o[..., None]).reshape(r, k)
    return w.astype(np.float32)


def build(case, out: Path):
    global CASE
    CASE = case
    import coreai_torch
    import torch
    import torch.nn as nn
    from coreai_opt.casting import cast_to_16_bit_precision
    from coreai_opt.coreai_utils.common import CompressionGranularity, DType, QScheme

    g, u, d = weights()

    class Grp(nn.Module):
        """Exact Meta INT4 as ANE-friendly ops: one grouped conv over the K/256 blocks with integer weights
        q - 8 (a per-tensor LUT {-8..7}), a per-(block, row) scale, a sum over blocks, plus the offset term
        scale * (offset + 8) applied to the per-block input sums."""
        def __init__(self, w):
            super().__init__()
            _, q, sc, off = META[S.wkey(w)]
            cout, cin = q.shape
            nb = cin // 256
            self.nb, self.cout = nb, cout
            qi = (q.astype(np.float32) - 8).reshape(cout, nb, 256).transpose(1, 0, 2).reshape(nb * cout, 256)
            qi = qi.astype(np.float16)
            S.KNOWN[S.wkey(qi)] = (np.arange(-8, 8, dtype=np.float16).reshape(16, 1), (qi.astype(np.int16) + 8).astype(np.uint8))
            self.conv = nn.Conv2d(cin, nb * cout, 1, groups=nb, bias=False)
            self.conv.weight = nn.Parameter(torch.from_numpy(qi).view(nb * cout, 256, 1, 1), requires_grad=False)
            self.register_buffer("sc", torch.from_numpy(sc.T.copy()).view(1, nb, cout, 1))
            ow = (sc.astype(np.float32) * (off.astype(np.float32) + 8)).astype(np.float16)   # (cout, nb)
            self.oc = nn.Conv2d(nb, cout, 1, bias=False)
            self.oc.weight = nn.Parameter(torch.from_numpy(ow).view(cout, nb, 1, 1), requires_grad=False)

        def forward(self, x):
            t = x.shape[-1]
            y = (self.conv(x).view(1, self.nb, self.cout, t) * self.sc).sum(1).view(1, self.cout, 1, t)
            bsum = x.view(1, self.nb, 256, t).sum(2).view(1, self.nb, 1, t)
            return y + self.oc(bsum)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList()
            for w in (g, u, d):
                if case == "grp":
                    self.c.append(Grp(w))
                    continue
                c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
                c.weight = nn.Parameter(torch.from_numpy(w).view(*w.shape, 1, 1), requires_grad=False)
                self.c.append(c)

        def forward(self, x):
            a = self.c[0](x) * 0.5
            return self.c[2](a * (1 + torch.tanh(a)) * self.c[1](x))

    mod = M().eval().to(torch.float16)
    ep = torch.export.export(mod, (torch.zeros(1, HID, 1, T, dtype=torch.float16),), strict=False)
    ep = ep.run_decompositions(coreai_torch.get_decomp_table())
    cast_to_16_bit_precision(ep)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name="main")
    prog = conv.to_coreai()
    if case.startswith("int"):
        from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
        kw = dict(int4blk=(DType.UINT4, QScheme.ASYMMETRIC, CompressionGranularity.PER_BLOCK, 256),
                  int4ch=(DType.UINT4, QScheme.ASYMMETRIC, CompressionGranularity.PER_CHANNEL, 32),
                  int8ch=(DType.INT8, QScheme.SYMMETRIC, CompressionGranularity.PER_CHANNEL, 32))[case]
        prog = quantize_weights(prog, dtype=kw[0], qscheme=kw[1], granularity=kw[2], block_size=kw[3])
    else:
        from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights
        patch_meta()
        prog = palettize_weights(prog, lut_dtype=None, n_bits=6 if case == "vq3" else 4,
                                 granularity=CompressionGranularity.PER_TENSOR,
                                 cluster_dim=2 if case == "vq3" else 1, weight_num_threshold=1024,
                                 enable_fast_kmeans_mode=False)
    prog.optimize()
    shutil.rmtree(out, ignore_errors=True)
    prog.save_asset(out)


def run_child(case, pkg: Path):
    global CASE
    CASE = case
    sys.path.insert(0, str(HERE.parent / "swift_bridge"))
    import coreai_bridge as B
    g, u, d = weights()
    x = (np.random.default_rng(1).standard_normal((1, HID, 1, T)) * 0.5).astype(np.float16)
    h = x[0, :, 0].astype(np.float32)
    G, U, D = (dense_of(case, w) for w in (g, u, d))
    a = G @ h
    ref = D @ (S.silu(a) * (U @ h))
    res = {"case": case}
    t0 = time.time()
    m = B.Model(pkg, compute="ane")
    res["load_s"] = round(time.time() - t0, 1)
    fn = m.function(m.function_names[0])
    xb, yb = fn.buffer("input", "x"), fn.buffer("output", "y")
    xb.np[...] = x
    plan = B.Plan([fn.bind({"x": xb}, {"y": yb})])
    plan.run()
    ts = []
    for _ in range(20):
        t1 = time.perf_counter()
        plan.run()
        ts.append(time.perf_counter() - t1)
    y = np.asarray(yb.np, np.float32).reshape(ref.shape)
    res["ms"] = round(float(np.median(ts)) * 1e3, 3)
    res["max_rel_err"] = float(np.abs(y - ref).max() / np.abs(ref).max())
    import re
    ane = gpu = 0
    full = ndx = False
    for dd in S.cache_dirs(pkg):
        for gg in dd.rglob("*.mpsgraph"):
            b = gg.read_bytes()
            ane += len(set(re.findall(rb"_ANE_region_\d+", b)))
            gpu += len(set(re.findall(rb"_GPU_region_\d+", b)))
            full |= b"mps.fullyPlacedOnANE" in b
            ndx |= b"mps.disableNDX" in b
    res.update(ane_regions=ane, gpu_regions=gpu, fully_on_ane=full, disable_ndx=ndx)
    return res


def main():
    global HID, INTER
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all")
    ap.add_argument("pkg", nargs="?")
    ap.add_argument("--cases", default="int4blk,int4ch,lut4,vq3")
    ap.add_argument("--hid", type=int, default=HID)
    ap.add_argument("--inter", type=int, default=INTER)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    HID, INTER = a.hid, a.inter
    if a.cmd == "_run":
        print(json.dumps(run_child(a.cases, Path(a.pkg))))
        return
    out = Path(a.out or tempfile.mkdtemp(prefix="muse_int4_"))
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": os.environ.get("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")}
    rows = []
    for case in a.cases.split(","):
        pkg = out / f"muse_{case}.aimodel"
        t0 = time.time()
        try:
            build(case, pkg)
        except Exception as ex:  # a format the converter rejects is a result, not a crash
            rows.append({"case": case, "error": f"build: {type(ex).__name__}: {str(ex)[-1200:]}"})
            print(json.dumps(rows[-1]), flush=True)
            continue
        mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
        print(f"built {pkg.name} in {time.time() - t0:.0f}s, {mb:.0f} MB", flush=True)
        p = subprocess.run([sys.executable, __file__, "_run", str(pkg), "--cases", case, "--hid", str(HID),
                            "--inter", str(INTER)], env=env, capture_output=True, text=True, timeout=1800)
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        r = json.loads(lines[-1]) if lines else {"case": case, "error": f"exit {p.returncode}: {p.stderr[-600:]}"}
        r["mb"] = round(mb)
        r["messages"] = S.messages(p.stdout + p.stderr)
        r["on_ane"] = bool(r.get("ane_regions")) and not r.get("gpu_regions") and not r.get("disable_ndx")
        rows.append(r)
        print(json.dumps(r), flush=True)
    print("\ncase      ANE    MB     regions(ane/gpu)  ms       max_rel_err  compiler")
    for r in rows:
        if "error" in r:
            print(f"{r['case']:<9} ERROR  {r['error'][:140]}")
            continue
        print(f"{r['case']:<9} {'yes' if r['on_ane'] else 'NO':<6} {r['mb']:<6} {r['ane_regions']}/{r['gpu_regions']:<15} "
              f"{r['ms']:<8} {r['max_rel_err']:<12.2e} {'; '.join(r['messages'])[:100] or '-'}")


if __name__ == "__main__":
    main()

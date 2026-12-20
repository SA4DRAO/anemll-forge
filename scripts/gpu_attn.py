"""Long-context attention for Muse's 13 full-attention layers on the GPU (Metal kernel through torch.mps): the K / V
cache of every full layer lives in GPU memory (fp16, or int8 with one fp16 scale per row), the ANE computes q / k / v.
Split-key flash decoding: each threadgroup takes 32 query vectors of one kv head and a range of keys, keeps an online
softmax over 128-key tiles, writes (max, sum, acc); torch combines the splits.
Query layout per kv head: index i = g * T + t (head g of the group, row t); row t sees keys k <= P + t (the block's
own K / V are written at P..P+T-1 before the call: causal inside the block).
    .venv/bin/python scripts/gpu_attn.py test        # vs torch attention + timings"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;
#define QB 32
#define TK 128
#define HD 128

template <typename KT>
inline float kval(device const KT* K, device const half* ks, ulong row, uint d);
template <>
inline float kval<half>(device const half* K, device const half* ks, ulong row, uint d) { return float(K[row * HD + d]); }
template <>
inline float kval<char>(device const char* K, device const half* ks, ulong row, uint d) { return float(K[row * HD + d]) * float(ks[row]); }

template <typename KT>
void attn_part_impl(device const half* q, device const KT* K, device const KT* V, device const half* ksc, device const half* vsc,
                    device float* pm, device float* pl, device float* pacc,
                    uint NQ, uint T, uint CTX, uint NK, uint P, float scale, uint KPS, uint NKV,
                    uint3 tg, uint t, threadgroup half (*qs)[HD], threadgroup float (*S)[TK],
                    threadgroup float* alpha, threadgroup float* mrun, threadgroup float* lrun)
{
    uint qb = tg.x, sp = tg.y, h = tg.z;
    uint q0 = qb * QB;
    for (uint i = t; i < QB * HD; i += 128) {
        uint qi = i / HD, d = i % HD;
        qs[qi][d] = (q0 + qi < NQ) ? q[((ulong)h * NQ + q0 + qi) * HD + d] : half(0);
    }
    if (t < QB) { mrun[t] = -INFINITY; lrun[t] = 0.0f; }
    float acc[QB];
    for (uint i = 0; i < QB; i++) acc[i] = 0.0f;
    uint kbeg = sp * KPS, kend = min(kbeg + KPS, NK);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = kbeg; base < kend; base += TK) {
        uint k = base + t;
        float s[QB];
        for (uint qi = 0; qi < QB; qi++) s[qi] = 0.0f;
        if (k < kend) {
            ulong row = (ulong)h * CTX + k;
            for (uint d = 0; d < HD; d += 4) {
                float4 kk = float4(kval<KT>(K, ksc, row, d), kval<KT>(K, ksc, row, d + 1),
                                   kval<KT>(K, ksc, row, d + 2), kval<KT>(K, ksc, row, d + 3));
                for (uint qi = 0; qi < QB; qi++)
                    s[qi] += dot(float4(*(threadgroup const half4*)&qs[qi][d]), kk);
            }
        }
        for (uint qi = 0; qi < QB; qi++) {
            uint row = (q0 + qi) % T;
            bool vis = (k < kend) && (q0 + qi < NQ) && (k <= P + row);
            S[qi][t] = vis ? s[qi] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < QB) {
            float mo = mrun[t], mx = mo;
            for (uint j = 0; j < TK; j++) mx = max(mx, S[t][j]);
            float a = (mx == -INFINITY) ? 1.0f : exp(mo - mx);
            float sum = 0.0f;
            for (uint j = 0; j < TK; j++) {
                float p = (mx == -INFINITY) ? 0.0f : exp(S[t][j] - mx);
                S[t][j] = p;
                sum += p;
            }
            lrun[t] = lrun[t] * a + sum;
            mrun[t] = mx;
            alpha[t] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qi = 0; qi < QB; qi++) acc[qi] *= alpha[qi];
        uint nk = min((uint)TK, kend - base);
        for (uint j = 0; j < nk; j++) {
            float v = kval<KT>(V, vsc, (ulong)h * CTX + base + j, t);
            for (uint qi = 0; qi < QB; qi++) acc[qi] += S[qi][j] * v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint qi = 0; qi < QB; qi++)
        if (q0 + qi < NQ) pacc[(((ulong)sp * NKV + h) * NQ + q0 + qi) * HD + t] = acc[qi];
    if (t < QB && q0 + t < NQ) {
        pm[((ulong)sp * NKV + h) * NQ + q0 + t] = mrun[t];
        pl[((ulong)sp * NKV + h) * NQ + q0 + t] = lrun[t];
    }
}

#define ARGS(KT) device const half* q [[buffer(0)]], device const KT* K [[buffer(1)]], device const KT* V [[buffer(2)]], \
    device const half* ksc [[buffer(3)]], device const half* vsc [[buffer(4)]], \
    device float* pm [[buffer(5)]], device float* pl [[buffer(6)]], device float* pacc [[buffer(7)]], \
    constant uint& NQ [[buffer(8)]], constant uint& T [[buffer(9)]], constant uint& CTX [[buffer(10)]], \
    constant uint& NK [[buffer(11)]], constant uint& P [[buffer(12)]], constant float& scale [[buffer(13)]], \
    constant uint& KPS [[buffer(14)]], constant uint& NKV [[buffer(15)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]
#define BODY(KT) threadgroup half qs[QB][HD]; threadgroup float S[QB][TK]; threadgroup float alpha[QB], mrun[QB], lrun[QB]; \
    attn_part_impl<KT>(q, K, V, ksc, vsc, pm, pl, pacc, NQ, T, CTX, NK, P, scale, KPS, NKV, tg, t, qs, S, alpha, mrun, lrun);

kernel void attn_f16(ARGS(half)) { BODY(half) }
kernel void attn_i8(ARGS(char)) { BODY(char) }
"""

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


class FullCache:
    """K / V of n_layers full-attention layers: (n_layers, nkv, ctx, hd) on the GPU; dtype 'f16' or 'i8'."""

    def __init__(self, n_layers, nkv, ctx, hd=128, dtype="f16", scale=None):
        self.n, self.nkv, self.ctx, self.hd, self.dtype = n_layers, nkv, ctx, hd, dtype
        self.scale = scale if scale is not None else hd ** -0.5
        dev = "mps"
        if dtype == "f16":
            self.K = torch.zeros(n_layers, nkv, ctx, hd, dtype=torch.float16, device=dev)
            self.V = torch.zeros_like(self.K)
            self.ks = self.vs = torch.zeros(1, dtype=torch.float16, device=dev)
        else:
            self.K = torch.zeros(n_layers, nkv, ctx, hd, dtype=torch.int8, device=dev)
            self.V = torch.zeros_like(self.K)
            self.ks = torch.zeros(n_layers, nkv, ctx, dtype=torch.float16, device=dev)
            self.vs = torch.zeros_like(self.ks)

    def gb(self):
        return (self.K.numel() * self.K.element_size() * 2 + (0 if self.dtype == "f16" else self.ks.numel() * 4)) / 1e9

    def write(self, layer, P, k, v):
        """k / v (nkv, T, hd) numpy or tensor -> rows P..P+T-1."""
        k = torch.as_tensor(np.asarray(k, np.float16) if not torch.is_tensor(k) else k).to("mps", torch.float16)
        v = torch.as_tensor(np.asarray(v, np.float16) if not torch.is_tensor(v) else v).to("mps", torch.float16)
        T = k.shape[1]
        if self.dtype == "f16":
            self.K[layer, :, P:P + T] = k
            self.V[layer, :, P:P + T] = v
        else:
            for src, dst, sc in ((k, self.K, self.ks), (v, self.V, self.vs)):
                s = src.float().abs().amax(-1).clamp_min(1e-6) / 127
                dst[layer, :, P:P + T] = torch.round(src.float() / s[..., None]).clamp(-127, 127).to(torch.int8)
                sc[layer, :, P:P + T] = s.half()

    def attend(self, layer, q, P, T):
        """q (nkv, NQ, hd) with NQ = G * T (index g * T + t); keys 0 .. P + T - 1 (the block written at P). -> (nkv, NQ, hd) fp32."""
        q = torch.as_tensor(np.asarray(q, np.float16) if not torch.is_tensor(q) else q).to("mps", torch.float16).contiguous()
        nkv, NQ, hd = q.shape
        NK = P + T
        qbs = math.ceil(NQ / 32)
        # splits: enough threadgroups to fill the GPU, >= 1 tile each
        want = max(1, 256 // (qbs * nkv))
        KPS = max(128, math.ceil(NK / want / 128) * 128)
        NS = math.ceil(NK / KPS)
        pm = torch.empty(NS, nkv, NQ, dtype=torch.float32, device="mps")
        pl = torch.empty_like(pm)
        pacc = torch.empty(NS, nkv, NQ, hd, dtype=torch.float32, device="mps")
        f16 = self.dtype == "f16"
        ks = self.ks if f16 else self.ks[layer]
        vs = self.vs if f16 else self.vs[layer]
        fn = lib().attn_f16 if f16 else lib().attn_i8
        fn(q, self.K[layer], self.V[layer], ks, vs, pm, pl, pacc, NQ, T, self.ctx, NK, P, float(self.scale), KPS, nkv,
           threads=(qbs * 128, NS, nkv), group_size=(128, 1, 1))
        m = pm.amax(0, keepdim=True)
        w = torch.exp(pm - m)
        return (pacc * w[..., None]).sum(0) / (pl * w).sum(0)[..., None]


def ref_attend(K, V, q, P, T, scale):
    """torch reference: K / V (nkv, L, hd) fp32, q (nkv, G*T, hd)."""
    nkv, NQ, hd = q.shape
    s = (q.float() @ K[:, :P + T].float().transpose(1, 2)) * scale
    t = torch.arange(NQ) % T
    vis = torch.arange(P + T)[None, :] <= (P + t)[:, None]
    s = s.masked_fill(~vis.to(s.device)[None], float("-inf"))
    return torch.softmax(s, -1) @ V[:, :P + T].float()


def test():
    torch.manual_seed(0)
    for dtype in ("f16", "i8"):
        for ctx, P, T in ((4096, 37, 8), (4096, 3000, 16), (8192, 8100, 1), (8192, 5000, 64)):
            c = FullCache(1, 2, ctx, dtype=dtype)
            k = torch.randn(2, P + T, 128) * 2
            v = torch.randn(2, P + T, 128)
            c.write(0, 0, k, v)
            q = torch.randn(2, 16 * T, 128) * 3
            o = c.attend(0, q, P, T).cpu()
            if dtype == "f16":
                r = ref_attend(k.half().float(), v.half().float(), q.half().float(), P, T, c.scale)
            else:
                kd = (c.K[0, :, :P + T].float() * c.ks[0, :, :P + T, None].float()).cpu()
                vd = (c.V[0, :, :P + T].float() * c.vs[0, :, :P + T, None].float()).cpu()
                r = ref_attend(kd, vd, q.half().float(), P, T, c.scale)
            err = float((o - r).abs().max() / r.abs().max())
            print(f"{dtype} ctx {ctx} P {P} T {T}: max rel err {err:.2e}", flush=True)
            assert err < 2e-3, err
    for dtype in ("f16", "i8"):
        for L in (4096, 65536, 262144, 1048576):
            c = FullCache(1, 2, L, dtype=dtype)
            for T in (1, 16, 64):
                q = torch.randn(2, 16 * T, 128, dtype=torch.float16, device="mps")
                c.attend(0, q, L - T, T)
                torch.mps.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    c.attend(0, q, L - T, T)
                torch.mps.synchronize()
                print(f"{dtype} L {L} T {T}: {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms per layer", flush=True)
            del c
            torch.mps.empty_cache()


if __name__ == "__main__":
    {"test": test}[sys.argv[1]]()

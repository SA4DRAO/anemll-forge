"""Qwen3.8's own multi-token-prediction (MTP) layer as the speculative drafter: the AneDrafter API of
dflash2_coreai_drafter.CoreAIDrafter (reset / add_context / propose), so draft_cycle verifies its drafts unchanged.

The MTP module (checkpoint keys mtp.*): x_j = fc([norm_e(embed(token_{j+1})), norm_h(h_j)]), one full-attention decoder
layer at position j (its own KV cache over the whole context), mtp.norm, then the target's head predicts token_{j+2}.
h_j is the target's last-layer output (the input of its final norm) at position j. Chained drafting feeds the layer's
normed output back as h for the next step (as vLLM's Qwen3-Next MTP does).

Runs on the GPU (torch MPS, bf16); logits come from the target's Core AI head with the body-only DFlash2 trick
(x = h / normw: the head applies the target's final norm gain, returns W h / rms(x)). Greedy drafts, so the rms factor is
not needed. MTP_K drafts per cycle (default 3); the verifier always checks 7, the rest repeat the last draft.

    MTP_DIR=<checkpoint dir with mtp.* tensors and config.json>"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

f16 = np.float16


def rms_norm(x, w, eps):
    """Qwen3.5 zero-centred RMSNorm: x / rms(x) * (1 + w), in fp32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def load_mtp(mdir: Path):
    idx = json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for k, f in idx.items():
        if k.startswith("mtp."):
            files.setdefault(f, []).append(k)
    w = {}
    for f, keys in files.items():
        with safe_open(str(mdir / f), "pt") as s:
            for k in keys:
                w[k[len("mtp."):]] = s.get_tensor(k)
    assert "fc.weight" in w and "layers.0.self_attn.q_proj.weight" in w, sorted(w)[:5]
    return w


class MTPDrafter:
    needs_all_rows = True   # every context row's KV (no sliding window): the server ingests every prefill row

    def __init__(self, mdir, model, emb, head, normw, k=None, device=None, dtype=torch.bfloat16):
        mdir = Path(mdir)
        cfg = json.loads((mdir / "config.json").read_text())
        cfg = cfg.get("text_config", cfg)
        self.cfg, self.model, self.emb = cfg, model, emb
        self.K = int(k or os.environ.get("MTP_K", "3"))
        assert 1 <= self.K <= 7, self.K
        self.dev = torch.device(device or os.environ.get("MTP_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))
        self.dt = dtype
        self.eps = cfg["rms_norm_eps"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        rp = cfg["rope_parameters"]
        self.rot = int(self.hd * rp.get("partial_rotary_factor", 1.0))
        self.inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, self.rot, 2, dtype=torch.float64) / self.rot))
        self.w = {n: t.to(self.dev, self.dt) for n, t in load_mtp(mdir).items()}
        self.cap = int(os.environ.get("MTP_CTX", str(getattr(model, "cap", lambda c: c)(model.ladder[-1])
                                                      if hasattr(model, "ladder") else 131072)))
        shape = (self.nkv, self.cap + 8, self.hd)
        self.kc = torch.zeros(shape, dtype=self.dt, device=self.dev)
        self.vc = torch.zeros(shape, dtype=self.dt, device=self.dev)
        self.normw = np.asarray(normw, np.float32).reshape(-1)
        # MTP_VOCAB=N: draft over the N most frequent tokens (MTP_VOCAB_ORDER: ids ranked, .npy) with a GPU copy of those
        # lm_head rows, instead of one ANE head call per chained step (~9 ms each on M6). A target token outside the
        # subset can only be drafted wrong, which the verifier rejects: speed, not output, depends on it.
        self.sub = None
        nv = int(os.environ.get("MTP_VOCAB", "0"))
        if nv:
            order = np.load(os.environ["MTP_VOCAB_ORDER"])[:nv]
            ids = np.sort(order)
            idx = json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]
            with safe_open(str(mdir / idx["lm_head.weight"]), "pt") as s:
                full = s.get_tensor("lm_head.weight")
            self.sub = (full[torch.from_numpy(ids)].to(self.dev, self.dt), torch.from_numpy(ids).to(self.dev))
            del full
        self.hx, self.hlog = head.buffer("input", "x"), head.buffer("output", "logits")
        import coreai_bridge as B
        self.head_plan = B.Plan([head.bind({"x": self.hx}, {"logits": self.hlog})])
        self.W, self.R = 0, 0   # DraftIngestWindows compatibility (unused: needs_all_rows)
        self.stats = {"rows": 0, "steps": 0}
        self.reset()

    # ---- state (the server's snapshots save slot_pos / pending) ----
    def reset(self):
        self.hi = 0          # KV rows [0, hi) hold committed positions
        self.pending = []    # (hidden fp16 (H,), position): committed rows whose next token was not known yet

    @property
    def slot_pos(self):
        return np.array([self.hi], np.int64)

    @slot_pos.setter
    def slot_pos(self, v):   # the server's restore: -1 where the saved value differs (rows rewritten since)
        v = int(np.asarray(v).reshape(-1)[0])
        self.hi = v if v >= 0 else 0

    def restore_draft(self, saved):
        """A snapshot at position P: KV rows below P still hold that prefix (the target's KV obeys the same rule)."""
        slot_pos, pending = saved
        self.hi = min(self.hi, int(np.asarray(slot_pos).reshape(-1)[0]))
        self.pending = list(pending)

    # ---- context ----
    def _hidden(self, n):
        """The target's last-layer output rows of its last call (the final chunk's y: the head's input)."""
        m = self.model
        y = m.chunks[-1]["ow"][m._last]["y"]
        y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        return y[0, :, 0, :n].T.astype(f16)

    def add_context(self, feats, positions):
        positions = [int(p) for p in positions]
        h = self._hidden(len(positions))
        self.pending += list(zip(h, positions))

    def _rope(self, pos):
        f = torch.outer(torch.as_tensor(pos, dtype=torch.float64), self.inv_freq)
        emb = torch.cat([f, f], -1)
        return emb.cos().to(self.dev, torch.float32), emb.sin().to(self.dev, torch.float32)

    def _layer(self, x, pos):
        """MTP decoder layer over rows x (n, H) at positions pos (consecutive): writes their KV, attends to [0, pos]."""
        w, n = self.w, x.shape[0]
        p0 = int(pos[0])
        h = rms_norm(x, w["layers.0.input_layernorm.weight"], self.eps)
        q, gate = torch.chunk((h @ w["layers.0.self_attn.q_proj.weight"].T).view(n, self.nh, 2 * self.hd), 2, -1)
        q = rms_norm(q, w["layers.0.self_attn.q_norm.weight"], self.eps)
        k = rms_norm((h @ w["layers.0.self_attn.k_proj.weight"].T).view(n, self.nkv, self.hd),
                     w["layers.0.self_attn.k_norm.weight"], self.eps)
        v = (h @ w["layers.0.self_attn.v_proj.weight"].T).view(n, self.nkv, self.hd)
        cos, sin = self._rope(pos)
        def rope(t):
            r, rest = t[..., :self.rot].float(), t[..., self.rot:]
            r1, r2 = r[..., : self.rot // 2], r[..., self.rot // 2:]
            rr = torch.cat([-r2, r1], -1)
            return torch.cat([(r * cos[:, None] + rr * sin[:, None]).to(t.dtype), rest], -1)
        q, k = rope(q), rope(k)
        self.kc[:, p0:p0 + n] = k.transpose(0, 1)
        self.vc[:, p0:p0 + n] = v.transpose(0, 1)
        K, V = self.kc[:, :p0 + n], self.vc[:, :p0 + n]
        rep = self.nh // self.nkv
        qh = q.view(n, self.nkv, rep, self.hd).permute(1, 2, 0, 3).reshape(self.nkv, rep * n, self.hd)  # GQA groups
        mask = torch.ones(n, p0 + n, dtype=torch.bool, device=self.dev).tril(p0)   # row i sees [0, p0 + i]
        o = F.scaled_dot_product_attention(qh, K, V, attn_mask=mask.repeat(rep, 1))  # (nkv, rep * n, hd)
        o = o.view(self.nkv, rep, n, self.hd).permute(2, 0, 1, 3).reshape(n, -1) * torch.sigmoid(gate.reshape(n, -1))
        x = x + o @ w["layers.0.self_attn.o_proj.weight"].T
        h = rms_norm(x, w["layers.0.post_attention_layernorm.weight"], self.eps)
        mlp = (F.silu(h @ w["layers.0.mlp.gate_proj.weight"].T) * (h @ w["layers.0.mlp.up_proj.weight"].T)) \
            @ w["layers.0.mlp.down_proj.weight"].T
        return rms_norm(x + mlp, w["norm.weight"], self.eps)

    def _step_in(self, hidden, tokens):
        w = self.w
        e = torch.from_numpy(np.asarray(self.emb[np.asarray(tokens)], np.float32)).to(self.dev, self.dt)
        e = rms_norm(e, w["pre_fc_norm_embedding.weight"], self.eps)
        h = rms_norm(hidden.to(self.dev, self.dt), w["pre_fc_norm_hidden.weight"], self.eps)
        return torch.cat([e, h], -1) @ w["fc.weight"].T

    def _head_argmax(self, h):
        """Greedy next token of one normed MTP output row through the target's head (x = h / normw), or the GPU
        subset head (MTP_VOCAB)."""
        if self.sub is not None:
            w, ids = self.sub
            return int(ids[torch.argmax(h.reshape(1, -1) @ w.T)])
        x = (h.float().cpu().numpy().reshape(-1) / self.normw).astype(f16)
        hx = self.hx.np
        hx[:] = 0
        hx[0, :, 0, 0] = x
        self.head_plan.run()
        return int(np.argmax(self.hlog.np[0]))

    def propose(self, anchor, p0, top_k=16):
        """Drafts for positions p0+1 .. (anchor is the token at p0, not yet in the target). Every pending row j < p0
        gets its KV here: its next token is fed[j + 1] (committed) or the anchor (j = p0 - 1)."""
        t0 = time.perf_counter()
        rows, self.pending = self.pending, []
        fed = self.fed_ref()
        out = None
        if rows:
            pos = [p for _, p in rows]
            assert pos == list(range(pos[0], pos[0] + len(pos))) and pos[-1] == p0 - 1, (pos[0], pos[-1], p0)
            assert pos[0] <= self.hi, (pos[0], self.hi)
            toks = [fed[j + 1] if j + 1 < p0 else int(anchor) for j in pos]
            hid = torch.from_numpy(np.stack([h for h, _ in rows]))
            with torch.no_grad():
                a = 0
                while a < len(pos):   # rows per call: attention scores (heads x rows x context, bf16) under ~0.5 GB
                    n = max(16, min(2048, (1 << 28) // (self.nh * (pos[a] + 2048))))
                    out = self._layer(self._step_in(hid[a:a + n], toks[a:a + n]), pos[a:a + n])
                    a += n
            self.hi = p0
            self.stats["rows"] += len(pos)
            last = out[-1:]
        else:
            raise RuntimeError("MTP drafter: no target hidden state for position p0 - 1")
        t1 = time.perf_counter()
        drafts, th = [], 0.0
        with torch.no_grad():
            for s in range(self.K):
                a = time.perf_counter()
                t = self._head_argmax(last)
                th += time.perf_counter() - a
                drafts.append(t)
                if s + 1 < self.K:   # a provisional KV row at p0 + s (overwritten once that position is committed)
                    last = self._layer(self._step_in(last, [t]), [p0 + s])
        t2 = time.perf_counter()
        st = self.stats
        st["steps"] += 1
        st["ctx_s"] = st.get("ctx_s", 0.0) + t1 - t0
        st["head_s"] = st.get("head_s", 0.0) + th
        st["chain_s"] = st.get("chain_s", 0.0) + t2 - t1 - th
        if os.environ.get("MTP_PROFILE") and st["steps"] % 32 == 0:
            n = st["steps"]
            print(f"[mtp] {n} cycles: ms/cycle ctx {1e3 * st['ctx_s'] / n:.1f} head {1e3 * st['head_s'] / n:.1f} "
                  f"chain {1e3 * st['chain_s'] / n:.1f}", flush=True)
        drafts += [drafts[-1]] * (7 - len(drafts))
        return drafts, {}

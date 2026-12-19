"""Muse Glimmer 1.5 DFlash-2 drafter (Meta's -INT4-assistant) as a torch reference: scripts/dflash2_drafter_ref.py's
DFlash2Drafter with Muse's weights (INT4 dequantized exactly), raw target embedding rows for the block and the
target's lm_head as the draft head (raw logits, as llama.cpp with Meta's drafter GGUF).
    from muse_drafter_ref import load
    drafter, target = load()             # target: embed(ids) / head(h) from the INT4 target checkpoint"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflash2_drafter_ref as D  # noqa: E402
from muse_ref import Ck, PFX  # noqa: E402

MUSE_DRAFTER = Path(os.environ.get("MUSE_DRAFTER", "/Volumes/MacOS External Drive/muse-models/int4-assistant"))


class MuseTarget:
    def __init__(self, ck: Ck, head_scale: float = 1.0, softcap: float = 0.0):
        self.ck = ck
        self.head_w = torch.from_numpy(ck.dense("lm_head").astype(np.float16))
        self.head_scale, self.softcap = head_scale, softcap

    def embed(self, ids):
        return torch.from_numpy(self.ck.embed(ids))

    def head(self, h, rows=32768):
        out = torch.empty(h.shape[0], self.head_w.shape[0])
        for a in range(0, self.head_w.shape[0], rows):
            out[:, a:a + rows] = h.float() @ self.head_w[a:a + rows].float().T
        out = out * self.head_scale
        return torch.tanh(out / self.softcap) * self.softcap if self.softcap else out


def drafter_weights(dck: Ck) -> dict:
    w = {}
    for n in dck.names:
        if n.endswith(".weight_packed"):
            m = n[:-len(".weight_packed")]
            w[m + ".weight"] = torch.from_numpy(dck.dense(m)).to(torch.bfloat16)
        elif not (n.endswith(".weight_scale") or n.endswith(".weight_offset")):
            w[n] = torch.from_numpy(dck.raw(n)).to(torch.bfloat16)
    return w


def load(target_ck: Ck | None = None, transformed_logits: bool = False):
    dck = Ck(MUSE_DRAFTER)
    cfg = dict(dck.cfg)
    D.TAPS = tuple(cfg["dflash_config"]["target_layer_ids"])
    dr = D.DFlash2Drafter(cfg, drafter_weights(dck))
    tck = target_ck or Ck()
    tc = tck.cfg
    tgt = MuseTarget(tck, *( (tc["output_multiplier"], tc["final_logit_softcapping"]) if transformed_logits else (1.0, 0.0)))
    return dr, tgt

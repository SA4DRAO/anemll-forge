"""Layer-streamed forward passes of the 27B BF16 checkpoint on a 32 GB Mac: the model is built on meta and each
decoder layer is filled from the local safetensors just before it runs, then dropped. Shared by atlas.py and edit.py.

    CKPT=<dir with model.safetensors.index.json>   (default: the Ultimate-Heretic BF16 checkout)
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

CKPT = Path(os.environ.get("CKPT", "/Volumes/MacOS External Drive/anemll-forge-models/ultimate-heretic-bf16"))
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH = int(os.environ.get("BATCH", "4"))
NL = int(os.environ.get("NL", "0"))  # run only the first NL layers (tests)
P = "model.language_model."


class Shards:
    def __init__(self, ckpt=CKPT):
        self.dir = Path(ckpt)
        self.wm = json.load(open(self.dir / "model.safetensors.index.json"))["weight_map"]

    def get(self, prefix):
        from safetensors import safe_open
        keys = [k for k in self.wm if k.startswith(prefix)]
        out = {}
        for s in sorted({self.wm[k] for k in keys}):
            with safe_open(self.dir / s, "pt") as f:
                out.update({k[len(prefix):]: f.get_tensor(k) for k in keys if self.wm[k] == s})
        return out


def build(ckpt=CKPT):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(ckpt)).to(torch.bfloat16)
    text = model.model.language_model
    text.rotary_emb = type(text.rotary_emb)(config=text.config).to(DEVICE)
    sh = Shards(ckpt)

    def fill(mod, prefix):
        mod.to_empty(device=DEVICE)
        mod.load_state_dict({k: v.to(torch.bfloat16) for k, v in sh.get(prefix).items()}, strict=True)
    return model, text, fill


def layer_args(text, h):
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    b, t, _ = h.shape
    pos = torch.arange(t, device=h.device).view(1, 1, -1).expand(4, b, -1)
    kw = dict(config=text.config, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos[0])
    masks = {"full_attention": create_causal_mask(**kw), "linear_attention": create_recurrent_attention_mask(**kw)}
    return masks, text.rotary_emb(h, pos[1:]), pos[0]


@torch.no_grad()  # without it autograd keeps every layer's activations: MPS out of memory by layer 3
def forward(ids, on_layer=None, edits=None, ckpt=CKPT):
    """ids: (N, T) int64 (right-padded). on_layer(i, layer, acts): acts is the list of down_proj inputs per batch
    (B, T, 17408) bf16. edits: {layer: {"pre": fn(act, batch_index, layer), "post": fn(mlp_out, batch_index)}}:
    "pre" rewrites the neuron activations (the down_proj input), "post" the MLP's output into the residual stream.
    Returns the final hidden states (list of (B, T, H)), the final norm and lm_head."""
    model, text, fill = build(ckpt)
    fill(text.embed_tokens, P + "embed_tokens.")
    hs = [text.embed_tokens(ids[b:b + BATCH].to(DEVICE)) for b in range(0, len(ids), BATCH)]
    text.embed_tokens.to("meta")
    for i, layer in enumerate(text.layers[:NL or None]):
        fill(layer, f"{P}layers.{i}.")
        acts, e, b = [], (edits or {}).get(i, {}), [0]

        def pre(m, a):
            x = e["pre"](a[0], b[0], layer) if "pre" in e else a[0]
            if on_layer:
                acts.append(x)
            return (x,)

        def post(m, a, y):
            return e["post"](y, b[0]) if "post" in e else y
        hk = [layer.mlp.down_proj.register_forward_pre_hook(pre), layer.mlp.down_proj.register_forward_hook(post)]
        out = []
        for b[0], h in enumerate(hs):
            masks, pe, pos = layer_args(text, h)
            out.append(layer(h, position_embeddings=pe, attention_mask=masks[text.config.layer_types[i]],
                             position_ids=pos, past_key_values=None, use_cache=False))
        hs = out
        [x.remove() for x in hk]
        if on_layer:
            on_layer(i, layer, acts)
        layer.to("meta")
        torch.mps.empty_cache() if DEVICE.type == "mps" else None
    fill(text.norm, P + "norm.")
    fill(model.lm_head, "lm_head.")
    return hs, text.norm, model.lm_head


def tokenizer(ckpt=CKPT):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(ckpt) / "tokenizer.json"))


def chat(user):
    """The model's chat format with thinking off, ready for the first reply token."""
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def pad(rows, eos=248044):
    t = max(map(len, rows))
    ids = np.full((len(rows), t), eos, np.int64)
    for r, x in enumerate(rows):
        ids[r, :len(x)] = x
    return torch.from_numpy(ids), np.array([len(x) for x in rows])

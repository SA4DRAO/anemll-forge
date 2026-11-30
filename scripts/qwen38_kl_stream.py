"""BF16 teacher reference for m6_kl512_eval.py on a 32 GB Mac: the checkpoint streamed one decoder layer at a time
(qwen38_gptq_27b's loader and layer runner), so the 54 GB model never has to fit in memory.

Writes TRACE/trace.npz (ids, lengths: NSEQ rows of SEQ tokens of WikiText-2 test, which GPTQ does not calibrate on)
and TRACE/ref.npz (per position the top-512 log-probs and ids, and the NLL of the next token), the files
`m6_kl512_eval.py run --ref-dir TRACE` reads.

    MODEL=<bf16 checkpoint> WIKI=<dir with wiki2_test.txt> TRACE=<out dir> [NSEQ=24 SEQ=1024] python qwen38_kl_stream.py

HF_REPO=<repo id> SHARD_DIR=<dir> (MODEL: a dir with the repo's config.json and tokenizer.json) streams the
checkpoint from the Hub instead: each safetensors shard is downloaded just ahead of the layers that read it and
deleted once they have run, so a reference needs about 12 GB of disk rather than the whole checkpoint."""
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("NCAL", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen38_gptq_27b as G  # noqa: E402

TOPK = 512
TRACE = Path(os.environ["TRACE"])
NSEQ = int(os.environ.get("NSEQ", "24"))
HF_REPO = os.environ.get("HF_REPO")
AHEAD = 3  # shards on disk at once (the largest is 4 GB)


class HubShards:
    """Downloads shards in the order the layers need them (AHEAD at a time, in a thread) and deletes each one once
    every layer that reads it is loaded. get(prefix) returns that module's tensors with the prefix stripped."""

    def __init__(self, repo, out):
        from huggingface_hub import hf_hub_download
        self.repo, self.out, self.dl = repo, Path(out), hf_hub_download
        self.out.mkdir(parents=True, exist_ok=True)
        wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json", local_dir=self.out)))["weight_map"]
        self.wm = {k: v for k, v in wm.items() if k.startswith(("model.language_model.", "lm_head."))}
        self.users = {}                      # shard -> module prefixes still to load from it

        def module(k):
            m = re.match(r"(model\.language_model\.layers\.\d+\.)", k)
            return m.group(1) if m else k.rsplit(".", 1)[0] + "."
        for k, s in self.wm.items():
            self.users.setdefault(s, set()).add(module(k))

        def rank(s):
            ls = [int(re.search(r"layers\.(\d+)\.", p).group(1)) for p in self.users[s] if "layers." in p]
            return -1 if any("embed_tokens" in p for p in self.users[s]) else min(ls) if ls else 99
        self.order = sorted(self.users, key=rank)
        self.ready = {s: threading.Event() for s in self.order}
        self.gone = threading.Semaphore(AHEAD)
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        for s in self.order:
            self.gone.acquire()
            for attempt in range(5):
                try:
                    self.dl(self.repo, s, local_dir=self.out)
                    break
                except Exception as e:  # transient Hub errors: retry, then let get() time out loudly
                    print(f"download {s} failed ({e}); retry {attempt + 1}", flush=True)
                    time.sleep(30)
            self.ready[s].set()

    def get(self, prefix):
        from safetensors import safe_open
        keys = [k for k in self.wm if k.startswith(prefix)]
        out = {}
        for s in sorted({self.wm[k] for k in keys}):
            if not self.ready[s].wait(timeout=3 * 3600):
                raise TimeoutError(f"{s} not downloaded")
            with safe_open(self.out / s, "pt") as f:
                out.update({k[len(prefix):]: f.get_tensor(k) for k in keys if self.wm[k] == s})
            self.users[s].discard(prefix)
            if not self.users[s]:
                (self.out / s).unlink(missing_ok=True)
                self.gone.release()
        return out


def hub_load():
    """The model built on meta, each module filled from the Hub when it runs (fill(module, prefix))."""
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(G.MODEL)).to(torch.bfloat16)
    text = model.model.language_model
    text.rotary_emb = type(text.rotary_emb)(config=text.config)   # its inv_freq buffers are not in the checkpoint
    shards = HubShards(HF_REPO, os.environ["SHARD_DIR"])

    def fill(mod, prefix):
        mod.to_empty(device=G.DEVICE)
        mod.load_state_dict({k: v.to(torch.bfloat16) for k, v in shards.get(prefix).items()}, strict=True)
    return model, text, model.lm_head, fill


def main():
    TRACE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = G.chunks("test", NSEQ)                              # (NSEQ, SEQ) int64
    np.savez(TRACE / "trace.npz", ids=ids.reshape(-1).numpy().astype(np.int32),
             lengths=np.full(NSEQ, ids.shape[1], np.int32))
    if HF_REPO:
        model, text, lm_head, fill = hub_load()
        fill(text.embed_tokens, "model.language_model.embed_tokens.")
    else:
        model, text, lm_head = G.load()
        fill = None
        for m in (text.embed_tokens, text.norm, lm_head):
            m.to(G.DEVICE)
    text.rotary_emb.to(G.DEVICE)
    hs = [text.embed_tokens(ids[b:b + G.BATCH].to(G.DEVICE)) for b in range(0, NSEQ, G.BATCH)]
    for i, layer in enumerate(text.layers):
        t = time.time()
        fill(layer, f"model.language_model.layers.{i}.") if fill else layer.to(G.DEVICE)
        hs = G.run_layer(text, i, layer, hs)
        layer.to("meta")                                      # streamed: the layer is not needed again
        if G.DEVICE.type == "mps":
            torch.mps.empty_cache()
        print(f"L{i:02d} {time.time() - t:.0f}s", flush=True) if i % 8 == 0 else None
    if fill:
        text.embed_tokens.to("meta")
        fill(text.norm, "model.language_model.norm.")
        fill(lm_head, "lm_head.")
    top_i, top_v, nll = [], [], []
    for b, h in zip(range(0, NSEQ, G.BATCH), hs):
        hidden = text.norm(h)
        for s in range(hidden.shape[0]):
            lp = F.log_softmax(lm_head(hidden[s, :-1]).float(), dim=-1)   # predicts ids[1:]
            v, k = lp.topk(TOPK, dim=-1)
            top_i.append(k.to(torch.int32).cpu().numpy())
            top_v.append(v.cpu().numpy())
            nxt = ids[b + s, 1:].to(G.DEVICE)
            nll.append(-lp.gather(1, nxt[:, None])[:, 0].cpu().numpy())
    np.savez(TRACE / "ref.npz", ids=np.concatenate(top_i), lp=np.concatenate(top_v), nll=np.concatenate(nll))
    n = np.concatenate(nll)
    print(f"ref: {NSEQ} x {ids.shape[1]} tokens, bf16 ppl {np.exp(n.astype(np.float64).mean()):.3f} "
          f"({time.time() - t0:.0f}s) -> {TRACE}", flush=True)


if __name__ == "__main__":
    main()

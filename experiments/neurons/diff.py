"""What did the Heretic abliteration change? Weights only, no forward pass: the base checkpoint is streamed from the
Hub shard by shard (each deleted once read) and compared layer by layer with the local Ultimate-Heretic BF16.

Abliteration removes one "refusal" direction r from what a matrix writes: W' = W - a r r^T W, so W' - W is rank 1
and its left singular vector is r. For each layer and each changed matrix this records the relative change and the
top singular values of the difference; for mlp.down_proj also r itself, the logit lens of +r / -r, and per neuron
how much its write direction carried r in the base model (the neurons the edit silenced).

    OUT=<dir> python diff.py      -> OUT/diff.npz, OUT/diff.json
"""
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch

from stream import CKPT, P, Shards, tokenizer

OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parent / "atlas"))
REPO = os.environ.get("BASE_REPO", "Qwen/Qwen3.8-27B")
SHARD_DIR = Path(os.environ.get("SHARD_DIR", "/Volumes/MacOS External Drive/anemll-forge-models/base-shards"))
AHEAD = 3


class HubShards:
    """Base shards downloaded in layer order, AHEAD at a time, each deleted once every module in it has been read."""

    def __init__(self):
        from huggingface_hub import hf_hub_download
        self.dl = hf_hub_download
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        wm = json.load(open(hf_hub_download(REPO, "model.safetensors.index.json", local_dir=SHARD_DIR)))["weight_map"]
        self.wm = {k: v for k, v in wm.items() if k.startswith((P, "lm_head."))}
        self.users = {}

        def module(k):
            m = re.match(r"(model\.language_model\.layers\.\d+\.)", k)
            return m.group(1) if m else k.rsplit(".", 1)[0] + "."
        for k, s in self.wm.items():
            self.users.setdefault(s, set()).add(module(k))

        def rank(s):
            ls = [int(re.search(r"layers\.(\d+)\.", p).group(1)) for p in self.users[s] if "layers." in p]
            return min(ls) if ls else 99      # embed / norm / lm_head last, so they don't hold a download slot
        self.order = sorted(self.users, key=rank)
        self.ready = {s: threading.Event() for s in self.order}
        self.gone = threading.Semaphore(AHEAD)
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        for s in self.order:
            self.gone.acquire()
            for attempt in range(5):
                try:
                    self.dl(REPO, s, local_dir=SHARD_DIR)
                    break
                except Exception as e:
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
            with safe_open(SHARD_DIR / s, "pt") as f:
                out.update({k[len(prefix):]: f.get_tensor(k) for k in keys if self.wm[k] == s})
            self.users[s].discard(prefix)
            if not self.users[s]:
                (SHARD_DIR / s).unlink(missing_ok=True)
                self.gone.release()
        return out


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    here, base = Shards(CKPT), HubShards()
    wu = here.get("lm_head.")["weight"]                      # compared with the base's at the end
    g = 1.0 + here.get(P + "norm.")["weight"].float()
    lens = lambda d: (wu @ (d * g).to(torch.bfloat16)).float()
    rows, arrays, t0 = [], {}, time.time()
    for i in range(64):
        pre = f"{P}layers.{i}."
        a, b = here.get(pre), base.get(pre)
        changed = {}
        for k in sorted(a):
            if a[k].dim() != 2:
                if not torch.equal(a[k], b[k]):
                    changed[k] = dict(rel=float((a[k].float() - b[k].float()).norm() / b[k].float().norm()))
                continue
            d = a[k].float() - b[k].float()
            if not d.any():
                continue
            u, s, v = torch.svd_lowrank(d, q=6, niter=4)
            changed[k] = dict(rel=float(d.norm() / b[k].float().norm()), sv=[round(float(x), 4) for x in s],
                              rank1=float(s[0] ** 2 / d.pow(2).sum()))
            if k == "mlp.down_proj.weight":
                r = u[:, 0]                                                     # sign arbitrary: lens both ways
                wb = b[k].float()
                carried = r @ wb                                                # (F,) base write onto r
                arrays[f"r_{i}"] = r.numpy().astype(np.float32)
                arrays[f"carried_{i}"] = carried.numpy().astype(np.float32)
                arrays[f"dnorm_{i}"] = d.norm(dim=0).numpy().astype(np.float32)
                lg = lens(r)
                changed[k].update(
                    lens_pos=[tok.decode([t]) for t in lg.topk(12).indices.tolist()],
                    lens_neg=[tok.decode([t]) for t in (-lg).topk(12).indices.tolist()],
                    top_neurons=[[int(n), round(float(carried[n]), 4)] for n in carried.abs().topk(20).indices])
        rows.append(dict(layer=i, changed=changed))
        dn = changed.get("mlp.down_proj.weight", {})
        print(f"L{i:02d} changed {len(changed)} tensors; down_proj rel {dn.get('rel', 0):.4f} rank1 {dn.get('rank1', 0):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    hb = base.get("lm_head.")["weight"]
    rows.append(dict(lm_head_identical=bool(torch.equal(hb, wu))))
    base.get(P + "embed_tokens."), base.get(P + "norm.")                       # releases the last shards
    np.savez(OUT / "diff.npz", **arrays)
    (OUT / "diff.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {OUT / 'diff.json'}", flush=True)


if __name__ == "__main__":
    main()

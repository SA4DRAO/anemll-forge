"""Recover the per-layer refusal direction r from joshuaswarren/Muse-Glimmer-1.5-30B-Heretic without downloading the
whole model. Its card: W' = (I - r r^T) W on every layer's o_proj and down_proj (one r per layer, bf16 weights).
So r is the left null vector of the published down_proj (6656 x 19968, full row rank before the edit): the eigenvector
of W' W'^T with the smallest eigenvalue. Check: the same r must also be (almost) absent from o_proj, which is not used
to find it. Only those two tensors per layer are fetched, by HTTP range requests (~17 GB of the 60 GB).
Usage: python heretic_directions.py OUT_DIR"""
import json, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

REPO = "https://huggingface.co/joshuaswarren/Muse-Glimmer-1.5-30B-Heretic/resolve/main/"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(16)


def get(url, a=None, b=None):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"} if a is not None else {})
    for t in range(5):
        try:
            with urllib.request.urlopen(rq, timeout=120) as r:
                return r.read()
        except Exception as e:
            print("retry", t, e, flush=True); time.sleep(5 * (t + 1))
    raise RuntimeError(url)


wm = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
heads = {}
def tensor(name):
    f = wm[name]
    if f not in heads:
        n = struct.unpack("<Q", get(REPO + f, 0, 7))[0]
        heads[f] = (8 + n, json.loads(get(REPO + f, 8, 8 + n - 1)))
    base, h = heads[f]; m = h[name]
    assert m["dtype"] == "BF16", m
    a, b = m["data_offsets"]
    raw = np.frombuffer(get(REPO + f, base + a, base + b - 1), dtype=np.uint16)
    return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).reshape(m["shape"]).copy())


def fetch(L):
    p = f"model.language_model.layers.{L}."
    return tensor(p + "mlp.down_proj.weight"), tensor(p + "self_attn.o_proj.weight")


R, stats = [], []
with ThreadPoolExecutor(1) as ex:
    nxt = ex.submit(fetch, 0)
    for L in range(52):
        wd, wo = nxt.result()
        if L < 51:
            nxt = ex.submit(fetch, L + 1)
        wd64 = wd.double()
        ev, V = torch.linalg.eigh(wd64 @ wd64.T)
        r = V[:, 0]
        def rel(w):   # |r^T W| against the RMS of |u^T W| over all unit directions u (= sqrt(trace(W W^T)/d))
            w = w.double(); return float((r @ w).norm() / (w.norm() / w.shape[0] ** 0.5))
        s = {"layer": L, "eig_ratio_2nd_over_1st": float(ev[1] / ev[0]), "down_rel": rel(wd), "o_rel": rel(wo)}
        stats.append(s); R.append(r.float().numpy())
        print(json.dumps(s), flush=True)
np.save(OUT / "heretic_r.npy", np.stack(R))
json.dump(stats, open(OUT / "heretic_r_stats.json", "w"), indent=1)
print("done", flush=True)

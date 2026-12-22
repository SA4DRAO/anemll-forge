"""Each context-size entry (4K .. 128K) on the same ~3.5K-token prompt must give the 4K entry's logits and greedy tokens.
Run: MUSE_OUT=<build with --ctxs> python scripts/muse_ctx_check.py"""
import sys, time, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import muse_ane_run as R
from muse_long_test import haystack_text
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(R.Ck().d))
ids = tok(haystack_text(30000), add_special_tokens=False)["input_ids"][:3500]
t0 = time.time(); eng = R.Engine(Ts=[8, 64]); print(f"load {time.time()-t0:.0f}s ctxs {eng.ctxs}", flush=True)
def sm(x): x = x - x.max(); e = np.exp(x); return e / e.sum()
ref = None
for C in eng.ctxs:
    eng.reset(); eng.min_ctx = C
    t = time.time(); lg = None
    for i in range(0, len(ids), 64): lg = eng.step(ids[i:i + 64])
    pf = time.time() - t
    toks, nxt, lgs = [], int(lg[-1].argmax()), [lg[-1].astype(np.float32)]
    t = time.time()
    for _ in range(32):
        toks.append(nxt); l = eng.step([nxt], T=8)[-1].astype(np.float32); lgs.append(l); nxt = int(l.argmax())
    dec = 32 / (time.time() - t)
    if ref is None: ref = (toks, lgs)
    kl = max(float((sm(a) * (np.log(sm(a) + 1e-12) - np.log(sm(b) + 1e-12))).sum()) for a, b in zip(ref[1], lgs))
    same = next((i for i, (x, y) in enumerate(zip(ref[0], toks)) if x != y), len(toks))
    print(json.dumps({"ctx": C, "entry_used": eng.cur, "prefill_tok_s": round(len(ids) / pf), "decode_tok_s": round(dec, 2),
                      "max_kl_vs_4k": round(kl, 5), "greedy_same": f"{same}/32"}), flush=True)

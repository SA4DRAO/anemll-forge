"""Long-context check for the ANE + GPU engine: a needle in a haystack of this repo's own source/docs text.
    .venv/bin/python scripts/muse_long_test.py --tokens 50000 --depth 0.5 [--ctx 65536 --kv f16]
Prints prefill speed, the answer, and decode speed at that depth."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import muse_ane_run as R  # noqa: E402

NEEDLE = "Important note for later: the secret passphrase for the vault is purple-otter-4417."
QUESTION = "What is the secret passphrase for the vault? Answer with the passphrase only."


def haystack_text(limit_chars: int) -> str:
    parts, n = [], 0
    for p in sorted(ROOT.rglob("*")):
        if p.suffix not in (".py", ".md") or ".venv" in p.parts or "vendor" in p.parts:
            continue
        try:
            t = p.read_text()
        except Exception:
            continue
        parts.append(f"\n\n### {p.relative_to(ROOT)}\n{t}")
        n += len(t)
        if n > limit_chars:
            break
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=50000)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--kv", default="f16")   # f16 | i8 (GPU attention) | ane
    ap.add_argument("--n", type=int, default=96)   # room for a short reasoning preamble
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(R.Ck().d))
    hay = tok(haystack_text(a.tokens * 6), add_special_tokens=False)["input_ids"][:a.tokens]
    cut = int(len(hay) * a.depth)
    doc = tok.decode(hay[:cut]) + "\n\n" + NEEDLE + "\n\n" + tok.decode(hay[cut:])
    msg = [{"role": "user", "content": "Here is a document:\n\n" + doc + "\n\n" + QUESTION}]
    s = tok.apply_chat_template(msg, add_generation_prompt=True, reasoning_effort="low", tokenize=False)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    print(f"prompt {len(ids)} tokens, needle at {a.depth:.0%}", flush=True)
    if a.kv == "ane":   # everything on the ANE: the context-size entries of the chunk packages
        eng = R.Engine(Ts=[8, 64])
        assert len(ids) + a.n <= eng.ctx, (len(ids), eng.ctx)
        print(f"loaded in {eng.load_s:.1f}s, ANE ctx sizes {eng.ctxs}", flush=True)
    else:
        eng = R.LongEngine(ctx=max(a.ctx, len(ids) + 512), Ts=(8, 64), kv=a.kv)
        print(f"loaded in {eng.load_s:.1f}s, cache {eng.cache.gb():.1f} GB", flush=True)
    t0 = time.time()
    lg = None
    for i in range(0, len(ids), 64):
        lg = eng.step(ids[i:i + 64])
        if (i // 64) % 100 == 0:
            el = time.time() - t0
            print(f"  prefill {i + 64}/{len(ids)}  {(i + 64) / el:.0f} tok/s", flush=True)
    t_pf = time.time() - t0
    nxt, out = int(lg[-1].argmax()), []
    t1 = time.time()
    for _ in range(a.n):
        out.append(nxt)
        if nxt in (200001, 200008):
            break
        nxt = int(eng.step([nxt], T=8)[-1].argmax())
    t_dec = time.time() - t1
    ans = tok.decode(out)
    print(ans)
    print(json.dumps({"prompt_tokens": len(ids), "depth": a.depth, "kv": a.kv, "prefill_s": round(t_pf, 1),
                      "prefill_tok_s": round(len(ids) / t_pf, 1), "decode_tok_s": round(len(out) / t_dec, 2),
                      "found": "purple-otter-4417" in ans}))


if __name__ == "__main__":
    main()

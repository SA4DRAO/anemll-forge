"""Decode-step timing vs context position on the long-context engine (no prompt fill: positions are set directly, so
this measures speed, not recall). Usage: .venv/bin/python scripts/muse_context_sweep.py i8|f16 CTX"""
import sys, time, json, subprocess
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, muse_ane_run as R
def mem():
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    g = lambda k: int([l for l in o.splitlines() if l.startswith(k)][0].split()[-1].rstrip('.')) * 16384 / 1e9
    return {"free+inactive_gb": round(g("Pages free") + g("Pages inactive"), 1), "swapouts": g("Swapouts")}
kv, ctx = sys.argv[1], int(sys.argv[2])
eng = R.LongEngine(ctx=ctx, Ts=(8, 16, 64), kv=kv)
print("loaded", round(eng.load_s, 1), "cache GB", round(eng.cache.gb(), 1), mem(), flush=True)
res = {}
for P in (1000, ctx // 4, ctx // 2, ctx - 200):
    eng.pos = P
    for T in (8, 16):
        eng.step([1000] * (1 if T == 8 else 16), commit=0, T=T)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); eng.step([1000] * (1 if T == 8 else 16), commit=0, T=T); ts.append(time.perf_counter() - t0)
        res[f"P{P}_T{T}_ms"] = round(float(np.median(ts)) * 1e3, 1)
    print(P, {k: v for k, v in res.items() if k.startswith(f"P{P}_")}, flush=True)
print(json.dumps({"kv": kv, "ctx": ctx, **res, **mem()}))

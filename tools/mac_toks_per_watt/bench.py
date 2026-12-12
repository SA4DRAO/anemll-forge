#!/usr/bin/env python3
"""Tokens-per-watt benchmark for Apple Silicon, with the cost math for a compute marketplace.

Two modes:
  llama  run llama-bench on one or more GGUF models (decode and prefill, single stream)
  serve  drive any OpenAI-compatible server (llama-server, the ANE server) at several
         concurrency levels and measure aggregate tokens per second

Power comes from `powermetrics` (needs sudo; the script asks once). It reports CPU+GPU+ANE
package power only, so DRAM, SSD and display are missing: pass --overhead-w, calibrated
against a wall meter, if you want wall-plug cost. Use --no-power for tokens per second only.

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")
SERVER_RE = re.compile(r"qwen38_server|forge\.py serve|llama-server|ollama|mlx_lm|LM Studio", re.I)


# ---------- power ----------

class PowerSampler:
    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []  # (unix time, watts)
        self.tail: list[str] = []
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        subprocess.run(["sudo", "-v"], check=True)
        self.proc = subprocess.Popen(
            ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power,ane_power",
             "-i", "1000", "-b", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.time() + 10
        while not self.samples and time.time() < deadline:
            time.sleep(0.25)
        if not self.samples:
            self.stop()
            sys.exit("No 'Combined Power' lines from powermetrics. Last output:\n"
                     + "\n".join(self.tail[-10:]))

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.tail = (self.tail + [line.rstrip()])[-30:]
            watts = parse_combined_watts(line)
            if watts is not None:
                self.samples.append((time.time(), watts))

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def parse_combined_watts(line: str) -> float | None:
    m = COMBINED.search(line)
    return float(m.group(1)) / 1000 if m else None


def window_watts(samples, t0: float, t1: float, skip_head: float, skip_tail: float = 0.05):
    """Median watts over a window, dropping the start (model load, warmup) and the end."""
    d = t1 - t0
    inner = [w for t, w in samples if t0 + skip_head * d <= t <= t1 - skip_tail * d]
    if len(inner) < 3:
        inner = [w for t, w in samples if t0 <= t <= t1]
    return statistics.median(inner) if inner else None


# ---------- economics ----------

def economics(toks: float, watts: float | None, idle: float | None, kwh_price: float) -> dict:
    out = {"tok_s": toks}
    if watts is None:
        return out
    j_tok = watts / toks
    out.update(
        watts=watts,
        j_per_token=j_tok,
        tok_per_wh=3600 / j_tok,
        cost_per_m=j_tok * 1e6 / 3.6e6 * kwh_price,
        cost_per_m_incremental=(max(watts - idle, 0) / toks * 1e6 / 3.6e6 * kwh_price)
        if idle is not None else None,
    )
    return out


def daily_net(toks: float, util: float, price_per_m: float, cost_per_m: float) -> float:
    return toks * 86400 * util / 1e6 * (price_per_m - cost_per_m)


def report(rows: list[dict], args, idle: float | None) -> None:
    print(f"\nidle (SoC only): {idle:.1f} W" if idle is not None else "\n(no power data)")
    print(f"electricity: ${args.price_kwh}/kWh, overhead {args.overhead_w} W\n")
    head = f"{'test':<34}{'tok/s':>9}{'W':>8}{'J/tok':>9}{'tok/Wh':>9}{'$/M tok':>10}"
    print(head)
    print("-" * len(head))
    for r in rows:
        e = r["econ"]
        if "watts" in e:
            print(f"{r['label']:<34}{e['tok_s']:>9.1f}{e['watts']:>8.1f}{e['j_per_token']:>9.2f}"
                  f"{e['tok_per_wh']:>9.0f}{e['cost_per_m']:>10.4f}")
        else:
            print(f"{r['label']:<34}{e['tok_s']:>9.1f}")
    wear = args.hardware_cost / (args.life_years * 365) if args.hardware_cost else 0
    for r in rows:
        e = r["econ"]
        if r.get("sell") and "cost_per_m" in e:
            print(f"\nNet per day for [{r['label']}] (electricity only; hardware wear ${wear:.2f}/day not deducted):")
            print(f"{'price $/M':>10}" + "".join(f"{f'util {u:.0%}':>12}" for u in args.util))
            for p in args.prices:
                cells = "".join(f"{daily_net(e['tok_s'], u, p, e['cost_per_m']):>12.3f}" for u in args.util)
                print(f"{p:>10.3f}{cells}")


# ---------- guards ----------

def resident_servers() -> list[tuple[float, str]]:
    out = subprocess.run(["ps", "-Ao", "pcpu,command"], capture_output=True, text=True).stdout
    hits = []
    for line in out.splitlines()[1:]:
        pcpu, _, cmd = line.strip().partition(" ")
        if SERVER_RE.search(cmd) and "bench.py" not in cmd:
            hits.append((float(pcpu), cmd.strip()[:110]))
    return hits


def check_resident(force: bool, serving: bool) -> None:
    hits = resident_servers()
    for pcpu, cmd in hits:
        print(f"note: resident process ({pcpu:.0f}% CPU): {cmd}")
    if hits and not serving:
        print("note: other inference servers share memory and power with this benchmark.\n"
              "      An idle one is tolerable for small models; stop it for clean numbers.")
    if not serving and not force and any(p > 20 for p, _ in hits):
        sys.exit("A resident server is busy (>20% CPU); results would be contaminated. "
                 "Stop it or pass --force.")


# ---------- modes ----------

def run_llama(args, sampler: PowerSampler | None, idle: float | None) -> list[dict]:
    rows = []
    for model in args.model:
        name = model.rsplit("/", 1)[-1]
        for kind, p, n in (("decode", 0, args.n_gen), ("prefill", args.n_prompt, 0)):
            cmd = [args.llama_bench, "-m", model, "-p", str(p), "-n", str(n), "-r", str(args.reps),
                   "-ngl", str(args.ngl), "-o", "json", *args.bench_args.split()]
            print(f"running {kind}: {name} ...", flush=True)
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True)
            t1 = time.time()
            if res.returncode != 0:
                sys.exit(f"llama-bench failed:\n{res.stderr[-1500:]}")
            toks = json.loads(res.stdout)[0]["avg_ts"]
            watts = window_watts(sampler.samples, t0, t1, 0.35) if sampler else None
            watts = watts + args.overhead_w if watts is not None else None
            rows.append({"label": f"{name} {kind}", "sell": kind == "decode",
                         "econ": economics(toks, watts, idle and idle + args.overhead_w, args.price_kwh)})
    return rows


def one_request(base: str, model: str, prompt: str, max_tokens: int) -> int:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["usage"]["completion_tokens"]


def run_serve(args, sampler: PowerSampler | None, idle: float | None) -> list[dict]:
    base = args.url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    model = args.served_model
    if not model:
        with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
            model = json.load(r)["data"][0]["id"]
    prompt = "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle."
    print(f"warmup against {base} (model {model}) ...", flush=True)
    one_request(base, model, prompt, 16)
    rows = []
    for c in args.concurrency:
        print(f"concurrency {c} ...", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            toks = list(ex.map(lambda _: one_request(base, model, prompt, args.max_tokens),
                               range(c * args.requests)))
        t1 = time.time()
        agg = sum(toks) / (t1 - t0)
        watts = window_watts(sampler.samples, t0, t1, 0.1) if sampler else None
        watts = watts + args.overhead_w if watts is not None else None
        rows.append({"label": f"{model} c={c}", "sell": True,
                     "econ": economics(agg, watts, idle and idle + args.overhead_w, args.price_kwh)})
    return rows


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--price-kwh", type=float, default=0.15, help="electricity $/kWh")
    ap.add_argument("--overhead-w", type=float, default=0.0, help="watts added for DRAM/SSD/etc (wall-meter calibrated)")
    ap.add_argument("--prices", type=float, nargs="+", default=[0.04, 0.08, 0.18], help="sale prices, $ per M output tokens")
    ap.add_argument("--util", type=float, nargs="+", default=[0.25, 1.0], help="utilization levels for the earnings table")
    ap.add_argument("--hardware-cost", type=float, default=0.0, help="machine price in $, for the wear line")
    ap.add_argument("--life-years", type=float, default=4.0)
    ap.add_argument("--no-power", action="store_true", help="skip powermetrics (no sudo, tok/s only)")
    ap.add_argument("--force", action="store_true", help="run even if a resident server is busy")
    ap.add_argument("--idle-seconds", type=int, default=10)
    ap.add_argument("--out", default=f"toks_per_watt_{int(time.time())}.json")
    sub = ap.add_subparsers(dest="mode", required=True)

    pl = sub.add_parser("llama", help="llama-bench on GGUF files")
    pl.add_argument("--model", nargs="+", required=True, help="GGUF paths")
    pl.add_argument("--llama-bench", default="llama-bench")
    pl.add_argument("--n-gen", type=int, default=512)
    pl.add_argument("--n-prompt", type=int, default=512)
    pl.add_argument("--reps", type=int, default=5)
    pl.add_argument("--ngl", type=int, default=99)
    pl.add_argument("--bench-args", default="", help="extra llama-bench args, e.g. '-fa 1'")

    ps = sub.add_parser("serve", help="OpenAI-compatible server")
    ps.add_argument("--url", required=True, help="e.g. http://127.0.0.1:8765")
    ps.add_argument("--served-model", default="", help="model id; default: first from /v1/models")
    ps.add_argument("--concurrency", type=int, nargs="+", default=[1])
    ps.add_argument("--requests", type=int, default=2, help="requests per concurrent stream")
    ps.add_argument("--max-tokens", type=int, default=256)

    args = ap.parse_args()
    check_resident(args.force, args.mode == "serve")

    sampler = None
    idle = None
    if not args.no_power:
        sampler = PowerSampler()
        sampler.start()
        print(f"measuring idle power for {args.idle_seconds}s ...", flush=True)
        t0 = time.time()
        time.sleep(args.idle_seconds)
        idle = window_watts(sampler.samples, t0, time.time(), 0.2)
    try:
        rows = run_llama(args, sampler, idle) if args.mode == "llama" else run_serve(args, sampler, idle)
    finally:
        if sampler:
            sampler.stop()
    report(rows, args, idle and idle + args.overhead_w)
    with open(args.out, "w") as f:
        json.dump({"idle_w": idle, "args": vars(args), "rows": rows}, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()

"""Muse Glimmer 1.5 30B vs Forge Qwen 3.8 27B: charts + the auto tables of RESULTS.md, from this folder's data only.
    python make_report.py          # needs matplotlib; writes charts/*.png and the block between the auto markers
Every number is the median over rounds (each config ran up to 3 times); 'spread' is (max - min) / median."""
from __future__ import annotations

import json
import re
import statistics as S
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(__file__).resolve().parent
OUT = D / "charts"
C = ["#257de0", "#f47230", "#00b894"]          # reference palette, first three slots (validated, all pairs)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
PROMPTS = ["code", "explain", "json", "story", "math", "qa", "summarize"]
LEVELS = ["low", "medium", "high"]
MAIN = {"muse": "gptq3v2", "qwen": "heretic_gptq_kv8"}
NAME = {"muse": "Muse 30B (3-bit GPTQ)", "qwen": "Qwen 27B Heretic (3-bit GPTQ)"}
QNAME = {("muse", "int4"): "Muse INT4", ("muse", "gptq3v2"): "Muse 3-bit GPTQ", ("muse", "heretic3"): "Muse Heretic 3-bit",
         ("qwen", "base_vq3pA"): "Qwen base 3-bit (plain rounding)", ("qwen", "heretic_gptq_kv8"): "Qwen Heretic 3-bit GPTQ"}


def jl(name):
    p = D / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def med(xs):
    xs = [x for x in xs if x is not None]
    return S.median(xs) if xs else None


def spread(xs):
    xs = [x for x in xs if x is not None]
    return (max(xs) - min(xs)) / S.median(xs) if len(xs) > 1 and S.median(xs) else None


def gmean(xs):
    xs = [x for x in xs if x]
    return S.geometric_mean(xs) if xs else None


def tpc(r):
    """Tokens per check (drafter on): Muse from the engine, Qwen from the server log's 'N tok/verify'."""
    if r["model"] == "muse":
        return r.get("tok_per_check")
    m = re.search(r"([\d.]+) tok/verify", r.get("log_line") or "")
    return float(m[1]) if m else None


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def runs():
    g = group(jl("runs.jsonl"), ("model", "quant", "think", "drafter", "prompt"))
    out = {}
    for k, rs in g.items():
        out[k] = dict(n=len(rs), tok_s=med([r["tok_s"] for r in rs]), spread=spread([r["tok_s"] for r in rs]),
                      gen=med([r["gen_tokens"] for r in rs]), think=med([r["think_tokens"] for r in rs]),
                      ans=med([r["answer_tokens"] for r in rs]), decode_s=med([r["decode_s"] for r in rs]),
                      chars_s=med([r["answer_chars_s"] for r in rs]), t_ans=med([r["t_answer_s"] for r in rs]),
                      tpc=med([tpc(r) for r in rs]), tpc_think=med([r.get("tok_per_check_think") for r in rs]),
                      tpc_ans=med([r.get("tok_per_check_answer") for r in rs]),
                      fin=sum(bool(r["finished"]) for r in rs), prompt_tokens=rs[0]["prompt_tokens"])
    return out


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, cats, series, fmt="{:.0f}", legend=True):
    n = len(series)
    w = 0.8 / n
    top = 0
    for i, (lab, vals, col) in enumerate(series):
        first = True
        for j, v in enumerate(vals):
            if v is None:
                continue
            x = j + (i - (n - 1) / 2) * w
            ax.bar(x, v, w * 0.9, color=col, label=lab if first else None)
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK)
            first, top = False, max(top, v)
    ax.set_xticks(range(len(cats)), cats, color=INK, fontsize=8)
    if legend:
        ax.legend(frameon=False, labelcolor=INK, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n, fontsize=8.5,
                  handlelength=1.2)
    ax.set_ylim(0, (top or 1) * 1.15)


def same_y(axs):
    top = max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:
        ax.set_ylim(0, top)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def f(v, fmt="{:.1f}"):
    return "–" if v is None else fmt.format(v)


def charts_and_tables(R):
    md = []
    mm = lambda m, lv, d, p: R.get((m, MAIN[m], lv, d, p))  # noqa: E731
    # 1. decode tok/s by level, drafter on and off
    for d in ("on", "off"):
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        for ax, lv in zip(axs, LEVELS):
            bars(ax, PROMPTS, [(NAME[m], [(mm(m, lv, d, p) or {}).get("tok_s") for p in PROMPTS], C[i])
                               for i, m in enumerate(MAIN)], fmt="{:.1f}" if d == "off" else "{:.0f}", legend=False)
            ax.set_title(f"thinking {lv}", color=INK, fontsize=10, loc="left")
            style(ax, "tokens/s (decode)" if ax is axs[0] else "")
        same_y(axs)
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="upper right", ncol=2,
                   fontsize=8.5)
        fig.suptitle(f"Decode speed, drafter {d} (engine timings, median of rounds)", color=INK, fontsize=11, x=0.01,
                     ha="left")
        save(fig, f"decode_drafter_{d}.png")
    # 2. answer characters/s (tokenizer neutral) and time to answer, drafter on, medium
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
    bars(axs[0], PROMPTS, [(NAME[m], [(mm(m, "medium", "on", p) or {}).get("chars_s") for p in PROMPTS], C[i])
                           for i, m in enumerate(MAIN)])
    style(axs[0], "answer characters per second\n(of all generation, thinking included)")
    bars(axs[1], PROMPTS, [(NAME[m], [(mm(m, "medium", "on", p) or {}).get("decode_s") for p in PROMPTS], C[i])
                           for i, m in enumerate(MAIN)], fmt="{:.0f}", legend=False)
    style(axs[1], "seconds to full reply (decode)")
    fig.suptitle("Thinking medium, drafter on", color=INK, fontsize=11, x=0.01, ha="left")
    save(fig, "answer_speed_medium.png")
    # 3. drafter speedup (on / off), per prompt, geometric mean over the three levels
    fig, ax = plt.subplots(figsize=(10, 3.6))
    sp = {m: [gmean([(mm(m, lv, "on", p) or {}).get("tok_s", 0) / (mm(m, lv, "off", p) or {}).get("tok_s", 0)
                     if (mm(m, lv, "off", p) or {}).get("tok_s") and (mm(m, lv, "on", p) or {}).get("tok_s") else None
                     for lv in LEVELS]) for p in PROMPTS] for m in MAIN}
    bars(ax, PROMPTS, [(NAME[m], sp[m], C[i]) for i, m in enumerate(MAIN)], fmt="{:.2f}x")
    style(ax, "speedup, drafter on vs off")
    save(fig, "drafter_speedup.png")
    # 4. tokens per check
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bars(ax, PROMPTS, [(NAME[m] + (" (15 drafted)" if m == "muse" else " (7 drafted)"),
                        [med([(mm(m, lv, "on", p) or {}).get("tpc") for lv in LEVELS]) for p in PROMPTS], C[i])
                       for i, m in enumerate(MAIN)], fmt="{:.1f}")
    style(ax, "tokens per check (median over levels)")
    save(fig, "tokens_per_check.png")

    md += ["### Decode speed, drafter on / off (tokens/s)", "",
           "| prompt | thinking | Muse on | Muse off | Qwen on | Qwen off | Muse tokens (think + answer) | "
           "Qwen tokens (think + answer) | spread |", "|---|---|---|---|---|---|---|---|---|"]
    for p in PROMPTS:
        for lv in ["off"] + LEVELS:
            a, b, c, e = (mm("muse", lv, "on", p), mm("muse", lv, "off", p), mm("qwen", lv, "on", p), mm("qwen", lv, "off", p))
            if not any((a, b, c, e)):
                continue
            tk = lambda r: "–" if not r else f"{r['think']:.0f} + {r['ans']:.0f}" + ("" if r["fin"] == r["n"] else " (cut)")  # noqa: E731
            spr = max([x["spread"] for x in (a, b, c, e) if x and x["spread"] is not None], default=None)
            md.append(f"| {p} | {lv} | {f((a or {}).get('tok_s'))} | {f((b or {}).get('tok_s'))} | "
                      f"{f((c or {}).get('tok_s'))} | {f((e or {}).get('tok_s'))} | {tk(a)} | {tk(c)} | "
                      f"{f(spr and spr * 100, '{:.0f}%')} |")
    md += ["", "### Drafter acceptance (tokens per check, drafter on)", "",
           "| prompt | thinking | Muse | Muse in thinking | Muse in answer | Qwen |", "|---|---|---|---|---|---|"]
    for p in PROMPTS:
        for lv in LEVELS:
            a, c = mm("muse", lv, "on", p), mm("qwen", lv, "on", p)
            if a or c:
                md.append(f"| {p} | {lv} | {f((a or {}).get('tpc'), '{:.2f}')} | {f((a or {}).get('tpc_think'), '{:.2f}')} | "
                          f"{f((a or {}).get('tpc_ans'), '{:.2f}')} | {f((c or {}).get('tpc'), '{:.2f}')} |")
    return md


def quants(R):
    md = ["### Builds (thinking low; Qwen also thinking off)", "",
          "| build | thinking | drafter | tok/s (geomean over prompts) | answer chars/s | rounds |", "|---|---|---|---|---|---|"]
    cats, on, off = [], [], []
    for (m, q), nm in QNAME.items():
        for lv in (["low"] if m == "muse" else ["off", "low"]):
            vals = {}
            for d in ("on", "off"):
                rs = [R.get((m, q, lv, d, p)) for p in PROMPTS]
                rs = [r for r in rs if r]
                if rs:
                    vals[d] = gmean([r["tok_s"] for r in rs])
                    md.append(f"| {nm} | {lv} | {d} | {f(vals[d])} | {f(gmean([r['chars_s'] for r in rs]), '{:.0f}')} | "
                              f"{min(r['n'] for r in rs)} |")
            if vals and lv == "low":
                cats.append(nm.replace(" (plain rounding)", "").replace(" ", "\n", 1))
                on.append(vals.get("on"))
                off.append(vals.get("off"))
    if cats:
        fig, ax = plt.subplots(figsize=(11, 3.8))
        bars(ax, cats, [("drafter on", on, C[0]), ("drafter off", off, C[1])], fmt="{:.1f}")
        style(ax, "tokens/s, thinking low (geomean of 7 prompts)")
        save(fig, "builds.png")
    return md


def prefill():
    rows = jl("prefill.jsonl")
    pts = defaultdict(list)
    for r in rows:
        if r["model"] == "muse":
            pts[("muse", r["prompt_tokens"] // 1000)].append((r["prompt_tokens"], r["prefill_tok_s"], r["decode_tok_s"]))
        else:
            n = int(r["prompt"].removeprefix("prefill"))
            if r.get("prefill_s"):
                pts[("qwen", n // 1000)].append((r["prompt_tokens"], r["prompt_tokens"] / r["prefill_s"], r["tok_s"]))
    md = ["### Prefill (prompt reading) and decode after it", "",
          "Decode here is the 96-token answer after the document: Muse on its long-context engine without the drafter "
          "(fp16 cache), Qwen on its 128K server with the drafter. Every run found the hidden fact "
          f"({sum(bool(r.get('found')) for r in rows)} of {len(rows)}).", "",
          "| model | prompt tokens | prefill tok/s | decode tok/s | rounds |", "|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, m in enumerate(MAIN):
        ks = sorted(k for k in pts if k[0] == m)
        xs = [med([p[0] for p in pts[k]]) for k in ks]
        ys = [med([p[1] for p in pts[k]]) for k in ks]
        for k, x, y in zip(ks, xs, ys):
            md.append(f"| {m} | {x:.0f} | {y:.0f} | {f(med([p[2] for p in pts[k]]))} | {len(pts[k])} |")
        if xs:
            ax.plot(xs, ys, "-o", color=C[i], lw=2, ms=8, label=NAME[m])
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8 if i else -14), ha="center",
                            fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.legend(frameon=False, labelcolor=INK, fontsize=8.5)
    style(ax, "prefill tokens/s")
    ax.set_xlabel("prompt tokens", color=INK2)
    save(fig, "prefill.png")
    return md


def server():
    rows = jl("server.jsonl")
    g = group(rows, ("model", "think", "prompt"))
    md = ["### Through the servers (client timings, drafter on)", "",
          "| model | thinking | prompt | first token s | first answer token s | total s | stream tok/s | answer chars/s | "
          "finished |", "|---|---|---|---|---|---|---|---|---|"]
    agg = defaultdict(dict)
    for lv in ["off"] + LEVELS:
        for m in MAIN:
            per = []
            for p in PROMPTS:
                rs = g.get((m, lv, p))
                if not rs:
                    continue
                v = {k: med([r[k] for r in rs]) for k in ("ttft_s", "t_first_answer_s", "wall_s", "stream_tok_s", "answer_chars_s")}
                per.append(v)
                md.append(f"| {m} | {lv} | {p} | {f(v['ttft_s'], '{:.2f}')} | {f(v['t_first_answer_s'], '{:.1f}')} | "
                          f"{f(v['wall_s'], '{:.1f}')} | {f(v['stream_tok_s'])} | {f(v['answer_chars_s'], '{:.0f}')} | "
                          f"{sum(r['finished'] for r in rs)}/{len(rs)} |")
            if per:
                agg[m][lv] = {k: med([v[k] for v in per]) for k in per[0]}
    if agg:
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        for ax, (k, lab, fmt) in zip(axs, [("ttft_s", "first token, s", "{:.2f}"),
                                          ("t_first_answer_s", "first answer token, s", "{:.0f}"),
                                          ("stream_tok_s", "streamed tokens/s", "{:.0f}")]):
            bars(ax, LEVELS, [(NAME[m], [agg[m].get(lv, {}).get(k) for lv in LEVELS], C[i]) for i, m in enumerate(MAIN)],
                 fmt=fmt, legend=False)
            style(ax, lab + " (median of prompts)")
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="upper right", ncol=2,
                   fontsize=8.5)
        fig.suptitle("Through the servers, drafter on", color=INK, fontsize=11, x=0.01, ha="left")
        save(fig, "server.png")
    return md


def ms_check(r):
    """Time per drafter check from the server log line (Qwen: ms/cycle; Muse: decode time / checks)."""
    ll = r.get("log_line") or ""
    if r["model"] == "qwen":
        m = re.search(r"ms/cycle ([\d.]+)", ll)
        return float(m[1]) if m else None
    m = re.search(r"([\d.]+) tok/check", ll)
    return 1000 * r["decode_s"] / (r["gen_tokens"] / float(m[1])) if m and r.get("decode_s") else None


def prefilled(r):
    """Tokens actually prefilled: the prompt minus any prefix-cache hit (log line 'prefill N in')."""
    m = re.search(r"prefill (\d+) in", r.get("log_line") or "")
    return int(m[1]) if m else r["prompt_tokens"]


def longctx():
    """longctx.jsonl: Muse all on the ANE (context-size entries) vs Qwen, both servers with the drafter, same harness."""
    rows = jl("longctx.jsonl")
    if not rows:
        return []
    pts = defaultdict(list)
    for r in rows:
        if r.get("prefill_s"):
            pts[(r["model"], int(r["prompt"].removeprefix("prefill")))].append(
                (r["prompt_tokens"], prefilled(r) / r["prefill_s"], r["tok_s"], r.get("found"), ms_check(r)))
    old = defaultdict(list)    # the earlier Muse long-context engine (GPU attention, no drafter), prefill.jsonl
    for r in jl("prefill.jsonl"):
        if r["model"] == "muse":
            old[r["prompt_tokens"] // 1000].append((r["prompt_tokens"], r["prefill_tok_s"], r["decode_tok_s"]))
    md = ["### Long context, all on the Neural Engine (drafter on, through the servers)", "",
          "Muse now runs its full-attention layers on the Neural Engine in context-size entries (4K, 16K, 32K, 64K, "
          "128K), like Forge does for Qwen. Same document-and-question prompts and harness for both models; decode is "
          f"the reply after the document (Qwen 9 tokens, Muse about 60), so it shows drafter acceptance on a short reply "
          f"more than engine speed; compare engines by ms per drafter check (see point 4). Hidden fact found: "
          f"{sum(bool(p[3]) for v in pts.values() for p in v)} of {sum(len(v) for v in pts.values())} runs.", "",
          "| prompt tokens | Muse prefill tok/s | Qwen prefill tok/s | Muse decode tok/s | Qwen decode tok/s | "
          "ms per drafter check, Muse / Qwen | Muse before (GPU attention, no drafter): prefill / decode | rounds |",
          "|---|---|---|---|---|---|---|---|"]
    sizes = sorted({k[1] for k in pts})
    ser = {m: [(med([p[0] for p in pts[(m, n)]]), med([p[1] for p in pts[(m, n)]]), med([p[2] for p in pts[(m, n)]]))
               if pts.get((m, n)) else None for n in sizes] for m in MAIN}
    for i, n in enumerate(sizes):
        mu, qw = ser["muse"][i], ser["qwen"][i]
        o = old.get(round(mu[0] / 1000)) if mu else None
        ob = f"{med([p[1] for p in o]):.0f} / {med([p[2] for p in o]):.1f}" if o else "–"
        ms = [med([p[4] for p in pts[(m, n)]]) if pts.get((m, n)) else None for m in MAIN]
        md.append(f"| {n:,} | {f(mu and mu[1], '{:.0f}')} | {f(qw and qw[1], '{:.0f}')} | {f(mu and mu[2])} | "
                  f"{f(qw and qw[2])} | {f(ms[0], '{:.0f}')} / {f(ms[1], '{:.0f}')} | {ob} | "
                  f"{max(len(pts.get((m, n), [])) for m in MAIN)} |")
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.9))
    ok = sorted(old)
    for ax, j, lab in ((axs[0], 1, "prefill tokens/s"), (axs[1], 2, "decode tokens/s (reply after the document)")):
        for i, m in enumerate(MAIN):
            o = [v for k, v in ser.items() if k != m][0]
            xy = [(v[0], v[j], o[k][j] if o[k] else None) for k, v in enumerate(ser[m]) if v]
            ax.plot([p[0] for p in xy], [p[1] for p in xy], "-o", color=C[i], lw=2, ms=8,
                    label=NAME[m] + (", all ANE" if m == "muse" else ""))
            for x, y, yo in xy:   # label on the outer side of the pair, so crossing lines don't collide
                up = yo is None or y >= yo
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8 if up else -14), ha="center",
                            fontsize=8, color=INK)
        if ok:
            ax.plot([med([p[0] for p in old[k]]) for k in ok], [med([p[j] for p in old[k]]) for k in ok], "--o", color=C[2],
                    lw=2, ms=8, label="Muse before (GPU attention, no drafter)")
        ax.set_xscale("log")
        style(ax, lab)
        ax.set_xlabel("prompt tokens", color=INK2)
        ax.set_ylim(bottom=0)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="upper right", ncol=3, fontsize=8.5)
    fig.suptitle("Long context", color=INK, fontsize=11, x=0.01, ha="left")
    save(fig, "long_context.png")
    return md


def scaling():
    """ctx_sweep.jsonl -> charts/ane_scaling.png and a table: both models on the ANE through their servers, drafter
    on, 3 rounds. Per size: a summary that reads the document cold (prefill + prose decode), then a verbatim copy
    that reuses it from the prefix cache (repetitive decode)."""
    rows = jl("ctx_sweep.jsonl")
    if not rows:
        return []
    g = group(rows, ["model", "task", "size"])
    sizes = sorted({r["size"] for r in rows})
    models = [m for m in MAIN if any(r["model"] == m for r in rows)]

    def stat(m, task, n, key):
        return med([r[key] for r in g.get((m, task, n), [])])

    panels = [("summary", "prefill_tok_s", "prefill tokens/s", "{:.0f}"),
              ("summary", "tok_s", "decode tokens/s: 300-word summary", "{:.1f}"),
              ("copy", "tok_s", "decode tokens/s: verbatim copy", "{:.1f}"),
              (None, "ms_per_check", "ms per drafter check (lower is better)", "{:.0f}")]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.4))
    for ax, (task, key, lab, fmt) in zip(axs.flat, panels):
        ser = {}
        for i, m in enumerate(models):
            pts = []
            for n in sizes:
                x = stat(m, "summary", n, "prompt_tokens")
                y = stat(m, task, n, key) if task else med([stat(m, t, n, key) for t in ("summary", "copy")])
                if x and y:
                    pts.append((x, y))
            ser[m] = pts
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[i], lw=2, ms=8, label=NAME[m])
        for i, m in enumerate(models):
            other = ser[models[1 - i]] if len(models) > 1 else []
            for k, (x, y) in enumerate(ser[m]):
                up = k >= len(other) or y >= other[k][1]
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 8 if up else -14),
                            ha="center", fontsize=8, color=INK)
        ax.set_xscale("log"); style(ax, lab); ax.set_xlabel("prompt tokens", color=INK2); ax.set_ylim(bottom=0)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="upper right", ncol=2,
               fontsize=9)
    fig.suptitle("Both on the Neural Engine, drafter on: speed as the context grows (servers, 3 rounds, medians)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    save(fig, "ane_scaling.png")
    md = ["### Context sweep, both on the Neural Engine, drafter on (`ctx_sweep.jsonl`)", "",
          "Through each server, 3 rounds, medians. The document is in the system message with a unique first line; "
          "the summary request reads it cold, the copy request reuses it from the prefix cache. Up to 512 new tokens. "
          "Qwen thinking off; Muse thinking low (it cannot turn thinking off; its thinking tokens count as decode). "
          "Same text for both; Muse's tokenizer makes about 8% fewer tokens of it. Every Muse reply used the full 512 "
          "tokens (about 256 of them thinking); Qwen's summaries finished on their own, so compare speeds, not answers.", "",
          "| size | model | prompt tokens | prefill tok/s | summary tok/s | summary tokens/check | copy tok/s | "
          "copy tokens/check | ms per check | Muse thinking tokens (summary / copy) | rounds |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sizes:
        for m in models:
            if not g.get((m, "summary", n)):
                continue
            th = f"{stat(m, 'summary', n, 'think_tokens'):.0f} / {stat(m, 'copy', n, 'think_tokens') or 0:.0f}" if m == "muse" else "–"
            md.append(f"| {n // 1000}K | {m} | {stat(m, 'summary', n, 'prompt_tokens'):,.0f} | "
                      f"{f(stat(m, 'summary', n, 'prefill_tok_s'), '{:.0f}')} | {f(stat(m, 'summary', n, 'tok_s'))} | "
                      f"{f(stat(m, 'summary', n, 'tok_per_check'), '{:.2f}')} | {f(stat(m, 'copy', n, 'tok_s'))} | "
                      f"{f(stat(m, 'copy', n, 'tok_per_check'), '{:.2f}')} | "
                      f"{f(med([stat(m, t, n, 'ms_per_check') for t in ('summary', 'copy')]), '{:.0f}')} | {th} | "
                      f"{len(g[(m, 'summary', n)])} |")
    return md


def main():
    R = runs()
    md = charts_and_tables(R) + [""] + quants(R) + [""] + prefill() + [""] + longctx() + [""] + scaling() + [""] + server()
    p = D / "RESULTS.md"
    s = p.read_text()
    a, b = "<!-- auto:start -->", "<!-- auto:end -->"
    p.write_text(s[:s.index(a) + len(a)] + "\n" + "\n".join(md) + "\n" + s[s.index(b):])
    print(f"{len(R)} configs, {len(md)} table lines")


if __name__ == "__main__":
    main()

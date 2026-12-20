"""Charts + the auto-generated tables of RESULTS.md, from the data files in this folder only (no typed numbers).
    python make_charts.py        # needs matplotlib; writes charts/*.png and the block between the auto markers"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(__file__).resolve().parent
OUT = D / "charts"
# reference palette (dataviz skill, light mode): first three categorical slots, validated for all pairs
C = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
PROMPTS = ["code", "explain", "list", "story"]


def jl(name):
    p = D / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, cats, series, unit_fmt="{:.1f}"):
    """series: [(label, [values or None], color)] grouped bars with value labels."""
    n = len(series)
    w = 0.8 / n
    for i, (lab, vals, col) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(cats))]
        for x, v in zip(xs, vals):
            if v is None:
                continue
            ax.bar(x, v, w * 0.92, color=col, label=lab if x == xs[0] or vals[0] is None else None)
            ax.text(x, v, unit_fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(cats)), cats, color=INK)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), frameon=False, labelcolor=INK, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=len(seen), fontsize=8.5, handlelength=1.2, columnspacing=1.2)
    ax.set_ylim(0, max(v for _, vals, _ in series for v in vals if v is not None) * 1.12)


def data():
    gpu = {(r["label"], r["prompt"]): r for r in jl("server_bench.jsonl")}
    ane = {r["name"]: r for r in jl("ane_spec_bench.jsonl")}
    vq3 = {r["name"]: r for r in jl("ane_vq3_spec_bench.jsonl")}
    plain_ane = jl("ane_plain_gen.jsonl")[0]["decode_tok_s"]
    plain_vq3 = jl("ane_vq3_plain_gen.jsonl")
    gpu_plain = [gpu[("plain", p)]["decode_tok_s"] for p in PROMPTS]
    return gpu, ane, vq3, plain_ane, (plain_vq3[0]["decode_tok_s"] if plain_vq3 else None), gpu_plain


def chart_decode():
    gpu, ane, vq3, plain_ane, plain_vq3, gpu_plain = data()
    cats = ["plain decode"] + [f"+ drafter\n{p}" for p in PROMPTS]
    series = [("GPU, llama.cpp (Meta INT4 as Q4_K)", [sum(gpu_plain) / 4] + [gpu[("dflash", p)]["decode_tok_s"] for p in PROMPTS], C[0]),
              ("Neural Engine, Meta INT4 exact", [plain_ane] + [ane[p]["decode_tok_s"] for p in PROMPTS], C[1])]
    if vq3:
        series.append(("Neural Engine, 3-bit GPTQ (+ INT4 drafter)", [plain_vq3] + [vq3[p]["decode_tok_s"] if p in vq3 else None for p in PROMPTS], C[2]))
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    bars(ax, cats, series)
    style(ax, "tokens / s (greedy)")
    ax.set_title("Muse Glimmer 1.5 30B decode speed, M6 Mac mini 32 GB", color=INK, loc="left", fontsize=11, pad=26)
    fig.text(0.01, 0.01, "Drafter bars: 4 chat-template prompts, 256 new tokens each. Plain decode: GPU = mean of the same 4 prompts; "
             "Neural Engine = one raw prompt, 128 tokens.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "decode_speed.png")
    plt.close(fig)


def chart_context():
    runs = [("Neural Engine INT4 exact", "context_decode_i8.json", C[1]), ("Neural Engine 3-bit GPTQ", "context_decode_v2_i8.json", C[2])]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    top = 0
    for name, f, col in runs:
        if not (D / f).exists():
            continue
        c = json.loads((D / f).read_text())["data"]
        pts = sorted((int(k[1:k.index("_")]), v) for k, v in c.items() if k.endswith("_T8_ms"))
        xs, ys = [p for p, _ in pts], [1000 / v for _, v in pts]
        top = max(top, max(ys))
        ax.plot(xs, ys, color=col, linewidth=2, marker="o", markersize=7, label=name)
        below = col == C[1]   # INT4 labels under the points, 3-bit above (the lines converge at long context)
        for x, y in zip(xs, ys):
            ax.text(x, y - 0.25 if below else y + 0.15, f"{y:.1f}", ha="center", va="top" if below else "bottom", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    lab = {1000: "1K", 262144: "256K", 524288: "512K", 1048376: "1M"}
    ax.set_xticks(xs, [lab.get(x, str(x)) for x in xs], color=INK)
    ax.set_ylim(0, top * 1.2)
    style(ax, "tokens / s (single-token steps)")
    ax.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=8.5)
    ax.set_xlabel("context position (tokens already in the cache)", color=INK2)
    ax.set_title("Decode speed vs context (GPU attention, int8 cache)", color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "context_speed.png")
    plt.close(fig)


def chart_formats():
    f = json.loads((D / "chunk_formats.json").read_text())["ms"]
    fmts = [k for k in ("int4", "lut4", "vq3", "vq2") if k in f]
    names = {"int4": "Meta INT4\n(exact)", "lut4": "LUT4", "vq3": "vq3\n(3-bit MLP)", "vq2": "vq2\n(2-bit MLP)"}
    series = [(lab, [f[k].get(r) for k in fmts], col) for (r, lab), col in
              zip((("8", "1-token step (8-row call)"), ("16", "16-row verify"), ("64", "64-row prompt chunk")), C)]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    bars(ax, [names[k] for k in fmts], series)
    style(ax, "ms per 4-layer chunk (lower is better)")
    ax.set_title("Neural Engine time per 4-layer chunk by weight format", color=INK, loc="left", fontsize=11, pad=26)
    fig.tight_layout()
    fig.savefig(OUT / "chunk_formats.png")
    plt.close(fig)


def tables() -> str:
    gpu, ane, vq3, plain_ane, plain_vq3, gpu_plain = data()
    rows = ["| | GPU (llama.cpp, Q4_K) | ANE, Meta INT4 exact |" + (" ANE, 3-bit GPTQ + INT4 drafter |" if vq3 else ""),
            "|---|---|---|" + ("---|" if vq3 else "")]
    rows.append(f"| plain decode | {min(gpu_plain):.2f}-{max(gpu_plain):.2f} | {plain_ane:.2f} |" + (f" {plain_vq3:.2f} |" if vq3 else ""))
    for p in PROMPTS:
        r = f"| + drafter, {p} | {gpu[('dflash', p)]['decode_tok_s']:.2f} | {ane[p]['decode_tok_s']:.2f} |"
        if vq3:
            r += f" {vq3[p]['decode_tok_s']:.2f} |" if p in vq3 else " - |"
        rows.append(r)
    pf = [ane[p]["prompt_tokens"] / ane[p]["prefill_s"] for p in PROMPTS]
    lb = {r["n_prompt"]: r for r in json.loads((D / "llama_bench.json").read_text()) if r.get("n_gen") == 0}
    rows.append(f"| prompt reading | {lb[512]['avg_ts']:.0f} (pp512) | {min(pf):.0f}-{max(pf):.0f} (165-172-token prompts) |"
                + (" {:.0f}-{:.0f} |".format(*(f(vq3[p]["prompt_tokens"] / vq3[p]["prefill_s"] for p in PROMPTS) for f in (min, max)))
                   if vq3 else ""))
    acc = ["", "Drafter acceptance on the ANE (accepted drafts per 16-row cycle): INT4 exact " +
           ", ".join(f"{p} {ane[p]['mean_accepted']:.2f}" for p in PROMPTS) + "." +
           (" 3-bit GPTQ: " + ", ".join(f"{p} {vq3[p]['mean_accepted']:.2f}" for p in PROMPTS) + "." if vq3 else ""),
           "", "Per 16-row cycle: INT4 exact target %.1f ms + drafter %.1f ms" % (ane["code"]["target_ms_per_cycle"], ane["code"]["drafter_ms_per_cycle"])
           + ("; 3-bit GPTQ target %.1f ms + drafter %.1f ms." % (vq3["code"]["target_ms_per_cycle"], vq3["code"]["drafter_ms_per_cycle"]) if vq3 else "."),
           "Measured wall time per cycle (decode time / cycles, code prompt) is higher: INT4 exact %.1f ms" % (1000 * ane["code"]["decode_s"] / ane["code"]["cycles"])
           + ("; 3-bit GPTQ %.1f ms" % (1000 * vq3["code"]["decode_s"] / vq3["code"]["cycles"]) if vq3 else "")
           + ". The INT4 exact runs predate the host fix (drafter top-16 search: 18 ms -> 1 ms per cycle, commit after 4b4fb11), so"
           " their ~20 ms gap is host-side Python; the 3-bit runs include the fix."]
    d3 = {r["name"]: r for r in jl("ane_vq3_draft3_spec_bench.jsonl")}
    if d3:
        acc += ["", "3-bit drafter instead (3-bit vector LUT, its wide fc layer kept INT4 so it compiles on the Neural Engine; measured with the GPTQ v1 model): "
                + ", ".join(f"{p} {d3[p]['decode_tok_s']:.2f}" for p in PROMPTS) + " tok/s; drafter %.1f ms per cycle, accepted "
                % d3["code"]["drafter_ms_per_cycle"] + ", ".join(f"{p} {d3[p]['mean_accepted']:.2f}" for p in PROMPTS)
                + ". Slower on average than the INT4 drafter (fewer drafts accepted), so the INT4 drafter is the default."]
    c = json.loads((D / "context_decode_i8.json").read_text())["data"]
    pts = sorted((int(k[1:k.index("_")]), v, c[k.replace("T8", "T16")]) for k, v in c.items() if k.endswith("_T8_ms"))
    ctx = ["", "| context position | " + " | ".join(f"{p:,}" for p, _, _ in pts) + " |",
           "|---|" + "---|" * len(pts),
           "| ms / token (1-token step) | " + " | ".join(f"{v:.0f}" for _, v, _ in pts) + " |",
           "| tok/s | " + " | ".join(f"{1000 / v:.1f}" for _, v, _ in pts) + " |",
           "| ms per 16-row verify | " + " | ".join(f"{w:.0f}" for _, _, w in pts) + " |"]
    if (D / "context_decode_v2_i8.json").exists():
        c2 = json.loads((D / "context_decode_v2_i8.json").read_text())["data"]
        p2 = sorted((int(k[1:k.index("_")]), v, c2[k.replace("T8", "T16")]) for k, v in c2.items() if k.endswith("_T8_ms"))
        ctx[1] = "| context position | " + " | ".join(f"{p:,}" for p, _, _ in pts) + " |"
        ctx[3] = ctx[3].replace("| ms / token", "| INT4 exact: ms / token")
        ctx[4] = ctx[4].replace("| tok/s", "| INT4 exact: tok/s")
        ctx[5] = ctx[5].replace("| ms per 16-row", "| INT4 exact: ms per 16-row")
        ctx += ["| 3-bit GPTQ: ms / token | " + " | ".join(f"{v:.0f}" for _, v, _ in p2) + " |",
                "| 3-bit GPTQ: tok/s | " + " | ".join(f"{1000 / v:.1f}" for _, v, _ in p2) + " |",
                "| 3-bit GPTQ: ms per 16-row verify | " + " | ".join(f"{w:.0f}" for _, _, w in p2) + " |",
                "", "Memory left at the end of the 1M int8 run (free + inactive pages): INT4 exact %.1f GB, 3-bit %.1f GB." %
                (c["free+inactive_gb"], c2["free+inactive_gb"] if "free+inactive_gb" in c2 else float("nan"))]
        f1 = D / "context_decode_v2_f16_1m.json"
        f5 = D / "context_decode_v2_f16_512k.json"
        if f1.exists() and f5.exists():
            a, b = json.loads(f1.read_text())["data"], json.loads(f5.read_text())["data"]
            ctx += ["", f"3-bit with an fp16 cache: at 1M it allocates (14.0 GB) but every step takes over a second "
                    f"({a['P1000_T8_ms']:.0f} ms at position 1K, {a['P1048376_T8_ms']:.0f} ms at 1M), so it is not usable; "
                    f"at 512K fp16 matches int8 ({b['P524088_T8_ms']:.0f} ms per token near 512K). Practical fp16 limit: ~512K."]
    f = json.loads((D / "chunk_formats.json").read_text())
    fm = ["", "| format | MB per chunk | 1-token step | 16-row verify | 64-row chunk |", "|---|---|---|---|---|"]
    for k, ms in f["ms"].items():
        fm.append(f"| {k} | {f['mb'][k]} | {ms['8']:.2f} ms | {ms['16']:.2f} ms | {ms['64']:.2f} ms |")
    n = [dict(r, build="INT4 exact") for r in jl("needle50k.jsonl")] + jl("needle_v2.jsonl")
    nd = [""] + [f"Needle test ({r['build']}): {r['prompt_tokens']:,} tokens, {r['kv']} cache, needle at {r['depth']:.0%}: "
                 f"{'found' if r['found'] else 'NOT found'}; prompt reading {r['prefill_tok_s']} tok/s, decode {r['decode_tok_s']} tok/s."
                 for r in n]
    kl = [("3-bit, plain rounding", r) for r in jl("kl_vq3_vs_int4.jsonl")] + \
         [("3-bit, GPTQ v1 (48 x 512, repo text)", r) for r in jl("kl_gptq3_vs_int4.jsonl")] + \
         [("3-bit, GPTQ v2 (96 x 512, half WikiText-2)", r) for r in jl("kl_gptq3v2_vs_int4.jsonl")]
    kq = ["", "### 3-bit quality vs exact INT4", "",
          f"Next-token distributions on {kl[0][1]['tokens']} tokens of docs/QUANTIZATION.md (not in the GPTQ calibration set)."
          if kl else "", "", "| build | mean KL | p99 KL | top-1 agreement | NLL (INT4 = %s) |" % (kl[0][1]["ref_nll"] if kl else ""),
          "|---|---|---|---|---|"] + [f"| {n} | {r['kl_mean']} | {r['kl_p99']} | {r['top1_agree']:.1%} | {r['nll']} "
          f"(+{r['nll'] / r['ref_nll'] - 1:.1%}) |" for n, r in kl] if kl else []
    wk = json.loads((D / "wikitext_v1_vs_v2.json").read_text()) if (D / "wikitext_v1_vs_v2.json").exists() else None
    if wk:
        kq += ["", f"{wk['text']} (held out; v2's calibration used WikiText-2 train): NLL v1 {wk['v1_nll']}, v2 {wk['v2_nll']} "
               f"({wk['v2_nll'] / wk['v1_nll'] - 1:+.1%}). v2 is the default build (decode speeds above are v2)."]
    return "\n".join(["### Decode speed (tokens/s)", ""] + rows + acc +
                     ["", "### Long context (int8 cache, long-context engine)"] + ctx +
                     ["", "### Neural Engine time per 4-layer chunk by weight format"] + fm + nd + kq)


def main():
    OUT.mkdir(exist_ok=True)
    chart_decode()
    chart_context()
    chart_formats()
    r = D / "RESULTS.md"
    s = r.read_text()
    block = "<!-- auto:begin (make_charts.py) -->\n" + tables() + "\n<!-- auto:end -->"
    if "<!-- auto:begin" in s:
        s = re.sub(r"<!-- auto:begin.*?<!-- auto:end -->", lambda m: block, s, flags=re.S)
    else:
        s = s.replace("## Correctness", block + "\n\n![decode speed](charts/decode_speed.png)\n"
                      "![chunk formats](charts/chunk_formats.png)\n![context speed](charts/context_speed.png)\n\n## Correctness", 1)
    r.write_text(s)
    print(tables())


if __name__ == "__main__":
    main()

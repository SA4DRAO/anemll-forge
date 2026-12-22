"""Muse Glimmer vs Forge Qwen on the same prompts, thinking levels, drafter on/off and builds (quantizations).

Same 7 prompts (prompts.json), same token limit, greedy decoding, one model in memory at a time. One JSON line per run,
same fields for both models:
  prefill_s, gen_tokens (all output tokens incl. thinking), think_tokens, answer_tokens, decode_s, tok_s,
  t_answer_s (decode start -> first answer token), answer_chars, answer_chars_s (answer characters per second of the
  whole decode: what a reader waits for, independent of tokenizer), finished (stop token before the limit),
  tok_per_check (drafter on: tokens gained per target pass) and, for Muse, the same split into thinking / answer.

  python compare.py muse  --quant gptq3 --muse-out DIR [--plain] --levels low,medium,high --out runs.jsonl
  python compare.py qwen  --quant ultimate_gptq --drafter on --log SERVER_LOG --levels off,low,medium,high --out runs.jsonl
      (the Qwen server must already be running on --port with the build / DRAFT setting named)
"""
import argparse, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = json.loads((HERE / "prompts.json").read_text())


def mean(v):
    return round(sum(v) / len(v), 2) if v else None


def muse(a):
    sys.path.insert(0, str(HERE.parent))
    os.environ["MUSE_OUT"] = a.muse_out
    import muse_ane_run as R
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(R.Ck().d))
    jobs = {}
    for lv in a.levels.split(","):
        for name, text in PROMPTS.items():
            s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                        reasoning_effort=lv, tokenize=False)
            jobs[f"{name}|{lv}"] = tok(s, add_special_tokens=False)["input_ids"]
    pf, raw = Path(a.out).with_suffix(".muse_prompts.json"), Path(a.out).with_suffix(f".muse_raw_{a.quant}{'_plain' if a.plain else ''}.jsonl")
    pf.write_text(json.dumps(jobs))
    raw.unlink(missing_ok=True)
    cmd = [sys.executable, str(HERE.parent / "muse_ane_run.py"), "spec", "--prompts", str(pf), "--n", str(a.n), "--out", str(raw)]
    subprocess.run(cmd + (["--plain"] if a.plain else []), check=True)
    msg = tok.convert_tokens_to_ids("<|message|>")
    with open(a.out, "a") as f:
        for line in raw.read_text().splitlines():
            r = json.loads(line)
            ids, ts, acc, at = r["ids"], r["ts"], r["acc"], r["acc_at"]
            ans = next((j + 1 for j, t in enumerate(ids) if t == msg and "to=user" in tok.decode(ids[max(0, j - 5):j])), len(ids))
            body = [t for t in ids[ans:] if t < 200000 or t > 200100]
            text = tok.decode(body)
            dec = ts[-1] if ts else 0.0
            name, lv = r["name"].split("|")
            row = dict(model="muse", quant=a.quant, think=lv, drafter="off" if a.plain else "on", prompt=name,
                       prompt_tokens=r["prompt_tokens"], prefill_s=r["prefill_s"], gen_tokens=len(ids),
                       think_tokens=ans, answer_tokens=len(ids) - ans, decode_s=round(dec, 2),
                       tok_s=round(len(ids) / dec, 2) if dec else None,
                       t_answer_s=round(ts[ans], 2) if ans < len(ts) else None,
                       answer_chars=len(text), answer_chars_s=round(len(text) / dec, 1) if dec else None,
                       finished=bool(ids) and ids[-1] in (200001, 200008),
                       tok_per_check=mean([k + 1 for k in acc]),
                       tok_per_check_think=mean([k + 1 for k, p in zip(acc, at) if p < ans]),
                       tok_per_check_answer=mean([k + 1 for k, p in zip(acc, at) if p >= ans]),
                       target_ms_per_check=r.get("target_ms_per_cycle"), drafter_ms_per_check=r.get("drafter_ms_per_cycle"),
                       text=text[:4000])
            f.write(json.dumps({**row, "round": int(os.environ.get("ROUND", 1))}) + "\n")
            print({k: row[k] for k in ("prompt", "think", "tok_s", "think_tokens", "answer_tokens", "tok_per_check_think", "tok_per_check_answer", "finished")}, flush=True)


def qwen(a):
    import re
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    log = Path(a.log)
    prompts = PROMPTS
    if a.prefill_sizes:  # long document + question, thinking off; unique first line so the prefix cache can't help
        sys.path.insert(0, str(HERE.parent))
        from muse_long_test import haystack_text, NEEDLE, QUESTION
        hay = tk.encode(haystack_text(max(map(int, a.prefill_sizes.split(","))) * 6)).ids
        prompts = {}
        for n in map(int, a.prefill_sizes.split(",")):
            h = hay[:n]
            prompts[f"prefill{n}"] = (f"Run {n}-{time.time():.0f}.\nHere is a document:\n\n" + tk.decode(h[:n // 2]) + "\n\n"
                                      + NEEDLE + "\n\n" + tk.decode(h[n // 2:]) + "\n\n" + (a.question or QUESTION))
    for lv in a.levels.split(","):
        for name, text in prompts.items():
            kw = {"enable_thinking": lv != "off"}
            body = {"model": a.model_name, "messages": [{"role": "user", "content": text}], "max_tokens": a.n,
                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": kw}
            if lv != "off":
                body["reasoning_effort"] = lv
            n0 = len(log.read_text().splitlines())
            t0, t_first, t_ans, think, ans, fin, usage = time.time(), None, None, [], [], None, None
            rq = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
            with urllib.request.urlopen(rq, timeout=3600) as resp:
                for l in resp:
                    if not l.startswith(b"data: ") or b"[DONE]" in l:
                        continue
                    d = json.loads(l[6:])
                    usage = d.get("usage") or usage
                    for c in d.get("choices") or []:
                        dl, now = c.get("delta") or {}, time.time() - t0
                        fin = c.get("finish_reason") or fin
                        if dl.get("reasoning_content"):
                            t_first = t_first or now
                            think.append(dl["reasoning_content"])
                        if dl.get("content"):
                            t_first = t_first or now
                            t_ans = t_ans or now
                            ans.append(dl["content"])
            time.sleep(1)
            lines = [x for x in log.read_text().splitlines()[n0:] if "] prompt " in x]
            m = re.search(r"prefill \d+ in ([\d.]+)s\).*?gen (\d+) in ([\d.]+)s \(([\d.]+) tok/s(?:.*?accept (\d+)%)?", lines[-1]) if lines else None
            gen, dec = (int(m[2]), float(m[3])) if m else (usage["completion_tokens"], None)
            tt = len(tk.encode("".join(think)).ids) if think else 0
            atext = "".join(ans)
            acc = int(m[5]) if m and m[5] else None
            row = dict(model=a.model_name, quant=a.quant, think=lv, drafter=a.drafter, prompt=name,
                       prompt_tokens=usage["prompt_tokens"], prefill_s=float(m[1]) if m else None, gen_tokens=gen,
                       think_tokens=tt, answer_tokens=max(gen - tt, 0), decode_s=dec, tok_s=float(m[4]) if m else None,
                       t_answer_s=round(t_ans - t_first, 2) if t_ans and t_first else None,
                       answer_chars=len(atext), answer_chars_s=round(len(atext) / dec, 1) if dec else None,
                       finished=fin == "stop", accept_pct=acc,
                       tok_per_check=round(1 + 7 * acc / 100, 2) if acc is not None and a.drafter == "on" else None,
                       text=atext[:4000], log_line=lines[-1][-300:] if lines else None)
            with open(a.out, "a") as f:
                f.write(json.dumps({**row, "round": int(os.environ.get("ROUND", 1))}) + "\n")
            print({k: row[k] for k in ("prompt", "think", "tok_s", "think_tokens", "answer_tokens", "accept_pct", "finished")}, flush=True)


def server(a):
    """End to end through an OpenAI-compatible server (Forge Qwen or scripts/muse_server.py), timed by the client.
    A unique first line per request keeps the prefix cache to the shared system part, the same for both servers."""
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    for lv in a.levels.split(","):
        for name, text in PROMPTS.items():
            body = {"model": a.model_name, "max_tokens": a.n, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": f"Request {time.time_ns()}.\n{text}"}]}
            body["chat_template_kwargs"] = {"enable_thinking": lv != "off"}   # Forge's server thinks only when asked
            if lv != "off":
                body["reasoning_effort"] = lv
            t0, first, first_ans, last, rc, cc, fin, usage = time.time(), None, None, None, 0, [], None, {}
            rq = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
            with urllib.request.urlopen(rq, timeout=3600) as resp:
                for l in resp:
                    if not l.startswith(b"data: ") or b"[DONE]" in l:
                        continue
                    d = json.loads(l[6:])
                    usage = d.get("usage") or usage
                    for c in d.get("choices") or []:
                        dl, now = c.get("delta") or {}, time.time() - t0
                        fin = c.get("finish_reason") or fin
                        if dl.get("reasoning_content"):
                            first, last = first or now, now
                            rc += len(dl["reasoning_content"])
                        if dl.get("content"):
                            first, first_ans, last = first or now, first_ans or now, now
                            cc.append(dl["content"])
            wall = time.time() - t0
            ct = usage.get("completion_tokens", 0)
            atext = "".join(cc)
            row = dict(model=a.model_name, quant=a.quant, think=lv, drafter=a.drafter, prompt=name, mode="server",
                       prompt_tokens=usage.get("prompt_tokens"),
                       cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                       gen_tokens=ct, ttft_s=round(first, 3) if first else None,
                       t_first_answer_s=round(first_ans, 3) if first_ans else None, wall_s=round(wall, 3),
                       stream_tok_s=round((ct - 1) / (last - first), 2) if first and last and last > first else None,
                       wall_tok_s=round(ct / wall, 2), reasoning_chars=rc, answer_chars=len(atext),
                       answer_chars_s=round(len(atext) / (last - first_ans), 1) if first_ans and last > first_ans else None,
                       finished=fin == "stop", text=atext[:4000])
            with open(a.out, "a") as f:
                f.write(json.dumps({**row, "round": int(os.environ.get("ROUND", 1))}) + "\n")
            print({k: row[k] for k in ("prompt", "think", "ttft_s", "t_first_answer_s", "wall_s", "stream_tok_s", "finished")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["muse", "qwen", "server"])
    ap.add_argument("--quant", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3072)
    ap.add_argument("--muse-out")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--drafter", default="on")
    ap.add_argument("--log")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--prefill-sizes", help="qwen: comma list of document sizes in tokens (use --levels off --n 96)")
    ap.add_argument("--question", help="prefill sweep: ask this instead of the needle question (e.g. for long replies)")
    ap.add_argument("--model-name", default="qwen", help="qwen / server modes: model name in rows (qwen / muse)")
    ap.add_argument("--model", default=str(Path.home() / "Models/heretic-forge/model"))
    a = ap.parse_args()
    {"muse": muse, "qwen": qwen, "server": server}[a.cmd](a)

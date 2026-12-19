"""Greedy decode tok/s from llama-server /completion timings on a fixed prompt set (used by gpu_bench.sh and for the
ANE comparison). usage: server_bench.py LABEL [port]"""
import json
import sys
import urllib.request

PROMPTS = {
    "code": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "explain": "Explain how a transformer's attention mechanism works to a high school student.",
    "list": "List 20 countries and their capitals, one per line.",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
}


def main():
    label = sys.argv[1]
    port = sys.argv[2] if len(sys.argv) > 2 else "8799"
    for name, p in PROMPTS.items():
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "seed": 1,
                "reasoning_effort": "low"}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=1800))
        t = r.get("timings", {})
        print(json.dumps({"label": label, "prompt": name, "prompt_n": t.get("prompt_n"), "prefill_tok_s": round(t.get("prompt_per_second", 0), 1),
                          "gen_n": t.get("predicted_n"), "decode_tok_s": round(t.get("predicted_per_second", 0), 2),
                          "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                          "text": (r["choices"][0]["message"].get("content") or "")[:120]}), flush=True)


if __name__ == "__main__":
    main()

import json, re, sys, time, urllib.request, pathlib
S=pathlib.Path(__file__).parent; name=sys.argv[1]; log=S/f"{name}.log"; U="http://127.0.0.1:8770/v1/chat/completions"
long=(S/"doc.txt").read_text()+"\n\nSummarize the three most important points above."
def run(case, content, n):
    body={"model":"qwen38-27b-ane","messages":[{"role":"user","content":content}],"max_tokens":n,"temperature":0,"stream":True,
          "stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":False}}
    t=time.time(); first=None; usage=None
    with urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{"content-type":"application/json"}),timeout=1200) as r:
        for l in r:
            if not l.startswith(b"data: ") or b"[DONE]" in l: continue
            d=json.loads(l[6:]); usage=d.get("usage") or usage; c=d.get("choices") or []
            if first is None and c and c[0].get("delta",{}).get("content"): first=time.time()-t
    time.sleep(1)
    line=[x for x in log.read_text().splitlines() if "] prompt " in x][-1]
    m=re.search(r"prefill \d+ in ([\d.]+)s\).*?gen (\d+) in ([\d.]+)s \(([\d.]+) tok/s(?:.*?accept (\d+)%)?(?:.*?draft ([\d.]+) verify ([\d.]+))?",line)
    r=dict(case=case,ttft=round(first or -1,1),total=round(time.time()-t,1),prompt=usage["prompt_tokens"],
           cached=usage["prompt_tokens_details"]["cached_tokens"],prefill_s=float(m[1]),gen=int(m[2]),toks=float(m[4]),
           accept=m[5] and int(m[5]),draft_ms=m[6] and float(m[6]),verify_ms=m[7] and float(m[7]))
    print(json.dumps(r),flush=True); return r
CODE="Write a Python function that merges two sorted lists, with a docstring and three unit tests."
PROSE="Explain to a curious teenager how vaccines train the immune system."
run("warmup","Say hello.",10)
res=[run("code 1",CODE,400),run("prose 1",PROSE,300),run("code 2",CODE,400),run("prose 2",PROSE,300),
     run("long cold",long,100),run("other request","Name three fruits.",30),run("long after other",long,100)]
(S/"results"/f"{name}.json").write_text(json.dumps(res,indent=1))

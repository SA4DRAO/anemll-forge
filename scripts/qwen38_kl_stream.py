"""BF16 teacher reference for m6_kl512_eval.py on a 32 GB Mac: the checkpoint streamed one decoder layer at a time
(qwen38_gptq_27b's loader and layer runner), so the 54 GB model never has to fit in memory.

Writes TRACE/trace.npz (ids, lengths: NSEQ rows of SEQ tokens of WikiText-2 test, which GPTQ does not calibrate on)
and TRACE/ref.npz (per position the top-512 log-probs and ids, and the NLL of the next token), the files
`m6_kl512_eval.py run --ref-dir TRACE` reads.

    MODEL=<bf16 checkpoint> WIKI=<dir with wiki2_test.txt> TRACE=<out dir> [NSEQ=24 SEQ=1024] python qwen38_kl_stream.py"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("NCAL", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen38_gptq_27b as G  # noqa: E402

TOPK = 512
TRACE = Path(os.environ["TRACE"])
NSEQ = int(os.environ.get("NSEQ", "24"))


def main():
    TRACE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = G.chunks("test", NSEQ)                              # (NSEQ, SEQ) int64
    np.savez(TRACE / "trace.npz", ids=ids.reshape(-1).numpy().astype(np.int32),
             lengths=np.full(NSEQ, ids.shape[1], np.int32))
    model, text, lm_head = G.load()
    for m in (text.embed_tokens, text.norm, text.rotary_emb, lm_head):
        m.to(G.DEVICE)
    hs = [text.embed_tokens(ids[b:b + G.BATCH].to(G.DEVICE)) for b in range(0, NSEQ, G.BATCH)]
    for i, layer in enumerate(text.layers):
        t = time.time()
        layer.to(G.DEVICE)
        hs = G.run_layer(text, i, layer, hs)
        layer.to("meta")                                      # streamed: the layer is not needed again
        if G.DEVICE.type == "mps":
            torch.mps.empty_cache()
        print(f"L{i:02d} {time.time() - t:.0f}s", flush=True) if i % 8 == 0 else None
    top_i, top_v, nll = [], [], []
    for b, h in zip(range(0, NSEQ, G.BATCH), hs):
        hidden = text.norm(h)
        for s in range(hidden.shape[0]):
            lp = F.log_softmax(lm_head(hidden[s, :-1]).float(), dim=-1)   # predicts ids[1:]
            v, k = lp.topk(TOPK, dim=-1)
            top_i.append(k.to(torch.int32).cpu().numpy())
            top_v.append(v.cpu().numpy())
            nxt = ids[b + s, 1:].to(G.DEVICE)
            nll.append(-lp.gather(1, nxt[:, None])[:, 0].cpu().numpy())
    np.savez(TRACE / "ref.npz", ids=np.concatenate(top_i), lp=np.concatenate(top_v), nll=np.concatenate(nll))
    n = np.concatenate(nll)
    print(f"ref: {NSEQ} x {ids.shape[1]} tokens, bf16 ppl {np.exp(n.astype(np.float64).mean()):.3f} "
          f"({time.time() - t0:.0f}s) -> {TRACE}", flush=True)


if __name__ == "__main__":
    main()

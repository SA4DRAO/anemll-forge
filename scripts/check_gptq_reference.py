"""Independent check of scripts/muse_gptq.py gptq(): runs the real function source (exec'd, DEV=cuda) and compares it to a
textbook GPTQ written differently (explicit inverse Hessian with rank-1 eliminations, float64, no Cholesky, no blocks)."""
import re, sys, torch
src = open(sys.argv[1]).read()
body = src[src.index("def fit_codebook("):src.index("class Acc")]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ns = {"torch": torch, "DEV": DEV}
exec(body, ns)
gptq, fit_codebook = ns["gptq"], ns["fit_codebook"]

def reference(w, H, c, rs, cd, damp=0.01, act_order=True):
    """Same codebook c and row scales rs; returns indices (rows/cd, cols)."""
    w, H, c, rs = (t.double().cpu() for t in (w, H, c, rs))
    rows, cols = w.shape
    W = w / rs
    H = H.clone(); dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, dtype=H.dtype)
    order = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(cols)
    Hi = torch.linalg.inv(H)
    idx = torch.empty(rows // cd, cols, dtype=torch.long)
    remaining = list(order.tolist())
    for j in order.tolist():
        v = W[:, j].view(rows // cd, cd)
        a = torch.cdist(v, c).argmin(1)
        idx[:, j] = a
        e = (W[:, j] - c[a].reshape(rows)) / Hi[j, j]
        remaining.remove(j)
        if remaining:
            r = torch.tensor(remaining)
            W[:, r] -= e[:, None] * Hi[j, r][None]
        Hi = Hi - Hi[:, j:j + 1] @ Hi[j:j + 1, :] / Hi[j, j]   # eliminate j (OBS update)
    return idx

torch.manual_seed(0)
ok = True
for rows, cols, cd, n in ((128, 256, 2, 64), (96, 192, 1, 16), (64, 300, 2, 16)):
    w = torch.randn(rows, cols, device=DEV)
    A = torch.randn(4 * cols, cols, device=DEV) @ torch.diag(torch.logspace(-1, 1, cols, device=DEV))  # correlated, uneven inputs
    A[:, 5] = 0                                                                                        # one dead input
    H = A.T @ A
    lut, idx, rs16, (e_rtn, e_gptq) = gptq(w, H, cd, n)
    c = torch.from_numpy(lut).float().to(DEV)                       # the codebook gptq used (k-means on GPU is not bit-reproducible)
    rs = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)      # gptq's row scales
    ref = reference(w, H, c, rs, cd)
    agree = (torch.from_numpy(idx).long() == ref).float().mean().item()
    print(f"{rows}x{cols} cd={cd} n={n}: index agreement with reference {agree:.4f}; output error RTN {e_rtn:.4f} -> GPTQ {e_gptq:.4f}")
    ok &= agree > 0.99 and e_gptq < e_rtn
print("PASS" if ok else "FAIL")

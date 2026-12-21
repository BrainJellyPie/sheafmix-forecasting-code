"""Training-step cost and peak memory versus channel count C (B = 32, L = H = 96).

Each (model, C) pair runs in a fresh subprocess so that peak memory is measured cleanly
(peak memory during the timed steps minus memory before the first step; median of 5 timed steps after one warm-up
step).  A naive sheaf implementation that
materialises the B x C x C x k disagreement tensor is included to show what the factorised update avoids.
"""
import os, sys, json, time, subprocess, resource
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYC = int(os.environ.get("EFF_CYCLE", "0"))     # residual cycle component of the final model (0 = off)
OUT = os.environ.get("EFF_OUT", os.path.join(ROOT, "results_fullval", "efficiency_hd.json" if CYC else "efficiency.json"))
CS = [16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384]
MODELS = ["CI", "SheafMix", "Sheaf-nogate", "Sheaf-topk", "Sheaf-naive", "Graph", "Attn", "iTransformer", "SOFTS", "TSMixer", "TQNet"]


DEVICE = torch.device(os.environ.get("EFF_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))


def mem_mb(peak=False):
    """Allocated (or peak allocated) memory of the device in MB."""
    if DEVICE.type == "cuda":
        return (torch.cuda.max_memory_allocated(DEVICE) if peak else torch.cuda.memory_allocated(DEVICE)) / 2 ** 20
    if peak:                                   # high-water mark of the process
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2 ** 20 if sys.platform == "darwin" else r / 1024.0
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        return 0.0


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


class NaiveSheafMix(nn.Module):
    """Same model, but the sheaf Laplacian is applied by materialising all pairwise disagreements."""

    def __init__(self, inner):
        super().__init__(); self.m = inner
        for mx in self.m.mixers:
            mx.forward = self._naive(mx)

    @staticmethod
    def _naive(mx):
        def f(z):
            a = torch.sigmoid(mx.alpha); V = mx.bases(); P = torch.einsum("ckd,bcd->bck", V, z)
            W = mx.weights(); deg = W.sum(1)
            diff = P[:, None, :, :] - P[:, :, None, :]            # (B, C, C, k): p_j - p_i
            agg = (W[None] * diff).sum(2)
            dP = a * agg / (1.0 + deg)[None]
            return z + torch.einsum("ckd,bck->bcd", V, dP)
        return f

    def forward(self, b):
        return self.m(b)


def bench(model_name, C):
    torch.manual_seed(0)
    from sheaf_models import build_ours
    from baselines import build_baseline
    cfg = json.load(open(os.path.join(ROOT, "configs", "final_config.json")))
    L = H = 96; B = 32
    extra = dict(cycle=CYC) if CYC else {}
    if model_name == "Sheaf-naive":
        model = NaiveSheafMix(build_ours("SheafMix", L, H, C, **cfg["SheafMix"], **extra))
    elif model_name == "Sheaf-nogate":
        model = build_ours("SheafMix", L, H, C, **{**cfg["SheafMix"], "gate": "ones"}, **extra)
    elif model_name == "Sheaf-topk":
        model = build_ours("SheafMix", L, H, C, **{**cfg["SheafMix"], "gate": "topk", "topk": 32}, **extra)
    elif model_name in ("CI", "SheafMix", "Graph", "Attn"):
        base = (cfg.get(model_name) or cfg["SheafMix"]) if model_name != "Attn" else {"lin_path": True}
        model = build_ours(model_name, L, H, C, **base, **extra)
    else:
        model = build_baseline(model_name, "ECL", L, H, C)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    b = dict(x=torch.randn(B, L, C), y=torch.randn(B, H, C), xm=torch.zeros(B, L, 4), ym=torch.zeros(B, 48 + H, 4),
             ylab=torch.randn(B, 48 + H, C), cyc=torch.zeros(B, dtype=torch.long), abs=torch.arange(B))
    b = {k: v.to(DEVICE) for k, v in b.items()}
    sync(); base = mem_mb()
    ts = []
    for i in range(6):
        sync(); t = time.time()
        loss = ((model(b) - b["y"]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        sync(); ts.append(time.time() - t)
    peak = mem_mb(peak=True)
    out = dict(step_s=float(np.median(ts[1:])), peak_mb=peak - base, params=sum(p.numel() for p in model.parameters()))
    if model_name == "Sheaf-topk":       # partner search, run once per refresh: its cost is added per step
        search = 0.0
        for mx in model.mixers:
            mx._nbr = None; mx._calls = 0; t = time.time(); mx.neighbours(); search += time.time() - t
        out["search_s"] = search; out["step_s_no_search"] = out["step_s"]
        out["step_s"] = out["step_s"] + search / model.mixers[0].refresh
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        print(json.dumps(bench(sys.argv[2], int(sys.argv[3])))); sys.exit(0)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    # all models are measured one after another under identical conditions
    for C in CS:
        for m in MODELS:
            k = f"{m}|C={C}"
            if k in res: continue
            # skip a model once it has failed (OOM / timeout) at a smaller C
            if any(res.get(f"{m}|C={c}", {}).get("status") in ("oom", "timeout") for c in CS if c < C):
                res[k] = {"status": "skipped"}; continue
            try:
                p = subprocess.run([sys.executable, __file__, "one", m, str(C)], capture_output=True, text=True, timeout=900,
                               env=dict(os.environ))
                if p.returncode == 0:
                    r = json.loads(p.stdout.strip().splitlines()[-1]); r["status"] = "ok"
                else:
                    r = {"status": "oom" if p.returncode in (-9, 137) or "memory" in p.stderr.lower() else "error",
                         "err": p.stderr[-300:]}
            except subprocess.TimeoutExpired:
                r = {"status": "timeout"}
            res[k] = r; json.dump(res, open(OUT, "w"), indent=1)
            print(k, r.get("status"), r.get("step_s"), r.get("peak_mb"), flush=True)

"""Training-step cost and peak memory versus channel count C (B = 32, L = H = 96).

Each (model, C) pair runs in a fresh subprocess so that peak memory is measured cleanly
(peak RSS during 3 timed steps minus RSS before the first step).  A naive sheaf implementation that
materialises the B x C x C x k disagreement tensor is included to show what the factorised update avoids.
"""
import os, sys, json, time, subprocess, resource
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYC = int(os.environ.get("EFF_CYCLE", "0"))     # residual cycle component of the final model (0 = off)
OUT = os.path.join(ROOT, "results_fullval", "efficiency_hd.json" if CYC else "efficiency.json")
CS = [16, 64, 256, 512, 1024, 2048]
MODELS = ["CI", "SheafMix", "Sheaf-naive", "Graph", "Attn", "iTransformer", "SOFTS", "TSMixer", "TQNet"]


def rss_mb(field="VmRSS"):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024.0
    return float("nan")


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
    torch.set_num_threads(1); torch.manual_seed(0)
    from sheaf_models import build_ours
    from baselines import build_baseline
    cfg = json.load(open(os.path.join(ROOT, "configs", "final_config.json")))
    L = H = 96; B = 32
    extra = dict(cycle=CYC) if CYC else {}
    if model_name == "Sheaf-naive":
        model = NaiveSheafMix(build_ours("SheafMix", L, H, C, **cfg["SheafMix"], **extra))
    elif model_name in ("CI", "SheafMix", "Graph", "Attn"):
        base = (cfg.get(model_name) or cfg["SheafMix"]) if model_name != "Attn" else {"lin_path": True}
        model = build_ours(model_name, L, H, C, **base, **extra)
    else:
        model = build_baseline(model_name, "ECL", L, H, C)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    b = dict(x=torch.randn(B, L, C), y=torch.randn(B, H, C), xm=torch.zeros(B, L, 4), ym=torch.zeros(B, 48 + H, 4),
             ylab=torch.randn(B, 48 + H, C), cyc=torch.zeros(B, dtype=torch.long))
    base = rss_mb()
    ts = []
    for i in range(4):
        t = time.time()
        loss = ((model(b) - b["y"]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time() - t)
    peak = rss_mb("VmHWM")
    return dict(step_s=float(np.median(ts[1:])), peak_mb=peak - base, params=sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        with open("/proc/self/oom_score_adj", "w") as f: f.write("1000")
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
                p = subprocess.run([sys.executable, __file__, "one", m, str(C)], capture_output=True, text=True, timeout=420,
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

"""Controlled coupling benchmark with a known sheaf structure.

C = 32 channels in G = 4 groups of 8.  Each channel observes
    x_i(t) = sqrt(rho) * lam_i * s_g(i)(t) + sqrt(1 - rho) * p_i(t) + sigma * eps_i(t)
  s_g : group latent, AR(1) with phi = 0.97 (unit variance)                 -> shared coordinate of the sheaf
  p_i : private dynamics = two sinusoids with channel-specific periods + AR(1) noise   -> private coordinates
  lam_i in {-1.5..-0.5} U {0.5..1.5}: loadings with mixed signs (half of each group is anti-aligned)
  eps_i: observation noise (sigma = 0.5)
rho sweeps from 0 (no coupling: channel independence is optimal) to 1 (everything shared).
Pooling within a group de-noises s_g, but only along the shared coordinate and only after aligning the signs,
which positive-weight graph diffusion cannot do.  Gate recovery: AUROC of the learned edge weights for
same-group vs cross-group pairs.
"""
import os, sys, json, time, math, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Split, train_eval, Store, ROOT
from sheaf_models import build_ours

T, C, G = 12000, 32, 4
L, H = 96, 24


def make(rho, seed):
    """Group latent s_g (AR(1), phi = 0.95, unpredictable innovations) is observed by each channel with its own
    sign and delay:  x_i(t) = sqrt(rho) * lam_i * s_g(t - tau_i) + sqrt(1 - rho) * p_i(t) + 0.5 * eps_i(t).
    tau_i in {0, 4, ..., 28}: leading channels reveal innovations that lagging channels show later, so pooling
    helps only after aligning sign and lag per channel.  Private dynamics p_i (quasi-periodic AR(2) + AR(1)) are
    exchangeable across channels, so channel identity alone carries no information."""
    rng = np.random.default_rng(1000 + seed)
    grp = np.repeat(np.arange(G), C // G)
    pad = 40
    s = np.zeros((T + pad, G))
    e = rng.standard_normal((T + pad, G)) * math.sqrt(1 - 0.95 ** 2)
    for t in range(1, T + pad): s[t] = 0.95 * s[t - 1] + e[t]
    lam = rng.uniform(0.6, 1.4, C) * np.where(np.arange(C) % 2 == 0, 1.0, -1.0)
    tau = np.tile(np.arange(0, 32, 4), G)
    sh = np.stack([s[pad - tau[i]:pad - tau[i] + T, grp[i]] for i in range(C)], 1)
    r, th = 0.95, 2 * np.pi / 24
    q = np.zeros((T, C)); eq = rng.standard_normal((T, C))
    a = np.zeros((T, C)); ea = rng.standard_normal((T, C))
    for t in range(2, T):
        q[t] = 2 * r * math.cos(th) * q[t - 1] - r * r * q[t - 2] + eq[t]
        a[t] = 0.8 * a[t - 1] + ea[t]
    p = q / q.std() + a / a.std(); p = p / p.std()
    x = math.sqrt(rho) * lam * sh / sh.std() + math.sqrt(1 - rho) * p + 0.5 * rng.standard_normal((T, C))
    return x.astype(np.float32), grp, lam


def splits(x):
    ntr, nte = int(T * 0.7), int(T * 0.2); nva = T - ntr - nte
    b1 = [0, ntr - L, T - nte - L]; b2 = [ntr, ntr + nva, T]
    mu, sd = x[:ntr].mean(0), x[:ntr].std(0)
    xn = torch.from_numpy((x - mu) / sd); m = torch.zeros(T, 4)
    return [Split(xn[b1[i]:b2[i]], m[b1[i]:b2[i]], b1[i], L, H, 1) for i in range(3)]


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(label, score))


RHOS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
MODELS = ["CI", "CI+ID", "Graph", "Attn", "SheafMix"]

def run_one(m, rho, seed, cfg=None):
    x, grp, lam = make(rho, seed); sp = splits(x)
    torch.manual_seed(seed)
    model = build_ours(m, L, H, C, **(cfg or {}))
    t0 = time.time()
    out, model = train_eval(model, sp, lr=1e-3, seed=seed, return_model=True, iters_per_epoch=250, max_epochs=6,
                            patience=2, val_windows=2000)
    out.pop("hist", None); out["wall"] = time.time() - t0
    # per-channel test MSE (channels differ in lag tau_i = 4 * (i mod 8))
    te = sp[2]; se = torch.zeros(C); n = 0
    model.eval()
    with torch.no_grad():
        for s0 in range(0, te.n, 256):
            b = te.batch(np.arange(s0, min(te.n, s0 + 256))); e = (model(b) - b["y"]) ** 2
            se += e.sum((0, 1)); n += e.shape[0] * e.shape[1]
    out["mse_ch"] = (se / n).numpy().round(5).tolist()
    same = (grp[:, None] == grp[None, :])[~np.eye(C, dtype=bool)]
    if m in ("SheafMix", "Graph"):
        with torch.no_grad():
            W = model.mixers[0].weights().numpy()
        Wm = W.mean(-1) if W.ndim == 3 else W
        out["auroc"] = auroc(Wm[~np.eye(C, dtype=bool)], same)
        out["W0"] = Wm.round(4).tolist()
        if m == "SheafMix":
            V = model.mixers[0].bases().detach().numpy()
            out["V_sim"] = np.einsum("ikd,jkd->ij", V, V).round(4).tolist()
    out["grp"] = grp.tolist(); out["lam"] = lam.round(4).tolist()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name", nargs="?", default="main"); ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    st = Store(os.path.join(ROOT, "results_fullval", "synthetic.json"))
    exps = [(r, s, m) for s in range(3) for r in RHOS for m in MODELS]
    exps = exps[a.part::a.nparts]
    for rho, seed, m in exps:
        k = f"{m}|rho{rho}|s{seed}"
        if not st.start(k, a.name): continue
        x, grp, lam = make(rho, seed); sp = splits(x)
        torch.manual_seed(seed)
        model = build_ours(m, L, H, C)
        t0 = time.time()
        out, model = train_eval(model, sp, lr=1e-3, seed=seed, return_model=True, iters_per_epoch=200, max_epochs=8, patience=3)
        out.pop("hist", None); out["wall"] = time.time() - t0; out["status"] = "done"
        same = (grp[:, None] == grp[None, :])[~np.eye(C, dtype=bool)]
        if m in ("SheafMix", "Graph"):
            with torch.no_grad():
                W = model.mixers[0].weights().numpy()
            Wm = W.mean(-1) if W.ndim == 3 else W
            out["auroc"] = auroc(Wm[~np.eye(C, dtype=bool)], same)
            out["W0"] = Wm.round(4).tolist()
            if m == "SheafMix":  # sign alignment learned by the restriction maps (layer-1 frame agreement)
                V = model.mixers[0].bases().detach().numpy()
                out["V_sim"] = np.einsum("ikd,jkd->ij", V, V).round(4).tolist()
        out["grp"] = grp.tolist()
        st.put(k, out)
        print(k, f"mse={out['mse']:.4f}", out.get("auroc"), f"{out['wall']:.0f}s", flush=True)

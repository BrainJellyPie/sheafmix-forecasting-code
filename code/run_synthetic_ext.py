"""Extended synthetic benchmark: one factor of the base design changed at a time.

The base condition is the benchmark of the main study at rho = 0.75 (32 channels, four groups of eight, each channel
observing the AR(1) latent of its group with its own loading, sign and lag, plus exchangeable private dynamics and
observation noise of standard deviation 0.5).  The conditions below change one factor:

  groups2, groups8     two groups of 16 or eight groups of four channels
  unequal              four groups of 2, 6, 10 and 14 channels
  noise025/100/150     observation noise of standard deviation 0.25, 1.0 or 1.5
  nlobs                saturating observation tanh(kappa_i s), kappa_i drawn per channel
  nldyn                chaotic shared latent (x coordinate of a Lorenz system per group)
  multi                two shared latents per channel from two overlapping partitions, each with its own lag and sign
  hetero               channel-specific low-pass filtering of the shared latent and channel-specific private periods
  drift                channel-specific lags that drift over the whole series by between -8 and +8 steps
  switch               group memberships that alternate between two partitions every 1,000 steps
  shift                group memberships that change once, between the training and the test period
"""
import math, time
import numpy as np, torch
from common import train_eval
from sheaf_models import build_ours
from run_synthetic import T, C, L, H, splits, auroc

CONDS = ["base", "groups2", "groups8", "unequal", "noise025", "noise100", "noise150", "nlobs", "nldyn", "multi",
         "hetero", "drift", "switch", "shift"]
MODELS = ["CI", "Graph", "Attn", "SheafMix", "Sheaf-dyn"]
RHO = 0.75


def _lorenz(n, rng, dt=0.02, sub=2):
    s = np.array([1.0, 1.0, 1.0]) + rng.standard_normal(3)
    def f(v):
        return np.array([10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]])
    for _ in range(2000):                                                   # burn-in onto the attractor
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3); s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out = np.empty(n)
    for t in range(n):
        for _ in range(sub):
            k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3); s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[t] = s[0]
    return (out - out.mean()) / out.std()


def _partition(sizes):
    return np.concatenate([np.full(n, g) for g, n in enumerate(sizes)])


def _lags(grp):
    """Lag of every channel from its position within its group, spread over {0, 4, ..., 28}."""
    tau = np.zeros(len(grp), int)
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]; n = len(idx)
        tau[idx] = 0 if n == 1 else 4 * np.round(7 * np.arange(n) / (n - 1)).astype(int)
    return tau


def make_ext(cond, seed):
    """Returns x (T, C), the group labels used for gate recovery (a (C, C) boolean matrix of related pairs) and the
    loadings.  For cond == 'base' the series equals that of the main study at rho = 0.75."""
    rng = np.random.default_rng(1000 + seed)
    sizes = {"groups2": [16, 16], "groups8": [4] * 8, "unequal": [2, 6, 10, 14]}.get(cond, [8] * 4)
    G = len(sizes); grp = _partition(sizes)
    sigma = {"noise025": 0.25, "noise100": 1.0, "noise150": 1.5}.get(cond, 0.5)
    pad = 48 if cond == "drift" else 40
    s = np.zeros((T + pad, G))
    e = rng.standard_normal((T + pad, G)) * math.sqrt(1 - 0.95 ** 2)
    for t in range(1, T + pad): s[t] = 0.95 * s[t - 1] + e[t]
    lam = rng.uniform(0.6, 1.4, C) * np.where(np.arange(C) % 2 == 0, 1.0, -1.0)
    tau = _lags(grp)
    if cond == "nldyn":
        rl = np.random.default_rng(7000 + seed)
        s = np.stack([_lorenz(T + pad, rl) for _ in range(G)], 1)
    related = grp[:, None] == grp[None, :]

    def observe(lat, part, lags, t_idx=None):
        """lat[(t - lag_i), part_i] for every channel, optionally with time-varying lags."""
        if t_idx is None:
            return np.stack([lat[pad - lags[i]:pad - lags[i] + T, part[i]] for i in range(C)], 1)
        return np.stack([lat[pad + t_idx - lags[:, i], part[i]] for i in range(C)], 1)

    if cond == "drift":
        # every channel drifts by its own amount between -8 and +8 steps over the series, so that the relative lags
        # and the order in which the channels of a group observe the shared latent change over time
        dr = np.random.default_rng(8000 + seed).uniform(-8.0, 8.0, C)
        t = np.arange(T)
        lags_t = tau[None, :] + 8 + np.round(dr[None, :] * t[:, None] / T).astype(int)   # (T, C), within [0, 44]
        sh = observe(s, grp, lags_t, t)
    elif cond in ("switch", "shift"):
        rp = np.random.default_rng(9000 + seed)
        grpB = grp[rp.permutation(C)]                                        # second partition, same group sizes
        tauB = _lags(grpB)
        shA = observe(s, grp, tau); shB = observe(s, grpB, tauB)
        if cond == "switch":
            regimeB = (np.arange(T) // 1000) % 2 == 1
            related = related | (grpB[:, None] == grpB[None, :])
        else:
            regimeB = np.arange(T) >= T - int(T * 0.2)                       # test period only
        sh = np.where(regimeB[:, None], shB, shA)
    else:
        sh = observe(s, grp, tau)
    if cond == "nlobs":
        kap = np.random.default_rng(8000 + seed).uniform(0.5, 2.5, C)
        sh = np.tanh(kap * sh / sh.std())
    if cond == "hetero":
        rh = np.random.default_rng(6000 + seed)
        beta = rh.uniform(0.0, 0.8, C); y = np.zeros_like(sh)
        for t in range(T):
            y[t] = beta * (y[t - 1] if t else sh[0]) + (1 - beta) * sh[t]
        sh = y
    if cond == "multi":
        rm = np.random.default_rng(6500 + seed)
        part2 = np.arange(C) % 4
        s2 = np.zeros((T + pad, 4)); e2 = rm.standard_normal((T + pad, 4)) * math.sqrt(1 - 0.95 ** 2)
        for t in range(1, T + pad): s2[t] = 0.95 * s2[t - 1] + e2[t]
        mu = rm.uniform(0.6, 1.4, C) * rm.choice([-1.0, 1.0], C)
        ups = 4 * rm.integers(0, 8, C)
        sh2 = observe(s2, part2, ups)
        sh = (lam * sh / sh.std() + mu * sh2 / sh2.std()) / math.sqrt(2)
        lam_eff = np.ones(C)
        related = related | (part2[:, None] == part2[None, :])
    else:
        lam_eff = lam
    r, th = 0.95, 2 * np.pi / 24
    q = np.zeros((T, C)); eq = rng.standard_normal((T, C))
    a = np.zeros((T, C)); ea = rng.standard_normal((T, C))
    if cond == "hetero":
        per = np.random.default_rng(6100 + seed).uniform(12, 48, C); thv = 2 * np.pi / per
        phi = np.random.default_rng(6200 + seed).uniform(0.5, 0.95, C)
        for t in range(2, T):
            q[t] = 2 * r * np.cos(thv) * q[t - 1] - r * r * q[t - 2] + eq[t]
            a[t] = phi * a[t - 1] + ea[t]
    else:
        for t in range(2, T):
            q[t] = 2 * r * math.cos(th) * q[t - 1] - r * r * q[t - 2] + eq[t]
            a[t] = 0.8 * a[t - 1] + ea[t]
    p = q / q.std() + a / a.std(); p = p / p.std()
    x = math.sqrt(RHO) * lam_eff * sh / sh.std() + math.sqrt(1 - RHO) * p + sigma * rng.standard_normal((T, C))
    return x.astype(np.float32), related, lam


def run_one_ext(m, cond, seed, cfg):
    x, related, lam = make_ext(cond, seed); sp = splits(x)
    torch.manual_seed(seed)
    model = build_ours("SheafMix" if m.startswith("Sheaf-") else m, L, H, C, **(cfg or {}))
    t0 = time.time()
    out, model = train_eval(model, sp, lr=1e-3, seed=seed, return_model=True, iters_per_epoch=250, max_epochs=6,
                            patience=2, val_windows=2000)
    out.pop("hist", None); out["wall"] = time.time() - t0
    te = sp[2]; se = torch.zeros(C); n = 0
    model.eval()
    mx = model.mixers[0]
    dynW = []
    if m in ("Sheaf-dyn", "Sheaf-dynal"): mx.keep_last = True
    with torch.no_grad():
        for s0 in range(0, te.n, 128):
            b = te.batch(np.arange(s0, min(te.n, s0 + 128))); e = (model(b) - b["y"]) ** 2
            se += e.sum((0, 1)); n += e.shape[0] * e.shape[1]
            if m in ("Sheaf-dyn", "Sheaf-dynal"): dynW.append(mx._last_W.mean(0))
    mx.keep_last = False
    out["mse_ch"] = (se / n).numpy().round(5).tolist()
    off = ~np.eye(C, dtype=bool)
    if m in ("SheafMix", "Graph", "Sheaf-dyn", "Sheaf-dynal", "Sheaf-sharedV", "Sheaf-gsigned", "Sheaf-scalar"):
        with torch.no_grad():
            W = torch.stack(dynW).mean(0).numpy() if m in ("Sheaf-dyn", "Sheaf-dynal") else mx.weights().numpy()
        Wm = W.mean(-1) if W.ndim == 3 else W
        Wm = np.abs(Wm)          # signed weights: strength of the coupling
        out["auroc"] = auroc(Wm[off], related[off])
        out["W0"] = Wm.round(4).tolist()
    out["related"] = related.astype(int).tolist()
    return out

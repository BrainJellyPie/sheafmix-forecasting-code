"""Shared data pipeline and training loop for the SheafMix LTSF study.

Protocol (identical for every model):
  * standard chronological splits (ETT: 12/4/4 months; others 7:1:2), z-score with train statistics
  * lookback L = 96, horizons H in {96, 192, 336, 720}
  * all test windows are evaluated (no drop_last), metrics in normalised space (MSE / MAE)
  * Adam, batch 32, at most `max_epochs` epochs of at most `iters_per_epoch` random mini-batches,
    lr kept for 3 epochs then halved every epoch, early stopping on validation MSE (patience set by the runner)
"""
import os, json, time, math, fcntl
import numpy as np, pandas as pd, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SHEAF_DATA", os.path.join(ROOT, "data"))
CACHE_DIR = os.environ.get("SHEAF_CACHE", DATA_DIR)

DATASETS = {
    # name: (file, split kind, cycle length used by CycleNet/TQNet)
    "ETTh1": ("ETTh1.csv", "etth", 24), "ETTh2": ("ETTh2.csv", "etth", 24),
    "ETTm1": ("ETTm1.csv", "ettm", 96), "ETTm2": ("ETTm2.csv", "ettm", 96),
    "Weather": ("weather.csv", "custom", 144), "Exchange": ("exchange_rate.csv", "custom", 7),
    "ECL": ("electricity.csv", "custom", 168), "Traffic": ("traffic.csv", "custom", 168),
    "Solar": ("solar_AL.txt", "custom", 144),
    # PEMS traffic flow (5-minute, first feature), 6:2:2 split as in the Time-Series-Library PEMS loader
    "PEMS03": ("pems/PEMS03.npz", "pems", 288), "PEMS04": ("pems/PEMS04.npz", "pems", 288),
    "PEMS07": ("pems/PEMS07.npz", "pems", 288), "PEMS08": ("pems/PEMS08.npz", "pems", 288),
}


def _time_features(dates):
    """TSLib timeF encoding for freq='h' (hour, weekday, day-of-month, day-of-year), scaled to [-0.5, 0.5]."""
    d = pd.DatetimeIndex(dates)
    return np.stack([d.hour / 23.0 - 0.5, d.dayofweek / 6.0 - 0.5, (d.day - 1) / 30.0 - 0.5,
                     (d.dayofyear - 1) / 365.0 - 0.5], 1).astype(np.float32)


def _raw(name):
    cache = os.path.join(CACHE_DIR, f"{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache); return z["x"], z["m"]
    f = DATASETS[name][0]
    if f.endswith(".npz"):
        x = np.load(os.path.join(DATA_DIR, f))["data"][:, :, 0].astype(np.float32)
        x = pd.DataFrame(x).ffill().bfill().to_numpy(np.float32)
        m = np.zeros((len(x), 4), np.float32)
    elif f.endswith(".txt"):
        x = np.loadtxt(os.path.join(DATA_DIR, f), delimiter=",").astype(np.float32)
        m = np.zeros((len(x), 4), np.float32)  # Solar has no timestamps (TSLib uses zero marks)
    else:
        df = pd.read_csv(os.path.join(DATA_DIR, f))
        x = df[df.columns[1:]].to_numpy(np.float32); m = _time_features(df["date"].values)
    os.makedirs(CACHE_DIR, exist_ok=True); np.savez(cache, x=x, m=m)
    return x, m


def borders(name, n, L):
    kind = DATASETS[name][1]
    if kind == "etth":
        b1 = [0, 12 * 30 * 24 - L, 12 * 30 * 24 + 4 * 30 * 24 - L]
        b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    elif kind == "ettm":
        b1 = [0, 12 * 30 * 24 * 4 - L, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - L]
        b2 = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    elif kind == "pems":
        a, b = int(0.6 * n), int(0.8 * n)
        b1 = [0, a, b]; b2 = [a, b, n]
    else:
        ntr, nte = int(n * 0.7), int(n * 0.2); nva = n - ntr - nte
        b1 = [0, ntr - L, n - nte - L]; b2 = [ntr, ntr + nva, n]
    return b1, b2


class Split:
    """One split held as contiguous tensors; windows are gathered by index arithmetic."""
    def __init__(self, x, m, start, L, H, cycle):
        self.x, self.m, self.start, self.L, self.H, self.cycle = x, m, start, L, H, cycle
        self.n = len(x) - L - H + 1
        self.aL, self.aH = torch.arange(L), torch.arange(H)
        self.alab = torch.arange(L - 48, L + H)  # label_len = 48 (TSLib default)

    def batch(self, idx):
        idx = torch.as_tensor(idx)
        ix, iy = idx[:, None] + self.aL, idx[:, None] + self.L + self.aH
        il = idx[:, None] + self.alab
        return dict(x=self.x[ix], y=self.x[iy], xm=self.m[ix], ym=self.m[il], ylab=self.x[il],
                    cyc=(idx + self.start) % self.cycle, abs=idx + self.start)


def load(name, L=96, H=96, channels=None):
    x, m = _raw(name)
    if channels is not None:
        x = x[:, channels]
    b1, b2 = borders(name, len(x), L)
    mu = x[b1[0]:b2[0]].mean(0); sd = x[b1[0]:b2[0]].std(0); sd[sd < 1e-8] = 1.0
    xn = torch.from_numpy(((x - mu) / sd).astype(np.float32)); mt = torch.from_numpy(m)
    cyc = DATASETS[name][2]
    return [Split(xn[b1[i]:b2[i]], mt[b1[i]:b2[i]], b1[i], L, H, cyc) for i in range(3)]


@torch.no_grad()
def evaluate(model, split, bs=128, max_windows=None):
    model.eval()
    n = split.n if max_windows is None else min(split.n, max_windows)
    idx_all = np.arange(split.n) if n == split.n else np.linspace(0, split.n - 1, n).astype(int)
    se = ae = 0.0; cnt = 0
    for s in range(0, n, bs):
        b = split.batch(idx_all[s:s + bs]); p = model(b)
        d = (p - b["y"]).double(); se += (d ** 2).sum().item(); ae += d.abs().sum().item(); cnt += d.numel()
    model.train()
    return se / cnt, ae / cnt


def train_eval(model, splits, lr=1e-3, bs=32, max_epochs=10, iters_per_epoch=300, patience=3, seed=0,
               eval_bs=128, val_windows=None, log=None, reg_fn=None, return_model=False, eval_test=True):
    tr, va, te = splits
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best, bad, best_state, hist = float("inf"), 0, None, []
    t0 = time.time(); steps = 0
    for ep in range(max_epochs):
        perm = rng.permutation(tr.n)
        nit = min(iters_per_epoch, tr.n // bs)
        ep_loss = 0.0
        for it in range(nit):
            b = tr.batch(perm[it * bs:(it + 1) * bs])
            p = model(b)
            loss = F.mse_loss(p, b["y"])
            if reg_fn is not None:
                loss = loss + reg_fn()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); steps += 1
            ep_loss += loss.item()
            if not math.isfinite(ep_loss):
                break
        if not math.isfinite(ep_loss):
            hist.append(dict(ep=ep, train=float("nan"), val=float("nan"))); break
        v = evaluate(model, va, eval_bs, val_windows)[0]
        hist.append(dict(ep=ep, train=ep_loss / max(nit, 1), val=v, t=time.time() - t0))
        if log: log(f"  ep{ep} train={ep_loss / max(nit, 1):.4f} val={v:.4f} t={time.time() - t0:.0f}s")
        if v < best - 1e-7:
            best, bad = v, 0; best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
        if ep >= 2:
            for g in opt.param_groups: g["lr"] *= 0.5
    train_time = time.time() - t0
    if best_state is None:
        out = dict(val=float("nan"), mse=float("nan"), mae=float("nan"), train_time=train_time, steps=steps, hist=hist)
        return (out, model) if return_model else out
    model.load_state_dict(best_state)
    t1 = time.time()
    mse, mae = evaluate(model, te, eval_bs) if eval_test else (float("nan"), float("nan"))
    out = dict(val=best, mse=mse, mae=mae, train_time=train_time, test_time=time.time() - t1, steps=steps,
               epochs=len(hist), hist=hist, n_params=sum(p.numel() for p in model.parameters()))
    return (out, model) if return_model else out


# ------------------------------------------------------------------ simple file-locked JSON store
class Store:
    def __init__(self, path):
        self.path = path; os.makedirs(os.path.dirname(path), exist_ok=True)

    def _locked(self, fn):
        with open(self.path + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                d = json.load(open(self.path)) if os.path.exists(self.path) else {}
                r = fn(d)
                if r is not None:
                    tmp = self.path + ".tmp"; json.dump(r, open(tmp, "w")); os.replace(tmp, self.path)
                return d
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def get(self):
        return self._locked(lambda d: None)

    def put(self, key, val):
        def f(d): d[key] = val; return d
        self._locked(f)

    def start(self, key, name):
        """Mark an experiment as started; returns False if another process has already started it."""
        got = {}
        def f(d):
            if key in d: got["v"] = False; return None
            d[key] = {"status": "running", "process": name, "t": time.time()}; got["v"] = True; return d
        self._locked(f)
        return got["v"]

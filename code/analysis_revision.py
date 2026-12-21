"""Aggregation of the revision experiments: repeated runs and significance, spatial-temporal graph models, LIFT,
gate variants, the extended synthetic benchmark, and the regime analysis of per-window errors.

All numbers are computed from $SHEAF_RES/<group>.json and $SHEAF_RES/perwin/*.npz.
"""
import os, json, math
import numpy as np, pandas as pd
from common import _raw, borders, DATASETS

RES = os.environ.get("SHEAF_RES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_fullval"))
PW = os.path.join(RES, "perwin")
ALL8 = ["Weather", "Solar", "PEMS08", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]
HS = {ds: ([12, 24, 48, 96] if ds.startswith("PEMS") else [96, 192, 336, 720]) for ds in ALL8}
NO_REVIN = ("Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")
DAY = {"Weather": 144, "Solar": 144, "ECL": 24, "Traffic": 24, "PEMS03": 288, "PEMS04": 288, "PEMS07": 288, "PEMS08": 288}
PEMS_START = {"PEMS03": "2018-09-01", "PEMS04": "2018-01-01", "PEMS07": "2017-05-01", "PEMS08": "2016-07-01"}


def store(g):
    f = os.path.join(RES, f"{g}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def _key(m, ds, H, s, lr, tag=None):
    k = f"{m}|{ds}|{H}|s{s}|lr{lr}|L96"
    return k + (f"|{tag}" if tag else "")


def chosen(res, m, ds, H0):
    """Key suffix (lr, tag) of the configuration chosen on seed 0 at the first horizon (lowest validation MSE)."""
    c = [(k, v) for k, v in res.items() if k.startswith(f"{m}|{ds}|{H0}|s0|lr") and v.get("status") == "done"
         and not k.split("|")[4].endswith("auto")]
    if not c:
        return None
    k, v = min(c, key=lambda kv: kv[1]["val"] if kv[1]["val"] == kv[1]["val"] else 1e9)
    return k


def runs(res, m, ds, H, seeds=(0, 1, 2)):
    """Finished runs of a model on (ds, H) for the given seeds, using the configuration chosen at the first horizon."""
    H0 = HS[ds][0]
    ck = chosen(res, m, ds, H0)
    if ck is None:
        return {}
    out = {}
    for s in seeds:
        if H == H0 and s == 0:
            k = ck
        else:
            k = _key(m, ds, H, s, "auto")
        v = res.get(k)
        if v is not None and v.get("status") == "done":
            out[s] = (k, v)
    return out


def perwin(key):
    f = os.path.join(PW, key.replace("|", "__") + ".npz")
    return np.load(f) if os.path.exists(f) else None


# ------------------------------------------------------------------------------------------------ significance
def nw_var(d, h):
    """Newey-West (Bartlett) long-run variance of the mean of d with bandwidth h."""
    d = d - d.mean(); n = len(d)
    v = d @ d / n
    for k in range(1, min(h, n - 1) + 1):
        v += 2 * (1 - k / (h + 1)) * (d[k:] @ d[:-k] / n)
    return v / n


def dm_test(l1, l2, h):
    """Diebold-Mariano statistic for per-window losses l1, l2 with the one-sided normal p-value P(Z <= z)."""
    from scipy.stats import norm
    d = l1 - l2
    v = nw_var(d, h)
    z = d.mean() / math.sqrt(max(v, 1e-30))
    return z, norm.cdf(z)


_FIXEDB = {}


def fixedb_null(b, reps=20000, N=2000, seed=0):
    """Null distribution of the studentized mean under fixed-b asymptotics (Kiefer and Vogelsang, 2005) for the
    Bartlett kernel with bandwidth ratio b, simulated from Gaussian white noise on a grid of N points."""
    key = round(b, 4)
    if key in _FIXEDB:
        return _FIXEDB[key]
    rng = np.random.default_rng(seed); M = max(1, int(round(b * N))); out = []
    w = 1 - np.arange(1, M) / M
    for _ in range(reps // 2000):
        X = rng.standard_normal((2000, N)); mu = X.mean(1); Xc = X - mu[:, None]
        F = np.fft.rfft(Xc, 2 * N, axis=1); ac = np.fft.irfft(np.abs(F) ** 2, axis=1)[:, :M] / N
        lrv = ac[:, 0] + 2 * (ac[:, 1:M] * w).sum(1)
        out.append(np.sqrt(N) * mu / np.sqrt(np.maximum(lrv, 1e-30)))
    _FIXEDB[key] = np.sort(np.concatenate(out))
    return _FIXEDB[key]


def fixedb_p(z, n, h):
    """One-sided p-value P(T <= z) of the DM statistic with Bartlett bandwidth h under fixed-b asymptotics."""
    null = fixedb_null((h + 1) / n)
    return max(np.searchsorted(null, z, side="right"), 1) / (len(null) + 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def seeds_table(res):
    rows = []
    for ds in ALL8:
        for H in (HS[ds][0], HS[ds][-1]):
            for m in ["SheafMix"] + list(SEED_COMPETITORS):
                r = runs(res, m, ds, H)
                if not r:
                    continue
                mse = [v["mse"] for _, v in r.values()]; mae = [v["mae"] for _, v in r.values()]
                rows.append(dict(ds=ds, H=H, model=m, n=len(r), mse=np.mean(mse), mse_sd=np.std(mse, ddof=1) if len(r) > 1 else np.nan,
                                 mae=np.mean(mae), mae_sd=np.std(mae, ddof=1) if len(r) > 1 else np.nan))
    return pd.DataFrame(rows)


SEED_COMPETITORS = ("CI", "Graph", "CycleNet", "TSMixer", "SOFTS", "TQNet", "iTransformer")


def significance(res, models=SEED_COMPETITORS, nseeds=3, metric="mse"):
    """SheafMix against every model on every (ds, H) with all seeds finished: one-sided DM test on the seed-averaged
    per-window error (alternative: SheafMix lower), Holm correction over all comparisons of the metric; also whether
    SheafMix is lower in every seed and in how many of the nine pairings of seeds."""
    rows = []
    for ds in ALL8:
        for H in (HS[ds][0], HS[ds][-1]):
            rs = runs(res, "SheafMix", ds, H)
            if len(rs) < nseeds:
                continue
            ls = np.mean([perwin(k)[metric] for k, _ in rs.values()], 0)
            for m in models:
                rm = runs(res, m, ds, H)
                if len(rm) < nseeds:
                    continue
                lm = np.mean([perwin(k)[metric] for k, _ in rm.values()], 0)
                bw = max(H, DAY[ds])                            # bandwidth: horizon, and at least one day
                z, p = dm_test(ls, lm, bw)
                pb = fixedb_p(z, len(ls), bw)                   # one-sided fixed-b p-value (alternative: SheafMix lower)
                every = all(rs[s][1][metric] < rm[s][1][metric] for s in range(nseeds))
                gap = 1 - np.mean([v[metric] for _, v in rs.values()]) / np.mean([v[metric] for _, v in rm.values()])
                nwin = sum(rs[a][1][metric] < rm[c][1][metric] for a in range(nseeds) for c in range(nseeds))   # of 9 pairings
                rows.append(dict(ds=ds, H=H, model=m, rel_reduction=gap, dm_z=z, p_normal=p, p=pb, windows=len(ls),
                                 bandwidth=bw, lower_every_seed=every, pairs_lower=nwin))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].values)
        df["p_holm_normal"] = holm(df["p_normal"].values)
    return df


# ------------------------------------------------------------------------------------------------ simple tables
def single_table(res, models, dss):
    rows = []
    for ds in dss:
        for H in HS[ds]:
            for m in models:
                r = runs(res, m, ds, H, seeds=(0,))
                if not r:
                    k = _key(m, ds, H, 0, {"DCRNN": 0.01, "STGCN": 0.001, "GWNet": 0.001, "AGCRN": 0.003, "MTGNN": 0.001}.get(m, "x"))
                    v = res.get(k)
                    if v is None or v.get("status") != "done":
                        continue
                else:
                    k, v = r[0]
                rows.append(dict(ds=ds, H=H, model=m, mse=v["mse"], mae=v["mae"], steps=v.get("steps"), n_params=v.get("n_params")))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ regimes
def window_times(ds, H):
    """Timestamp of the first forecast step of every test window."""
    x, _ = _raw(ds)
    n = len(x); b1, b2 = borders(ds, n, 96)
    start = b1[2]; nwin = b2[2] - b1[2] - 96 - H + 1
    t_idx = start + np.arange(nwin) + 96
    if ds in PEMS_START:
        t0 = pd.Timestamp(PEMS_START[ds]); return t0 + pd.to_timedelta(t_idx * 5, unit="min")
    f = {"Traffic": "traffic.csv", "ECL": "electricity.csv", "Weather": "weather.csv"}[ds]
    dates = pd.to_datetime(pd.read_csv(os.path.join(os.environ["SHEAF_DATA"], f), usecols=["date"])["date"])
    return pd.DatetimeIndex(dates.values[t_idx])


DATED = ("Weather", "PEMS08", "PEMS04", "PEMS03", "PEMS07")    # recordings with known dates (the ECL and Traffic files
                                                              # carry substitute time stamps and are not split)


def regimes(ts, ds):
    from pandas.tseries.holiday import USFederalHolidayCalendar
    day = ts.normalize()
    out = {"daytime": (ts.hour >= 7) & (ts.hour < 19), "night": (ts.hour < 7) | (ts.hour >= 19)}
    if ds == "Weather":                  # a meteorological station: no calendar regimes of human activity
        return {k: np.asarray(v) for k, v in out.items()}
    out.update({"weekday": (ts.dayofweek < 5), "weekend": (ts.dayofweek >= 5)})
    if ds.startswith("PEMS") or ds == "Traffic":
        hol = USFederalHolidayCalendar().holidays(start=ts.min(), end=ts.max())
        out["holiday"] = np.isin(day, hol)
        out["weekday"] = out["weekday"] & ~out["holiday"]
    return {k: np.asarray(v) for k, v in out.items()}


def regime_table(res, dss=DATED, ref="CI"):
    rows = []
    for ds in dss:
        for H in (HS[ds][0], HS[ds][-1]):
            rs = runs(res, "SheafMix", ds, H); rc = runs(res, ref, ds, H)
            common = sorted(set(rs) & set(rc))
            if not common:
                continue
            ls = np.mean([perwin(rs[s][0])["mse"] for s in common], 0)
            lc = np.mean([perwin(rc[s][0])["mse"] for s in common], 0)
            ts = window_times(ds, H)
            assert len(ts) == len(ls), (ds, H, len(ts), len(ls))
            for name, msk in regimes(ts, ds).items():
                if msk.sum() == 0:
                    continue
                rows.append(dict(ds=ds, H=H, regime=name, windows=int(msk.sum()), seeds=len(common),
                                 reduction=1 - ls[msk].mean() / lc[msk].mean()))
    return pd.DataFrame(rows)


def window_corr_shift(ds, H, npairs=3000, ntrain=6000, seed=0, L=96, phases=24):
    """How far the channel correlations inside each test input window depart from those of the training period.

    For a fixed random sample of channel pairs, the Pearson correlation of the two input series is computed in every
    window. The reference is the mean of these window correlations over evenly spaced training windows at the same time
    of day (the day is split into `phases` parts by the position of the first forecast step in the daily cycle), and the shift
    of a test window is the mean absolute difference between its correlations and the reference over all sampled
    pairs. Returns one value per test window, aligned with the per-window errors."""
    x, _ = _raw(ds)
    n, C = x.shape; b1, b2 = borders(ds, n, L)
    rng = np.random.default_rng(seed)
    pairs = np.array([(i, j) for i in range(C) for j in range(i + 1, C)]) if C * (C - 1) // 2 <= npairs else None
    if pairs is None:
        i = rng.integers(0, C, 4 * npairs); j = rng.integers(0, C, 4 * npairs)
        p = np.unique(np.sort(np.stack([i, j], 1)[i != j], 1), axis=0)
        pairs = p[rng.permutation(len(p))[:npairs]]
    def corr(starts):
        out = np.empty((len(starts), len(pairs)), np.float32)
        for a in range(0, len(starts), 256):
            st = starts[a:a + 256]
            W = np.stack([x[s:s + L] for s in st]).astype(np.float64)            # (b, L, C)
            W = W - W.mean(1, keepdims=True); sd = np.sqrt((W ** 2).sum(1))       # (b, C)
            num = (W[:, :, pairs[:, 0]] * W[:, :, pairs[:, 1]]).sum(1)
            den = sd[:, pairs[:, 0]] * sd[:, pairs[:, 1]]
            out[a:a + 256] = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)
        return out
    phase = lambda st: ((np.asarray(st) + L) % DAY[ds]) * phases // DAY[ds]
    tr_starts = np.linspace(0, b2[0] - L, ntrain).astype(int)
    trc = corr(tr_starts); trp = phase(tr_starts)
    ref = np.stack([trc[trp == k].mean(0) if (trp == k).any() else trc.mean(0) for k in range(phases)])
    start = b1[2]; nwin = b2[2] - b1[2] - L - H + 1
    te_starts = start + np.arange(nwin)
    te = corr(te_starts)
    return np.abs(te - ref[phase(te_starts)]).mean(1)


def shift_table(res, dss=ALL8, ref="CI", nbins=4, cache=None):
    """MSE reduction of SheafMix over the reference model in the quartiles of the correlation shift of the test
    windows, at the first horizon."""
    rows = []
    for ds in dss:
        H = HS[ds][0]
        rs = runs(res, "SheafMix", ds, H); rc = runs(res, ref, ds, H)
        common = sorted(set(rs) & set(rc))
        if not common:
            continue
        ls = np.mean([perwin(rs[s][0])["mse"] for s in common], 0)
        lc = np.mean([perwin(rc[s][0])["mse"] for s in common], 0)
        f = os.path.join(cache, f"shift_tod_{ds}_{H}.npy") if cache else None
        if f and os.path.exists(f):
            sh = np.load(f)
        else:
            sh = window_corr_shift(ds, H)
            if f: np.save(f, sh)
        assert len(sh) == len(ls), (ds, len(sh), len(ls))
        q = np.quantile(sh, np.linspace(0, 1, nbins + 1))
        b = np.clip(np.searchsorted(q, sh, side="right") - 1, 0, nbins - 1)
        for k in range(nbins):
            m = b == k
            rows.append(dict(ds=ds, H=H, bin=k + 1, shift=float(sh[m].mean()), windows=int(m.sum()), seeds=len(common),
                             reduction=1 - ls[m].mean() / lc[m].mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ synthetic
def synthetic_table(res):
    import run_synthetic_ext as RSX
    rows = []
    for c in RSX.CONDS:
        for m in RSX.MODELS:
            rel, au = [], []
            for s in range(3):
                v = res.get(f"{m}|{c}|s{s}"); ci = res.get(f"CI|{c}|s{s}")
                if v is None or ci is None or v.get("status") != "done" or ci.get("status") != "done":
                    continue
                rel.append(v["mse"] / ci["mse"])
                if "auroc" in v: au.append(v["auroc"])
            if rel:
                rows.append(dict(cond=c, model=m, n=len(rel), rel=np.mean(rel), rel_sd=np.std(rel, ddof=1) if len(rel) > 1 else np.nan,
                                 auroc=np.mean(au) if au else np.nan))
    return pd.DataFrame(rows)

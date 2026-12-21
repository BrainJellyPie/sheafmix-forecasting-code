"""Lead-lag structure of strongly related channel pairs on the training part of each benchmark.

For every channel, the five partners with the largest absolute lag-0 correlation of the deseasonalized training series
are taken (the mean profile over the cycle length P of Table 2 is removed per channel, as the residual cycle component
of the backbone does).  For every such pair, the cross-correlation is computed for lags of up to one hour on the
5-minute PEMS benchmarks and up to twelve steps elsewhere; the lag with the largest absolute cross-correlation and
the sign of that correlation are recorded.
"""
import numpy as np
from common import _raw, borders, DATASETS


def lag_stats(ds, top=5, max_lag=None):
    x, _ = _raw(ds)
    b1, b2 = borders(ds, len(x), 96)
    tr = x[b1[0]:b2[0]].astype(np.float64)
    P = DATASETS[ds][2]
    ph = np.arange(len(tr)) % P
    prof = np.stack([tr[ph == p].mean(0) for p in range(P)])
    r = tr - prof[ph]
    sd = r.std(0); keep = sd > 1e-8
    r = (r[:, keep] - r[:, keep].mean(0)) / sd[keep]
    T, C = r.shape
    if max_lag is None:
        max_lag = 12
    R0 = (r.T @ r) / T
    np.fill_diagonal(R0, 0)
    nb = np.argsort(-np.abs(R0), axis=1)[:, :top]
    n = 1 << int(np.ceil(np.log2(2 * T)))
    F = np.fft.rfft(r, n=n, axis=0)
    lags, signs, peaks = [], [], []
    for i in range(C):
        cc = np.fft.irfft(F[:, [i]] * np.conj(F[:, nb[i]]), n=n, axis=0) / T     # cc[l] = mean r_i(t+l) r_j(t)
        cc = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]], 0)                # lags -max_lag..max_lag
        k = np.abs(cc).argmax(0)
        lags.append(k - max_lag); signs.append(np.sign(cc[k, np.arange(top)])); peaks.append(np.abs(cc[k, np.arange(top)]))
    lags = np.concatenate(lags); signs = np.concatenate(signs); peaks = np.concatenate(peaks)
    return dict(ds=ds, pairs=len(lags), share_nonzero=float((lags != 0).mean()), median_abs_lag=float(np.median(np.abs(lags))),
                share_negative=float((signs < 0).mean()), median_peak=float(np.median(peaks)),
                share_lag_ge2=float((np.abs(lags) >= 2).mean()), lags=lags, signs=signs)


def lag_stats_maxsel(ds, top=5, max_lag=12):
    """Same statistics, but the partners of every channel are those with the largest absolute cross-correlation at
    any lag up to max_lag, so that the selection does not favour pairs related without delay."""
    x, _ = _raw(ds)
    b1, b2 = borders(ds, len(x), 96)
    tr = x[b1[0]:b2[0]].astype(np.float64)
    P = DATASETS[ds][2]
    ph = np.arange(len(tr)) % P
    prof = np.stack([tr[ph == p].mean(0) for p in range(P)])
    r = tr - prof[ph]
    sd = r.std(0); keep = sd > 1e-8
    r = ((r[:, keep] - r[:, keep].mean(0)) / sd[keep]).astype(np.float32)
    T, C = r.shape
    best = np.zeros((C, C), np.float32); arg = np.zeros((C, C), np.int16); sgn = np.zeros((C, C), np.int8)
    for l in range(0, max_lag + 1):
        Rl = (r[l:].T @ r[:T - l]) / T            # Rl[i, j] = mean r_i(t + l) r_j(t): channel j leads channel i by l
        for M, lag in ((Rl, l), (Rl.T, -l)):
            if lag == 0 and M is not Rl:
                continue
            a = np.abs(M); upd = a > best
            best[upd] = a[upd]; arg[upd] = lag; sgn[upd] = np.sign(M[upd])
    np.fill_diagonal(best, -1)
    nb = np.argsort(-best, axis=1)[:, :top]
    rows = np.repeat(np.arange(C), top); cols = nb.ravel()
    lags = arg[rows, cols]; signs = sgn[rows, cols]; peaks = best[rows, cols]
    return dict(ds=ds, pairs=len(lags), share_nonzero=float((lags != 0).mean()), median_abs_lag=float(np.median(np.abs(lags))),
                share_negative=float((signs < 0).mean()), median_peak=float(np.median(peaks)),
                share_lag_ge2=float((np.abs(lags) >= 2).mean()), lags=lags, signs=signs)

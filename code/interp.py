"""Interpretability statistics of the learned sheaves (from saved artifacts of the main SheafMix runs).

For each dataset (H = 96, seed 0, selected lr):
  * coupling index  c_ir = alpha * deg_ir / (1 + deg_ir),  deg_ir = sum_j w_ijr  (0 = channel independent)
  * edge strength   s_ij = mean_r w_ijr  and sharing rank (participation ratio over coordinates)
  * agreement of s_ij with the empirical |Pearson correlation| of the training series (Spearman rho)
  * spectra of the shared filters V_i W_e versus the private filters (I - V_i^T V_i) W_e (layer 1)
Writes results_fullval/interp.json (small summaries) and results_fullval/interp_mats.npz (matrices for plots).
"""
import os, json, glob
import numpy as np
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load
from aggregate import main_table, _load, ROOT, RES, DS_ORDER

ART = os.path.join(RES, "artifacts")


def artifact_for(ds, H, main_sel):
    r = main_sel.get(("SheafMix", ds, H))
    if r is None:
        return None
    lr = r["lr"]
    cands = glob.glob(os.path.join(ART, f"SheafMix__{ds}__{H}__s0__lr{lr}__L96*.npz"))
    if not cands:
        cands = glob.glob(os.path.join(ART, f"SheafMix__{ds}__{H}__s0__lr*__L96*.npz"))
    return cands[0] if cands else None


def order(S):
    D = 1 - S / (S.max() + 1e-12); np.fill_diagonal(D, 0); D = (D + D.T) / 2
    return leaves_list(linkage(squareform(D, checks=False), "average"))


def analyse(ds, path):
    z = np.load(path)
    out, mats = {}, {}
    nl = len([k for k in z.files if k.startswith("W")])
    tr = load(ds, 96, 96)[0].x.numpy()
    C = tr.shape[1]
    corr = np.corrcoef(tr.T); corr = np.nan_to_num(corr)
    iu = np.triu_indices(C, 1)
    for l in range(nl):
        W = z[f"W{l}"].astype(np.float32); a = float(z[f"alpha{l}"])
        deg = W.sum(1)                                     # (C, k)
        c = a * deg / (1 + deg)
        s = W.mean(-1)
        pr = (W.sum(-1) ** 2) / ((W ** 2).sum(-1) + 1e-12)  # participation ratio over coordinates
        thr = np.quantile(s[iu], 0.9)
        strong = s[iu] >= thr
        out[f"layer{l}"] = dict(alpha=a, coupling_mean=float(c.mean()), coupling_node_mean=c.mean(1).tolist(),
                                coupling_coord_mean=c.mean(0).tolist(),
                                edge_mean=float(s[iu].mean()), edge_q=np.quantile(s[iu], [0.5, 0.9, 0.99]).tolist(),
                                rank_strong=np.percentile(pr[iu][strong], [10, 25, 50, 75, 90]).tolist(),
                                rank_strong_all=pr[iu][strong].round(3).tolist()[:4000],
                                spearman_abs_corr=float(spearmanr(s[iu], np.abs(corr[iu])).correlation))
        mats[f"{ds}_s{l}"] = s.astype(np.float32)
    o = order(mats[f"{ds}_s0"] + mats[f"{ds}_s{nl - 1}"])
    mats[f"{ds}_order"] = o
    mats[f"{ds}_abscorr"] = np.abs(corr).astype(np.float32)
    # spectra of shared vs private filters (layer 1)
    We = z["emb_w"].astype(np.float64)                     # (d, L)
    V = z["V0"].astype(np.float64)                         # (C, k, d)
    W0 = z["W0"].astype(np.float32); a0 = float(z["alpha0"]); c0 = a0 * W0.sum(1) / (1 + W0.sum(1))  # (C, k)
    Lw = We.shape[1]; F = np.fft.rfft(np.eye(Lw), axis=0)  # (L/2+1, L)
    sh = np.zeros(F.shape[0]); pv = np.zeros(F.shape[0])
    for i in range(V.shape[0]):
        hs = V[i] @ We                                     # (k, L) shared filters
        Ph = (np.eye(We.shape[0]) - V[i].T @ V[i]) @ We    # (d, L) private filters
        Es = np.abs(hs @ F.T) ** 2                         # (k, nf)
        sh += (c0[i][:, None] * Es).sum(0)
        pv += (np.abs(Ph @ F.T) ** 2).sum(0)
    out["spectrum_freq_cycles_per_window"] = list(range(F.shape[0]))
    out["spectrum_shared"] = (sh / sh.sum()).tolist(); out["spectrum_private"] = (pv / pv.sum()).tolist()
    out["C"] = C
    return out, mats


if __name__ == "__main__":
    sel = main_table(_load("main"))
    res, allm = {}, {}
    for ds in DS_ORDER:
        p = artifact_for(ds, 96, sel)
        if p is None:
            continue
        o, m = analyse(ds, p); res[ds] = o; allm.update(m)
        # coupling index for every horizon
        res[ds]["coupling_by_H"] = {}
        for H in (96, 192, 336, 720):
            q = artifact_for(ds, H, sel)
            if q:
                z = np.load(q); W = z["W0"].astype(np.float32); a = float(z["alpha0"])
                res[ds]["coupling_by_H"][H] = float((a * W.sum(1) / (1 + W.sum(1))).mean())
        print(ds, "coupling", round(o["layer0"]["coupling_mean"], 4), "spearman", round(o["layer0"]["spearman_abs_corr"], 3))
    json.dump(res, open(os.path.join(RES, "interp.json"), "w"))
    np.savez_compressed(os.path.join(RES, "interp_mats.npz"), **allm)

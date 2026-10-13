"""Interpretability statistics for the high-dimensional benchmark (learned sheaves of the selected SheafMix runs)."""
import os, json, numpy as np
from interp import analyse, RES, ART
from aggregate_hd import _load, main_table, DS, HS

if __name__ == "__main__":
    sel = main_table(_load("hd"))
    res, allm = {}, {}
    for ds in DS:
        r = sel.get(("SheafMix", ds, HS[ds][0]))
        if r is None:
            continue
        path = os.path.join(ART, r["sel_key"].replace("|", "__") + ".npz")
        if not os.path.exists(path):
            print("missing artifact", path); continue
        o, m = analyse(ds, path); res[ds] = o; allm.update(m)
        res[ds]["coupling_by_H"] = {}
        for H in HS[ds]:
            q = path if H == HS[ds][0] else os.path.join(ART, f"SheafMix__{ds}__{H}__s0__lrauto__L96.npz")
            if os.path.exists(q):
                z = np.load(q); W = z["W0"].astype(np.float32); a = float(z["alpha0"])
                res[ds]["coupling_by_H"][H] = float((a * W.sum(1) / (1 + W.sum(1))).mean())
        print(ds, "coupling", round(o["layer0"]["coupling_mean"], 4), "spearman", round(o["layer0"]["spearman_abs_corr"], 3))
    json.dump(res, open(os.path.join(RES, "interp_hd.json"), "w"))
    np.savez_compressed(os.path.join(RES, "interp_hd_mats.npz"), **allm)

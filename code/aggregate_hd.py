"""Aggregate the high-dimensional benchmark into experiment_data_hd.npy and paper_tables_hd.txt.

Selection rule (identical for every model): at the first horizon of each dataset, the run with the lowest validation
MSE among the learning-rate grid (and, for SheafMix on Solar/PEMS, the RevIN on/off choice) is kept; later horizons
were trained with that choice.
"""
import os, json, numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_fullval")
DS = ["Weather", "Solar", "PEMS08", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]  # ordered by channel count
CH = {"Weather": 21, "Solar": 137, "PEMS08": 170, "PEMS04": 307, "ECL": 321, "PEMS03": 358, "Traffic": 862, "PEMS07": 883}
HS = {ds: ([12, 24, 48, 96] if ds.startswith("PEMS") else [96, 192, 336, 720]) for ds in DS}


def _load(g):
    p = os.path.join(RES, f"{g}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _done(r):
    return isinstance(r, dict) and r.get("status") == "done" and r.get("mse") == r.get("mse")


def parse(k):
    p = k.split("|")
    return dict(model=p[0], ds=p[1], H=int(p[2]), seed=int(p[3][1:]), lr=p[4][2:], L=int(p[5][1:]),
                tag="|".join(p[6:]) if len(p) > 6 else "")


def main_table(res):
    out, first = {}, {}
    for k, r in res.items():
        if not _done(r):
            continue
        p = parse(k)
        if p["ds"] not in HS or p["seed"] != 0 or p["L"] != 96 or p["tag"] not in ("", "rv0", "rv1"):
            continue
        if p["H"] == HS[p["ds"]][0]:
            first.setdefault((p["model"], p["ds"]), []).append((k, r))
        else:
            out[(p["model"], p["ds"], p["H"])] = r
    for (m, ds), rs in first.items():
        need = 4 if (m == "SheafMix" and (ds == "Solar" or ds.startswith("PEMS"))) else 2
        if len(rs) < need:
            continue
        k, r = min(rs, key=lambda kr: kr[1]["val"])
        out[(m, ds, HS[ds][0])] = dict(r, sel_key=k)
    return apply_seed_rule(out)


def stopped_at_first_check(r):
    """Best validation error at the first of fewer than six validation checks."""
    h = [x["val"] for x in r.get("hist", [])]
    return bool(h) and min(range(len(h)), key=h.__getitem__) == 0 and len(h) < 6


def apply_seed_rule(out):
    """Protocol rule: a run whose validation error is lowest at its first check is repeated with two further seeds
    (same learning rate and settings) and the mean of the three runs is reported."""
    extra = {**_load("hd_check"), **_load("hd_seedrule")}
    for (m, ds, H), r in list(out.items()):
        if not stopped_at_first_check(r):
            continue
        more = [v for k, v in extra.items() if k.startswith(f"{m}|{ds}|{H}|s") and not k.startswith(f"{m}|{ds}|{H}|s0|") and _done(v)]
        if len(more) < 2:
            print("WARNING: seed-rule results missing for", m, ds, H); continue
        runs = [r] + more[:2]
        out[(m, ds, H)] = dict(r, mse=float(np.mean([x["mse"] for x in runs])), mae=float(np.mean([x["mae"] for x in runs])),
                               mse_s0=r["mse"], mae_s0=r["mae"], n_runs=3)
    return out


def collect():
    hd = _load("hd")
    data = {"DS": DS, "CH": CH, "HS": HS}
    mt = main_table(hd)
    data["main"] = {k: {kk: v for kk, v in r.items() if kk != "hist"} for k, r in mt.items()}
    seeds = {}
    for k, r in _load("hd_seeds").items():
        if _done(r):
            p = parse(k); seeds[(p["model"], p["ds"], p["H"], p["seed"])] = r["mse"], r["mae"]
    for (m, ds, H), r in data["main"].items():
        if m in ("SheafMix", "CI", "Graph") and H == HS[ds][0]:
            seeds[(m, ds, H, 0)] = r.get("mse_s0", r["mse"]), r.get("mae_s0", r["mae"])
    data["seeds"] = seeds
    data["ablation"] = {(parse(k)["tag"], parse(k)["ds"], parse(k)["H"]): (r["mse"], r["mae"])
                        for k, r in _load("hd_ablation").items() if _done(r)}
    sens = {}
    for k, r in _load("hd_sens").items():
        if _done(r):
            p = parse(k); name, val = p["tag"].split("=")
            sens[(p["ds"], name, float(val), p["model"])] = r["mse"], r["mae"]
    data["sens"] = sens
    sc = {}
    for k, r in _load("hd_scale").items():
        if _done(r):
            p = parse(k); C = int(p["tag"].split("|")[0].split("=")[1]); sub = int(p["tag"].split("sub")[1])
            sc[(p["model"], C, sub)] = r["mse"], r["mae"]
    data["scale"] = sc
    data["synthetic"] = {k: r for k, r in _load("synthetic").items() if r.get("status") == "done"}
    data["efficiency"] = _load("efficiency_hd") or _load("efficiency")
    p = os.path.join(RES, "interp_hd.json")
    data["interp"] = json.load(open(p)) if os.path.exists(p) else {}
    data["revin_choice"] = {ds: (not data["main"][("SheafMix", ds, HS[ds][0])]["sel_key"].endswith("rv0"))
                            for ds in DS if ("SheafMix", ds, HS[ds][0]) in data["main"]}
    np.save(os.path.join(ROOT, "experiment_data_hd.npy"), data, allow_pickle=True)
    return data


def avg_h(main, m, ds, metric="mse"):
    v = [main[(m, ds, H)][metric] for H in HS[ds] if (m, ds, H) in main]
    return float(np.mean(v)) if len(v) == 4 else float("nan")


def write_tables(data):
    main = data["main"]; models = sorted({m for (m, _, _) in main})
    L = ["# SheafMix — high-dimensional benchmark (L = 96, MSE / MAE, normalised scale, test set, seed 0)", ""]
    for ds in DS:
        ms = [m for m in models if any((m, ds, H) in main for H in HS[ds])]
        if not ms:
            continue
        L.append(f"## {ds} (C = {CH[ds]})")
        L.append("model".ljust(14) + "".join(f"H={H}".rjust(16) for H in HS[ds]) + "avg".rjust(16))
        rows = []
        for m in ms:
            cells = [f"{main[(m, ds, H)]['mse']:.4f}/{main[(m, ds, H)]['mae']:.4f}" if (m, ds, H) in main else "-" for H in HS[ds]]
            a, b = avg_h(main, m, ds), avg_h(main, m, ds, "mae")
            rows.append((a if a == a else 9e9, m.ljust(14) + "".join(c.rjust(16) for c in cells) + f"{a:.4f}/{b:.4f}".rjust(16)))
        L += [r for _, r in sorted(rows)] + [""]
    L.append("## SheafMix vs each model on shared (dataset, horizon) settings: wins/ties/losses (MSE), Wilcoxon p")
    for m in models:
        if m == "SheafMix":
            continue
        a, b = [], []
        for (mm, ds, H), r in main.items():
            if mm == m and ("SheafMix", ds, H) in main:
                a.append(main[("SheafMix", ds, H)]["mse"]); b.append(r["mse"])
        if len(a) < 4:
            continue
        a, b = np.array(a), np.array(b); w = int((a < b * (1 - 1e-3)).sum()); l = int((a > b * (1 + 1e-3)).sum())
        try:
            pv = wilcoxon(a, b).pvalue
        except ValueError:
            pv = float("nan")
        L.append(f"{m:14s} {w:3d}/{len(a) - w - l:2d}/{l:3d}   mean rel. diff {np.mean((a - b) / b) * 100:+6.2f}%   p={pv:.2g}")
    L += ["", f"## RevIN choice of SheafMix (validation, first horizon): {data['revin_choice']}"]
    L += ["", "## Seeds (first horizon): test MSE mean +- std"]
    for ds in DS:
        row = []
        for m in ("SheafMix", "CI"):
            v = [data["seeds"][(m, ds, HS[ds][0], s)][0] for s in (0, 1, 2) if (m, ds, HS[ds][0], s) in data["seeds"]]
            if v: row.append(f"{m} {np.mean(v):.4f}+-{np.std(v):.4f} (n={len(v)})")
        if row: L.append(f"{ds:8s} " + "   ".join(row))
    L += ["", "## Component ablation: test MSE (change vs SheafMix)"]
    for (v, ds, H), (mse, mae) in sorted(data["ablation"].items()):
        ref = main.get(("SheafMix", ds, H))
        if ref: L.append(f"{v:16s} {ds:8s} H={H:<4d} mse={mse:.4f} ({(mse / ref['mse'] - 1) * 100:+.1f}%)")
    L += ["", "## Sensitivity: test MSE"]
    for k, (mse, mae) in sorted(data["sens"].items()):
        L.append(f"{k[0]:8s} {k[1]:7s}={k[2]:<7g} {k[3]:9s} mse={mse:.4f}")
    L += ["", "## ECL channel subsets (H = 96): test MSE"]
    for k, (mse, mae) in sorted(data["scale"].items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
        L.append(f"C={k[1]:<4d} subset {k[2]}  {k[0]:9s} mse={mse:.4f}")
    open(os.path.join(ROOT, "paper_tables_hd.txt"), "w").write("\n".join(L) + "\n")
    return L


if __name__ == "__main__":
    d = collect()
    print("\n".join(write_tables(d)[:120]))

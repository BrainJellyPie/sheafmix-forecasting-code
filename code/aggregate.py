"""Collect every results_fullval/*.json into experiment_data.npy and write paper_tables.txt."""
import os, json, glob, math
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_fullval")
HS = [96, 192, 336, 720]
DS_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Exchange", "Weather", "Solar", "ECL", "Traffic"]
CHANNELS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7, "Exchange": 8, "Weather": 21, "Solar": 137, "ECL": 321,
            "Traffic": 862}
LR_GRID = [3e-3, 1e-3]


def _load(g):
    p = os.path.join(RES, f"{g}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _done(r):
    return r.get("status") == "done" and r.get("mse") == r.get("mse")


def parse_key(k):
    parts = k.split("|")
    return dict(model=parts[0], ds=parts[1], H=int(parts[2]), seed=int(parts[3][1:]), lr=parts[4][2:],
                L=int(parts[5][1:]), tag="|".join(parts[6:]) if len(parts) > 6 else "")


def main_table(main):
    """(model, ds, H) -> record, using the validation-selected lr at H=96 (lr='auto' runs already use it)."""
    out = {}
    # H = 96: choose among the grid by validation MSE
    by = {}
    for k, r in main.items():
        if not _done(r):
            continue
        p = parse_key(k)
        if p["seed"] != 0 or p["L"] != 96:
            continue
        if p["H"] == 96:
            by.setdefault((p["model"], p["ds"]), []).append(r)
        else:
            out[(p["model"], p["ds"], p["H"])] = r
    for (m, ds), rs in by.items():
        if len(rs) < len(LR_GRID):
            continue
        out[(m, ds, 96)] = min(rs, key=lambda r: r["val"])
    return out


def collect():
    data = {}
    main = _load("main")
    data["main"] = {k: {kk: v for kk, v in r.items() if kk != "hist"} for k, r in main_table(main).items()}
    data["main_hist"] = {k: r.get("hist") for k, r in main_table(main).items()}
    seeds = {}
    for k, r in _load("seeds").items():
        if _done(r):
            p = parse_key(k); seeds[(p["model"], p["ds"], p["H"], p["seed"])] = r["mse"], r["mae"]
    for (m, ds, H), r in data["main"].items():
        if m in ("SheafMix", "CI", "Graph"):
            seeds[(m, ds, H, 0)] = r["mse"], r["mae"]
    data["seeds"] = seeds
    abl = {}
    for k, r in _load("ablation").items():
        if _done(r):
            p = parse_key(k); abl[(p["tag"], p["ds"], p["H"])] = r["mse"], r["mae"]
    data["ablation"] = abl
    sens = {}
    for k, r in _load("sens").items():
        if _done(r):
            p = parse_key(k); name, val = p["tag"].split("=")
            sens[(p["ds"], name, float(val), p["model"])] = r["mse"], r["mae"]
    data["sens"] = sens
    sc = {}
    for k, r in _load("scale").items():
        if _done(r):
            p = parse_key(k); C = int(p["tag"].split("|")[0].split("=")[1]); sub = int(p["tag"].split("sub")[1])
            sc[(p["model"], C, sub)] = r["mse"], r["mae"]
    data["scale"] = sc
    data["synthetic"] = {k: r for k, r in _load("synthetic").items() if r.get("status") == "done"}
    data["efficiency"] = _load("efficiency")
    data["design"] = {k: r.get("val") for k, r in _load("design").items() if r.get("status") == "done"}
    # SheafMix* : coupling switched on/off per dataset by validation MSE at H = 96 (w = 0 is exactly the CI model)
    sel, choice = {}, {}
    for ds in DS_ORDER:
        a, b = data["main"].get(("SheafMix", ds, 96)), data["main"].get(("CI", ds, 96))
        if a is None or b is None:
            continue
        pick = "SheafMix" if a["val"] <= b["val"] else "CI"; choice[ds] = pick
        for H in HS:
            if (pick, ds, H) in data["main"]:
                sel[("SheafMix*", ds, H)] = dict(data["main"][(pick, ds, H)], picked=pick)
    data["main_sel"] = sel; data["sel_choice"] = choice
    p = os.path.join(RES, "interp.json")
    data["interp"] = json.load(open(p)) if os.path.exists(p) else {}
    np.save(os.path.join(ROOT, "experiment_data.npy"), data, allow_pickle=True)
    return data


def avg_over_h(main, model, ds, metric="mse"):
    v = [main[(model, ds, H)][metric] for H in HS if (model, ds, H) in main]
    return float(np.mean(v)) if len(v) == len(HS) else float("nan")


def write_tables(data):
    main = data["main"]
    models = sorted({m for (m, _, _) in main})
    lines = ["# SheafMix — main benchmark (L = 96, MSE / MAE, normalised scale, test set, seed 0)", ""]
    for ds in DS_ORDER:
        ms = [m for m in models if any((m, ds, H) in main for H in HS)]
        if not ms:
            continue
        lines.append(f"## {ds} (C = {CHANNELS[ds]})")
        lines.append("model".ljust(14) + "".join(f"H={H}".rjust(16) for H in HS) + "avg".rjust(16))
        rows = []
        for m in ms:
            cells = []
            for H in HS:
                r = main.get((m, ds, H)); cells.append(f"{r['mse']:.4f}/{r['mae']:.4f}" if r else "—")
            a, b = avg_over_h(main, m, ds), avg_over_h(main, m, ds, "mae")
            rows.append((a if a == a else 9e9, m.ljust(14) + "".join(c.rjust(16) for c in cells) + f"{a:.4f}/{b:.4f}".rjust(16)))
        lines += [r for _, r in sorted(rows)] + [""]
    # pairwise wins of SheafMix
    lines.append("## SheafMix vs each model on shared (dataset, horizon) cells: wins/ties/losses (MSE), Wilcoxon p")
    for m in models:
        if m == "SheafMix":
            continue
        a, b = [], []
        for (mm, ds, H), r in main.items():
            if mm == m and ("SheafMix", ds, H) in main:
                a.append(main[("SheafMix", ds, H)]["mse"]); b.append(r["mse"])
        if len(a) < 4:
            continue
        a, b = np.array(a), np.array(b); w = int((a < b - 1e-6).sum()); l = int((a > b + 1e-6).sum())
        try:
            pv = wilcoxon(a, b).pvalue
        except ValueError:
            pv = float("nan")
        lines.append(f"{m:14s} {w:3d}/{len(a) - w - l:2d}/{l:3d}   mean rel. diff {np.mean((a - b) / b) * 100:+6.2f}%   p={pv:.2g}")
    lines += extra_tables(data)
    open(os.path.join(ROOT, "paper_tables.txt"), "w").write("\n".join(lines) + "\n")
    return lines


def extra_tables(data):
    L = ["", "## Seeds (H = 96): test MSE mean +- std over seeds {0,1,2}"]
    for ds in DS_ORDER:
        row = []
        for m in ("SheafMix", "CI"):
            v = [data["seeds"][(m, ds, 96, s)][0] for s in (0, 1, 2) if (m, ds, 96, s) in data["seeds"]]
            if v: row.append(f"{m} {np.mean(v):.4f}+-{np.std(v):.4f} (n={len(v)})")
        if row: L.append(f"{ds:9s} " + "   ".join(row))
    L += ["", "## Component ablation: test MSE (relative change vs SheafMix in %)"]
    abl = data["ablation"]; main = data["main"]
    for (v, ds, H), (mse, mae) in sorted(abl.items(), key=lambda x: (x[0][0], DS_ORDER.index(x[0][1]), x[0][2])):
        ref = main.get(("SheafMix", ds, H))
        if ref: L.append(f"{v:16s} {ds:8s} H={H:<4d} mse={mse:.4f} ({(mse / ref['mse'] - 1) * 100:+.1f}%)")
    L += ["", "## Sensitivity (H = 96): test MSE"]
    for k, (mse, mae) in sorted(data["sens"].items()):
        L.append(f"{k[0]:8s} {k[1]:7s}={k[2]:<7g} {k[3]:9s} mse={mse:.4f}")
    L += ["", "## ECL channel subsets (H = 96): test MSE"]
    for k, (mse, mae) in sorted(data["scale"].items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
        L.append(f"C={k[1]:<4d} subset {k[2]}  {k[0]:9s} mse={mse:.4f}")
    L += ["", "## Synthetic benchmark: test MSE (seed-wise)"]
    for k, r in sorted(data["synthetic"].items()):
        L.append(f"{k:40s} mse={r['mse']:.4f}" + (f" auroc={r['auroc']:.3f}" if "auroc" in r else ""))
    L += ["", "## Efficiency (B = 32, L = H = 96): train step seconds / peak MB"]
    for k, r in sorted(data["efficiency"].items(), key=lambda x: (int(x[0].split("C=")[1]), x[0])):
        L.append(f"{k:22s} " + (f"{r['step_s']:.4f}s {r['peak_mb']:.0f}MB" if r.get("status") == "ok" else r.get("status", "")))
    rcf = _load("rcf")
    if rcf:
        L += ["", "## Residual cycle component (H = 96, both lr): val / test MSE with and without the learned cycle"]
        m_ = _load("main")
        for k, r in sorted(rcf.items()):
            if r.get("status") != "done": continue
            b = m_.get(k.replace("|RCF", ""), {})
            L.append(f"{k:42s} with: val={r['val']:.4f} mse={r['mse']:.4f}   without: val={b.get('val', float('nan')):.4f} mse={b.get('mse', float('nan')):.4f}")
    return L


if __name__ == "__main__":
    d = collect()
    print("\n".join(write_tables(d)[:80]))

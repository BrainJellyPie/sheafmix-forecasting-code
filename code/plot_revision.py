"""Figures of the revision, drawn from the result files of run_revision.py and run_efficiency_rev.py.

usage: python plot_revision.py <out_dir> <fig> [...]     figs: synthetic, dynamic, cost
"""
import os, sys, json, glob as _glob, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHEAF, GRAPH, ATTN, CI, DYN, ASYM = "#6d28d9", "#e0761a", "#3b82f6", "#0f9d8f", "#c026d3", "#8b5cf6"
GREY = "#6B6B6B"
RES = os.environ.get("SHEAF_RES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_fullval"))

COND_LABEL = {"base": "base design", "groups2": "two groups of 16", "groups8": "eight groups of 4",
              "unequal": "groups of 2, 6, 10, 14", "noise025": "noise 0.25", "noise100": "noise 1.0",
              "noise150": "noise 1.5", "nlobs": "saturating observation", "nldyn": "chaotic shared latent",
              "multi": "two latents per channel", "hetero": "filtered, heterogeneous", "drift": "drifting lags",
              "switch": "alternating groups", "shift": "groups change at test"}
COND_GROUP = [("structure", ["base", "groups2", "groups8", "unequal"]), ("noise", ["noise025", "noise100", "noise150"]),
              ("shared signal", ["nlobs", "nldyn", "multi", "hetero"]), ("time-varying", ["drift", "switch", "shift"])]
MODEL_STYLE = {"SheafMix": (SHEAF, "o", "SheafMix"), "Sheaf-dyn": (DYN, "D", "input-dependent gates"),
               "Graph": (GRAPH, "s", "graph diffusion"), "Attn": (ATTN, "^", "attention mixing")}


def style():
    plt.rcParams.update({"font.family": "Inter", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out",
                         "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titleweight": "regular",
                         "axes.titlelocation": "left"})


def letter(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=SHEAF, ha="right", va="bottom")


def _panel_title(ax, letter_s, title):
    ax.set_title(title, loc="left", pad=6)
    ax.text(-0.01, 1.0, f"({letter_s})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=SHEAF,
            ha="right", va="bottom")


def synthetic(out):
    res = json.load(open(os.path.join(RES, "rv_syn.json")))
    rows = []
    for k, v in res.items():
        if v.get("status") != "done":
            continue
        m, c, s = k.split("|"); s = int(s[1:])
        ci = res.get(f"CI|{c}|s{s}")
        if ci is None or ci.get("status") != "done":
            continue
        rows.append(dict(model=m, cond=c, seed=s, rel=v["mse"] / ci["mse"], auroc=v.get("auroc", np.nan)))
    df = pd.DataFrame(rows)
    order = [c for _, cs in COND_GROUP for c in cs]
    ypos, y, ticks = {}, 0.0, []
    for gi, (g, cs) in enumerate(COND_GROUP):
        for c in cs:
            ypos[c] = y; y += 1.0
        y += 0.6
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.9), gridspec_kw=dict(width_ratios=[1.55, 1.0], wspace=0.08), sharey=True)
    off = {"SheafMix": -0.24, "Sheaf-dyn": -0.08, "Graph": 0.08, "Attn": 0.24}
    for m, (col, mk, lab) in MODEL_STYLE.items():
        d = df[df.model == m].groupby("cond")["rel"].agg(["mean", "std", "count"])
        d = d[d.index.isin(order)]
        ys = np.array([ypos[c] for c in d.index]) + off[m]
        a1.errorbar(d["mean"], ys, xerr=d["std"].fillna(0), fmt=mk, ms=4.2 if m == "SheafMix" else 3.4, color=col,
                    mfc=col if m in ("SheafMix", "Graph") else "white", mew=1.0, elinewidth=0.8, capsize=0, label=lab,
                    zorder=3 if m == "SheafMix" else 2)
    a1.axvline(1.0, color=CI, lw=1.0, zorder=1, label="CI backbone")
    a1.set_xlabel("test MSE relative to the CI backbone")
    a1.set_yticks([ypos[c] for c in order]); a1.set_yticklabels([COND_LABEL[c] for c in order])
    a1.invert_yaxis()
    _panel_title(a1, "a", "Forecast error under each condition")
    for m in ("SheafMix", "Sheaf-dyn", "Graph"):
        col, mk, lab = MODEL_STYLE[m]
        d = df[df.model == m].groupby("cond")["auroc"].mean()
        d = d[d.index.isin(order)].dropna()
        ys = np.array([ypos[c] for c in d.index]) + off[m]
        a2.plot(d.values, ys, mk, ms=4.2 if m == "SheafMix" else 3.4, color=col, mfc=col if m != "Sheaf-dyn" else "white",
                mew=1.0, ls="none", zorder=3 if m == "SheafMix" else 2)
    a2.axvline(0.5, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a2.text(0.52, ypos[order[0]] - 0.55, "chance", color=GREY, fontsize=7, ha="left", va="bottom")
    a2.set_xlim(0.0, 1.04); a2.set_xlabel("edge AUROC for related pairs")
    _panel_title(a2, "b", "Recovery of related channels")
    a2.tick_params(axis="y", length=0)
    for g, cs in COND_GROUP:
        a2.text(1.07, np.mean([ypos[c] for c in cs]), g, transform=a2.get_yaxis_transform(), fontsize=7, color=GREY,
                rotation=90, va="center", ha="left")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_synthetic_ext.{ext}"))
    plt.close(fig)
    return df




REG_STYLE = {"weekday": ("o", SHEAF, SHEAF), "weekend": ("o", SHEAF, "white"), "holiday": ("*", SHEAF, SHEAF),
             "daytime": ("^", ATTN, ATTN), "night": ("v", ATTN, "white")}
DS_SHADE = {"Weather": "#a78bfa", "Solar": "#8b5cf6", "ECL": "#6d28d9", "Traffic": "#3b0764",
            "PEMS08": "#93c5fd", "PEMS04": "#3b82f6", "PEMS03": "#1d4ed8", "PEMS07": "#172554"}
VAR_STYLE = [("Sheaf-dyn", DYN, "D", "input-dependent gates, whole embedding"), ("Sheaf-dynal", "#0f766e", "P", "input-dependent gates, shared coordinates"),
             ("Sheaf-asym", ASYM, "o", "directed gates"), ("Sheaf-topk", GREY, "s", "sparse gates")]


def variant_table(res, var):
    """MSE of every gate variant relative to SheafMix on the same setting, averaged over the seeds that both have."""
    import analysis_revision as AR
    rows = []
    keys = {}
    for kk, v in var.items():
        if v.get("status") != "done":
            continue
        m, ds, H, s = kk.split("|")[:4]
        keys.setdefault((m, ds, int(H)), {})[int(s[1:])] = v["mse"]
    for (m, ds, H), d in keys.items():
        r = AR.runs(res, "SheafMix", ds, H)
        common = sorted(set(d) & set(r))
        if not common:
            continue
        rows.append(dict(model=m, ds=ds, H=H, seeds=len(common),
                         rel=np.mean([d[s] for s in common]) / np.mean([r[s][1]["mse"] for s in common])))
    return pd.DataFrame(rows)


def dynamic_old(out, cache=None):
    import analysis_revision as AR
    res = AR.store("rv_seeds"); var = AR.store("rv_var")
    fig = plt.figure(figsize=(6.6, 4.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08], width_ratios=[1.2, 0.95, 1.05], hspace=0.62, wspace=0.5)
    # (a) gain over the CI backbone in each calendar regime and time of day, first horizon
    a = fig.add_subplot(gs[0, 0:2])
    order = ["Weather", "Solar", "PEMS08", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]
    rt = AR.regime_table(res, dss=[d for d in order if d in AR.DATED])
    rt = rt[rt.H == rt.ds.map(lambda d: AR.HS[d][0])]
    dss = [d for d in order if d in set(rt.ds)]
    regs = ["weekday", "weekend", "holiday", "daytime", "night"]
    for i, d in enumerate(dss):
        r = rt[rt.ds == d].set_index("regime")
        for j, g in enumerate(regs):
            if g not in r.index:
                continue
            mk, col, fc = REG_STYLE[g]
            a.plot(i + (j - 2) * 0.12, 100 * r.loc[g, "reduction"], mk, color=col, mfc=fc, mew=0.9,
                   ms=5.5 if mk == "*" else 4, ls="none", label=g if i == 0 or (g == "holiday" and d == "PEMS08") else None)
    a.axhline(0, color=CI, lw=0.9)
    a.set_xticks(range(len(dss))); a.set_xticklabels(dss)
    a.set_xlim(-0.5, len(dss) - 0.5)
    a.set_ylabel("MSE reduction vs CI (%)")
    h, l = a.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l): seen.setdefault(ll, hh)
    a.legend([seen[g] for g in regs if g in seen], [g for g in regs if g in seen], ncol=5, loc="lower left",
             bbox_to_anchor=(0.0, 1.0), fontsize=7, handletextpad=0.1, columnspacing=0.7, borderaxespad=0.6)
    _panel_title(a, "a", "")
    a.set_title("Gain in each regime", loc="left", pad=19)
    # (b) gain over the CI backbone by the shift of the channel correlations of the input window
    b = fig.add_subplot(gs[0, 2])
    st = AR.shift_table(res, dss=dss + (["Solar"] if "Solar" not in dss else []), cache=cache)
    ends = []
    for d in order:
        g = st[st.ds == d].sort_values("bin")
        if not len(g):
            continue
        b.plot(g["bin"], 100 * g["reduction"], "-o", color=DS_SHADE[d], ms=2.6, lw=1.1)
        ends.append((float(100 * g["reduction"].iloc[-1]), d))
    ends.sort()
    ymin, ymax = b.get_ylim(); gap = (ymax - ymin) * 0.075; last = -1e9
    for y, d in ends:
        yy = max(y, last + gap); last = yy
        b.text(4.15, yy, d, color=DS_SHADE[d], fontsize=6.3, va="center", ha="left")
    b.axhline(0, color=CI, lw=0.9)
    b.set_xticks([1, 2, 3, 4]); b.set_xticklabels(["1", "2", "3", "4"])
    b.set_xlabel("quartile of correlation shift")
    b.set_ylabel("MSE reduction vs CI (%)")
    b.set_xlim(0.8, 4.1)
    _panel_title(b, "b", "")
    b.set_title("Gain under shifted relations", loc="left", pad=34)
    # (c) input-dependent gates in two windows and the static gates, PEMS08 first horizon
    ck = AR.chosen(res, "SheafMix", "PEMS08", 12)
    ts = AR.window_times("PEMS08", 12)
    dk = [k for k, v in var.items() if k.startswith("Sheaf-dyn|PEMS08|12|s0") and v.get("status") == "done"]
    stats = {}
    if dk and ck:
        zd = AR.perwin(dk[0]); idx = zd["dyn_idx"]; Wd = zd["dyn_W"].astype(np.float32)
        t = ts[idx]
        wk = np.where((t.dayofweek < 5) & (t.hour >= 7) & (t.hour < 10))[0]
        wn = np.where((t.dayofweek >= 5) & (t.hour < 5))[0]
        art = np.load(os.path.join(RES, "artifacts", ck.replace("|", "__") + ".npz"))
        Ws = art["W0"].astype(np.float32).mean(-1)
        Wm = Wd.mean(0)
        iu = np.triu_indices(Wd.shape[1], 1)
        cs = np.array([np.corrcoef(Wd[i][iu], Wm[iu])[0, 1] for i in range(len(Wd))])
        stats = dict(median_corr=float(np.median(cs)), min_corr=float(cs.min()), max_corr=float(cs.max()))
        oo = np.argsort(np.argmax(Ws, 1))
        mats = [("static gates", Ws)]
        if len(wk): mats.append(("input-dependent,\nweekday morning", Wd[wk[0]]))
        if len(wn): mats.append(("input-dependent,\nweekend night", Wd[wn[0]]))
        sub = gs[1, 0:2].subgridspec(1, len(mats), wspace=0.1)
        for j, (nm, M) in enumerate(mats):
            ax = fig.add_subplot(sub[0, j])
            M = M[np.ix_(oo, oo)]
            ax.imshow(M / max(M.max(), 1e-9), cmap="Purples", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(nm, fontsize=7)
            for sp_ in ax.spines.values(): sp_.set_visible(True); sp_.set_linewidth(0.4); sp_.set_color(GREY)
            if j == 0:
                _panel_title(ax, "c", "Relations across windows (PEMS08)")
    # (d) gate variants relative to SheafMix, one row per setting
    d_ = fig.add_subplot(gs[1, 2])
    vt = variant_table(res, var)
    sets = sorted({(r.ds, r.H) for r in vt.itertuples()}, key=lambda t: (order.index(t[0]), t[1]))
    for yi, (ds, H) in enumerate(sets):
        for k, (m, col, mk, lab) in enumerate(VAR_STYLE):
            r = vt[(vt.model == m) & (vt.ds == ds) & (vt.H == H)]
            if len(r):
                d_.plot(r["rel"].iloc[0], yi + (k - 1) * 0.22, mk, color=col, mfc=col if m == "Sheaf-asym" else "white",
                        ms=3.4, mew=0.9, ls="none", label=lab if yi == 0 or True else None)
    d_.axvline(1.0, color=SHEAF, lw=0.9)
    d_.set_yticks(range(len(sets))); d_.set_yticklabels([f"{ds} {H}" for ds, H in sets], fontsize=6.5)
    d_.invert_yaxis(); d_.tick_params(axis="y", length=0)
    d_.set_xlabel("MSE relative to SheafMix")
    h, l = d_.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l): seen.setdefault(ll, hh)
    d_.legend(list(seen.values()), list(seen.keys()), loc="lower left", bbox_to_anchor=(-0.05, 1.0), fontsize=6.5,
              handletextpad=0.1, borderaxespad=0.3, ncol=1, labelspacing=0.2)
    _panel_title(d_, "d", "")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_dynamic.{ext}"))
    plt.close(fig)
    return rt, st, vt, stats


ORDER8 = ["Weather", "Solar", "PEMS08", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]
REG2 = {"weekday": ("o", SHEAF, SHEAF, "weekday"), "weekend": ("o", SHEAF, "white", "weekend"),
        "holiday": ("D", "#b45309", "white", "holiday"), "daytime": ("^", ATTN, ATTN, "daytime"),
        "night": ("v", ATTN, "white", "night")}


def _order_channels(W):
    """Order channels by average-linkage clustering of the static gate matrix, so that coupled blocks sit together."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    D = 1.0 - W / max(W.max(), 1e-9); D = 0.5 * (D + D.T); np.fill_diagonal(D, 0.0)
    return leaves_list(linkage(squareform(np.clip(D, 0, None), checks=False), "average"))


def dynamic(out, cache=None, fig_w=7.2):
    """Time-varying dependencies: gain per calendar regime, gain per quartile of the correlation shift, static versus
    input-dependent gates in two windows, and the gate variants relative to SheafMix."""
    import analysis_revision as AR
    from matplotlib.colors import TwoSlopeNorm
    cache = cache or os.environ.get("SHEAF_ANA")
    res = AR.store("rv_seeds"); var = AR.store("rv_var")
    fig = plt.figure(figsize=(fig_w, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], width_ratios=[1.2, 1], hspace=0.62, wspace=0.56)
    # (a) gain per calendar regime and time of day, first horizon
    a = fig.add_subplot(gs[0, 0])
    rt = AR.regime_table(res, dss=[d for d in ORDER8 if d in AR.DATED])
    rt = rt[rt.H == rt.ds.map(lambda d: AR.HS[d][0])]
    dss = [d for d in ORDER8 if d in set(rt.ds)]
    regs = list(REG2)
    for i, d in enumerate(dss):
        r = rt[rt.ds == d].set_index("regime")
        for j, g in enumerate(regs):
            if g not in r.index:
                continue
            mk, col, fc, lab = REG2[g]
            a.plot(i + (j - 2) * 0.13, 100 * r.loc[g, "reduction"], mk, color=col, mfc=fc, mew=1.0, ms=4.2,
                   ls="none", label=lab, zorder=3)
    a.axhline(0, color=GREY, lw=0.7, zorder=1)
    a.set_xticks(range(len(dss))); a.set_xticklabels(dss, rotation=30, ha="right", rotation_mode="anchor")
    a.set_xlim(-0.6, len(dss) - 0.4)
    a.set_ylabel("MSE reduction over CI backbone (%)")
    h, l = a.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l): seen.setdefault(ll, hh)
    a.legend([seen[REG2[g][3]] for g in regs if REG2[g][3] in seen], [REG2[g][3] for g in regs if REG2[g][3] in seen],
             ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.1, columnspacing=0.8, borderaxespad=0.3)
    a.set_title("Gain by calendar regime and time of day", loc="left", pad=34)
    # (b) gain per quartile of the correlation shift, first horizon
    b = fig.add_subplot(gs[0, 1])
    st = AR.shift_table(res, dss=ORDER8, cache=cache)
    bd = [d for d in ORDER8 if d in set(st.ds)]
    M = np.array([[100 * st[(st.ds == d) & (st.bin == q)]["reduction"].iloc[0] for q in (1, 2, 3, 4)] for d in bd])
    lim = max(np.abs(M).max(), 1.0)
    im = b.imshow(M, cmap="PuOr_r", norm=TwoSlopeNorm(0.0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(4):
            v = M[i, j]
            b.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                   color="white" if abs(v) > 0.6 * lim else "black")
    b.set_xticks(range(4)); b.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    b.set_yticks(range(len(bd))); b.set_yticklabels(bd)
    b.tick_params(length=0)
    for sp_ in b.spines.values(): sp_.set_visible(False)
    b.set_xlabel("correlation shift, closest to farthest")
    cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.03); cb.set_label("MSE reduction over CI backbone (%)")
    cb.outline.set_visible(False)
    b.set_title("Gain under shifted relations", loc="left", pad=34)
    # (c) static gates and input-dependent gates in two windows, PEMS08 at the first horizon
    ck = AR.chosen(res, "SheafMix", "PEMS08", 12)
    dk = [k for k, v in var.items() if k.startswith("Sheaf-dyn|PEMS08|12|s0") and v.get("status") == "done"]
    stats = {}
    axc0 = None
    if dk and ck:
        ts = AR.window_times("PEMS08", 12)
        zd = AR.perwin(dk[0]); idx = zd["dyn_idx"]; Wd = zd["dyn_W"].astype(np.float32)
        t = ts[idx]
        wk = np.where((t.dayofweek < 5) & (t.hour >= 7) & (t.hour < 10))[0]
        wn = np.where((t.dayofweek >= 5) & (t.hour < 5))[0]
        art = np.load(os.path.join(RES, "artifacts", ck.replace("|", "__") + ".npz"))
        Ws = art["W0"].astype(np.float32).mean(-1)
        Wm = Wd.mean(0).astype(np.float32); iu = np.triu_indices(Wd.shape[1], 1)
        cs = np.array([np.corrcoef(Wd[i][iu], Wm[iu])[0, 1] for i in range(len(Wd))])
        cst = np.array([np.corrcoef(Wd[i][iu], Ws[iu])[0, 1] for i in range(len(Wd))])
        stats = dict(median_corr_mean=float(np.median(cs)), median_corr_static=float(np.median(cst)),
                     n_windows=int(len(Wd)))
        oo = _order_channels(Wm)                   # channels ordered by a clustering of the mean gates
        mats = [("mean over\ntest windows", Wm)]
        if len(wk): mats.append(("weekday\nmorning", Wd[wk[0]]))
        if len(wn): mats.append(("weekend\nnight", Wd[wn[0]]))
        sub = gs[1, 0].subgridspec(1, len(mats), wspace=0.08)
        ords = []
        for nm, Mx in mats:
            Mx = Mx[np.ix_(oo, oo)].copy(); np.fill_diagonal(Mx, np.nan); ords.append((nm, Mx))
        lo, hi = np.nanpercentile(np.concatenate([m.ravel() for _, m in ords]), [2, 98])   # one color scale
        cax_axes = []
        for j, (nm, Mx) in enumerate(ords):
            ax = fig.add_subplot(sub[0, j]); cax_axes.append(ax)
            im_c = ax.imshow(Mx, cmap="Purples", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(nm)
            for sp_ in ax.spines.values(): sp_.set_visible(True); sp_.set_linewidth(0.4); sp_.set_color(GREY)
            if j == 0:
                axc0 = ax
                ax.set_title("Input-dependent gates, PEMS08", loc="left", pad=6)
        cbc = fig.colorbar(im_c, ax=cax_axes, fraction=0.025, pad=0.02, aspect=12)
        cbc.outline.set_visible(False); cbc.ax.tick_params(labelsize=7)
    # (d) gate variants relative to SheafMix
    d_ = fig.add_subplot(gs[1, 1])
    vt = variant_table(res, var)
    sets = sorted({(r.ds, r.H) for r in vt.itertuples()}, key=lambda t: (ORDER8.index(t[0]), t[1]))
    for yi, (ds, H) in enumerate(sets):
        for k, (m, col, mk, lab) in enumerate(VAR_STYLE):
            r = vt[(vt.model == m) & (vt.ds == ds) & (vt.H == H)]
            if len(r):
                d_.plot(r["rel"].iloc[0], yi + (k - 1.5) * 0.2, mk, color=col, mfc=col if m == "Sheaf-asym" else "white",
                        ms=4, mew=1.0, ls="none", label=lab)
    d_.axvline(1.0, color=SHEAF, lw=0.9)
    d_.set_yticks(range(len(sets))); d_.set_yticklabels([f"{ds}, $H$={H}" for ds, H in sets])
    d_.set_ylim(len(sets) - 0.5, -0.5); d_.tick_params(axis="y", length=0)
    d_.set_xlabel("MSE relative to SheafMix")
    h, l = d_.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l): seen.setdefault(ll, hh)
    d_.legend(list(seen.values()), list(seen.keys()), loc="lower left", bbox_to_anchor=(-0.47, 1.0), ncol=2,
              handletextpad=0.1, borderaxespad=0.3, columnspacing=0.8)
    d_.set_title("Gate variants", loc="left", pad=34)
    return fig, (a, b, axc0, d_), rt, st, vt, stats


def letters_at_titles(fig, axes, letters="abcd", dx_pt=4, size=10):
    """Bold panel letters level with each panel title, just left of the axes box."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for ax, L in zip(axes, letters):
        if ax is None:
            continue
        tb = ax.title.get_window_extent(); ab = ax.get_window_extent()
        x = inv.transform((ab.x0 - dx_pt * fig.dpi / 72 - 1.5 * size * fig.dpi / 72, 0))[0]
        y = inv.transform((0, tb.y0))[1]
        fig.text(x, y, f"({L})", fontsize=size, fontweight="bold", ha="left", va="baseline", color=SHEAF)


COST_STYLE = [("CI", CI, "o", "CI backbone"), ("SheafMix", SHEAF, "o", "SheafMix"), ("Sheaf-topk", DYN, "s", "SheafMix, sparse gates"),
              ("Sheaf-nogate", "#a78bfa", "d", "SheafMix, uniform coupling"),
              ("Graph", GRAPH, "^", "graph diffusion"), ("Attn", ATTN, "v", "attention mixing"),
              ("Sheaf-naive", GREY, "x", "direct sheaf Laplacian"), ("iTransformer", "#94a3b8", "D", "iTransformer"),
              ("SOFTS", "#64748b", "P", "SOFTS"), ("TQNet", "#475569", "*", "TQNet"), ("TSMixer", "#cbd5e1", "h", "TSMixer")]


def cost(out, path=None):
    """Training-step time and peak memory against the number of channels (log-log), one curve per model, with a
    cross where a training step of a model first does not fit in memory."""
    path = path or os.environ.get("EFF_OUT")
    res = json.load(open(path))
    CS = sorted({int(k.split("C=")[1]) for k in res})
    t0 = res[f"CI|C={CS[0]}"]["step_s"]          # step times relative to the CI backbone at the smallest C
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(wspace=0.32))
    for m, col, mk, lab in COST_STYLE:
        xs, t, mem = [], [], []
        fail = None
        for C in CS:
            r = res.get(f"{m}|C={C}")
            if r is None:
                continue
            if r.get("status") == "ok":
                xs.append(C); t.append(r["step_s"] / t0); mem.append(max(r["peak_mb"], 1.0))
            elif r.get("status") in ("oom", "timeout") and fail is None:
                fail = C
        if not xs:
            continue
        lw = 1.8 if m in ("SheafMix", "Sheaf-topk") else 1.0
        for ax, y in ((a, t), (b, mem)):
            ax.plot(xs, y, "-", marker=mk, color=col, lw=lw, ms=3.2, label=lab, zorder=3 if lw > 1 else 2)
            if fail is not None:
                ax.plot([fail], [y[-1]], "x", color=col, ms=6, mew=1.4, zorder=4)
    for ax, yl, tt in ((a, f"step time relative to CI backbone at $C={CS[0]}$", "Training-step time"), (b, "peak training memory (MB)", "Peak memory")):
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("number of channels $C$"); ax.set_ylabel(yl)
        ax.set_xticks(CS); ax.set_xticklabels([f"{c // 1024}k" if c >= 1024 else str(c) for c in CS], fontsize=6.5)
    _panel_title(a, "a", "Training-step time"); _panel_title(b, "b", "Peak memory")
    h, l = a.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], color=GREY, marker="x", ls="none", ms=5, mew=1.2)); l.append("does not fit in memory")
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=6.5, handletextpad=0.3, columnspacing=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_cost.{ext}"))
    plt.close(fig)
    return res


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    style()
    for f in sys.argv[2:]:
        globals()[f](out)

"""Writes the LaTeX tables of the revision (main article and Supplementary Material) from the result files.

usage: python make_tables.py <out_dir> [part ...]     parts: lags, syn, seeds, stgnn, dynamic, ctrl, syn2, cost
"""
import os, sys, json
import numpy as np, pandas as pd

RES = os.environ.get("SHEAF_RES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_fullval"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "gen"
PARTS = sys.argv[2:] or ["lags"]
LAGS = os.environ.get("SHEAF_LAGS", "lag_structure_maxsel.json")
INTERVAL = {"Weather": "10 min", "Solar": "10 min", "PEMS08": "5 min", "PEMS04": "5 min", "ECL": "1 h", "PEMS03": "5 min",
            "Traffic": "1 h", "PEMS07": "5 min"}
CH = {"Weather": 21, "Solar": 137, "PEMS08": 170, "PEMS04": 307, "ECL": 321, "PEMS03": 358, "Traffic": 862, "PEMS07": 883}


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(text)
    print("wrote", name)


def lags():
    rows = json.load(open(LAGS))
    body = "\n".join(f"{r['ds']} ({CH[r['ds']]}) & {INTERVAL[r['ds']]} & {r['pairs']:,} & {pct(r['share_nonzero'])} & "
                     f"{pct(r['share_lag_ge2'])} & {pct(r['share_negative'])}\\\\".replace(",", "{,}") for r in rows)
    write("supp_lags.tex", r"""For every channel, the five partners with the largest absolute cross-correlation at any lag of up to twelve steps are taken on the training part, after the mean profile over the cycle length $P$ of Table~\ref{tab:s-datasets} has been removed from every channel. For these pairs, Table~\ref{tab:s-lags} gives the share whose cross-correlation peaks at a nonzero lag and the share whose peak correlation is negative. Traffic, sampled once per hour, has the smallest share of pairs that peak at a nonzero lag, while the five-minute recordings of PEMS08 and PEMS04 and the ten-minute recordings of Weather have the largest shares. Weather is also the only benchmark with many negatively correlated pairs.

\begin{table}[h]
\centering
\caption{Lead-lag structure of strongly related channel pairs on the training part. Shares are given in percent of the pairs.}
\label{tab:s-lags}
\begin{tabular}{llrrrr}
\toprule
Benchmark & Interval & Pairs & Nonzero lag & Lag $\ge2$ steps & Negative\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")


COND_TEXT = [("base", "Base design"), ("groups2", "Two groups of 16"), ("groups8", "Eight groups of 4"),
             ("unequal", "Groups of 2, 6, 10, 14"), ("noise025", "Noise 0.25"), ("noise100", "Noise 1.0"),
             ("noise150", "Noise 1.5"), ("nlobs", "Saturating observation"), ("nldyn", "Chaotic shared latent"),
             ("multi", "Two latents per channel"), ("hetero", "Filtered, heterogeneous"), ("drift", "Drifting lags"),
             ("switch", "Alternating groups"), ("shift", "Groups change at test")]


def syn():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    t = AR.synthetic_table(AR.store("rv_syn"))
    def cell(c, m, best):
        r = t[(t.cond == c) & (t.model == m)].iloc[0]
        s = f"{r.rel:.3f} $\\pm$ {r.rel_sd:.3f}"
        return f"\\textbf{{{r.rel:.3f}}} $\\pm$ {r.rel_sd:.3f}" if best else s
    lines = []
    for c, name in COND_TEXT:
        rels = {m: t[(t.cond == c) & (t.model == m)].rel.iloc[0] for m in ["SheafMix", "Sheaf-dyn", "Graph", "Attn"]}
        bm = min(rels, key=rels.get)
        au = {m: t[(t.cond == c) & (t.model == m)].auroc.iloc[0] for m in ["SheafMix", "Sheaf-dyn", "Graph"]}
        lines.append(f"{name} & " + " & ".join(cell(c, m, m == bm) for m in ["SheafMix", "Sheaf-dyn", "Graph", "Attn"]) +
                     " & " + " & ".join(f"{au[m]:.3f}" for m in ["SheafMix", "Sheaf-dyn", "Graph"]) + "\\\\")
    write("supp_synthetic_table.tex", r"""\begin{table}[h]
\centering
\caption{Extended synthetic benchmark. Test MSE relative to the CI backbone trained on the same series (mean $\pm$ standard deviation over three seeds, lower is better, best in bold) and AUROC of the first-layer edge weights for related against unrelated channel pairs (mean over three seeds). The input-dependent gates are computed from the whole embedding of each channel.}
\label{tab:s-synthetic}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc ccc}
\toprule
 & \multicolumn{4}{c}{MSE relative to the CI backbone} & \multicolumn{3}{c}{Edge AUROC}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Condition & SheafMix & \makecell{Input-\\dependent} & \makecell{Graph\\diffusion} & \makecell{Attention\\mixing} & SheafMix & \makecell{Input-\\dependent} & \makecell{Graph\\diffusion}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

ORDER8 = ["Weather", "Solar", "PEMS08", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]
SEED_MODELS = ["SheafMix", "CycleNet", "TSMixer", "TQNet", "SOFTS", "iTransformer"]
SUPP_SEED_MODELS = ["SheafMix", "CI", "Graph", "CycleNet", "TSMixer", "TQNet", "SOFTS", "iTransformer"]
LABEL = {"SheafMix": "SheafMix", "CI": "CI backbone", "Graph": "Graph diffusion", "CycleNet": "CycleNet",
         "TSMixer": "TSMixer", "TQNet": "TQNet", "SOFTS": "SOFTS", "iTransformer": "iTransformer"}


def _ms(mean, sd, digits=4):
    """Mean with the standard deviation in units of the last digit, e.g. 0.1565 (7)."""
    if sd != sd:
        return f"{mean:.{digits}f}"
    u = round(sd * 10 ** digits)
    return f"{mean:.{digits}f}\\,({u})"


def seeds():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    res = AR.store("rv_seeds")
    st = AR.seeds_table(res)
    sig = AR.significance(res, metric="mse"); sig_a = AR.significance(res, metric="mae")
    sig.to_csv(os.path.join(OUT, "seeds_significance.csv"), index=False)
    sig_a.to_csv(os.path.join(OUT, "seeds_significance_mae.csv"), index=False)
    st.to_csv(os.path.join(OUT, "seeds_table.csv"), index=False)
    def cell(ds, H, m, metric="mse", bold=False, mark=True):
        r = st[(st.ds == ds) & (st.H == H) & (st.model == m)]
        if not len(r) or r.n.iloc[0] < 3:
            return "n/a"
        txt = _ms(r[metric].iloc[0], r[metric + "_sd"].iloc[0])
        if bold: txt = f"\\textbf{{{txt}}}"
        if mark and m != "SheafMix":
            sg = sig if metric == "mse" else sig_a
            g = sg[(sg.ds == ds) & (sg.H == H) & (sg.model == m)]
            if len(g) and g.p_holm.iloc[0] < 0.05:
                txt += "$^{\\ast}$"
        return txt
    def rows(models, metric, full):
        out = []
        for ds in ORDER8:
            for H in (AR.HS[ds][0], AR.HS[ds][-1]):
                have = st[(st.ds == ds) & (st.H == H) & (st.n >= 3)]
                if not full and not set(models[1:]) & set(have.model):
                    continue
                if not len(have):
                    continue
                means = {m: have[have.model == m][metric].iloc[0] for m in models if m in set(have.model)}
                best = min(means, key=means.get)
                out.append(f"{ds} & {H} & " + " & ".join(cell(ds, H, m, metric, m == best) for m in models) + "\\\\")
        return out
    def pair_table():
        others = [m for m in SUPP_SEED_MODELS if m != "SheafMix"]
        lines = []
        for ds in ORDER8:
            for H in (AR.HS[ds][0], AR.HS[ds][-1]):
                g = sig[(sig.ds == ds) & (sig.H == H)]
                if not len(g):
                    continue
                cells = []
                for m in others:
                    r = g[g.model == m]
                    cells.append(str(int(r.pairs_lower.iloc[0])) if len(r) else "n/a")
                lines.append(f"{ds} & {H} & " + " & ".join(cells) + "\\\\")
        return r"""
\begin{table}[h]
\centering
\caption{Number of the nine pairs of a SheafMix seed and a seed of another model in which SheafMix has the lower test MSE. The entry n/a marks models that are not evaluated on a benchmark.}
\label{tab:s-seed-pairs}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lr""" + "c" * len(others) + r"""}
\toprule
Benchmark & $H$ & """ + " & ".join(LABEL[m] for m in others) + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    main_rows = rows(SEED_MODELS, "mse", False)
    write("tab_seeds.tex", r"""\begin{table}[t]
\centering
\caption{\rev{Test MSE over three seeds at the shortest horizon of every benchmark and the longest horizon of four benchmarks, mean with the standard deviation in units of the last digit in parentheses. The best mean in each row is in bold. An asterisk marks a baseline whose error is significantly higher than the error of SheafMix (one-sided Diebold-Mariano test on the per-window errors with Holm adjustment over all comparisons, level 0.05). The entry n/a marks models that are not evaluated on a benchmark. Supplementary Table~\ref{S-tab:s-seeds} adds the MAE, the CI backbone, and graph diffusion.}}
\label{tab:seeds}
\revon
\footnotesize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{lrcccccc}
\toprule
Benchmark & $H$ & SheafMix & CycleNet & TSMixer & TQNet & SOFTS & iTransformer\\
\midrule
""" + "\n".join(main_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    for metric, nm in (("mse", "MSE"), ("mae", "MAE")):
        pass
    full_mse = rows(SUPP_SEED_MODELS, "mse", True); full_mae = rows(SUPP_SEED_MODELS, "mae", True)
    hdr = " & ".join(LABEL[m] for m in SUPP_SEED_MODELS)
    write("supp_seeds.tex", r"""\begin{sidewaystable}
\centering
\caption{Test MSE (top) and MAE (bottom) over three seeds at the shortest horizon of every benchmark and the longest horizon of four benchmarks, mean with the standard deviation in units of the last digit in parentheses. The best mean in each row is in bold. An asterisk marks a model whose MSE or MAE is significantly higher than the corresponding error of SheafMix under the procedure above. The longest horizon is repeated on Weather, Solar, PEMS08, and PEMS04.}
\label{tab:s-seeds}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lrcccccccc}
\toprule
Benchmark & $H$ & """ + hdr + r"""\\
\midrule
\multicolumn{10}{l}{\emph{MSE}}\\
""" + "\n".join(full_mse) + r"""
\midrule
\multicolumn{10}{l}{\emph{MAE}}\\
""" + "\n".join(full_mae) + r"""
\bottomrule
\end{tabular}
\end{sidewaystable}
""" + pair_table())
    return st, sig


ST_ORDER = ["DCRNN", "STGCN", "GWNet", "AGCRN", "MTGNN"]
ST_LABEL = {"DCRNN": "DCRNN", "STGCN": "STGCN", "GWNet": "Graph WaveNet", "AGCRN": "AGCRN", "MTGNN": "MTGNN", "LIFT": "LIFT"}


# SheafMix at every horizon, as reported in the original study (one run per setting; Supplementary Table S3)
SHEAF_MAIN = {("Weather", 96): 0.1562, ("Weather", 192): 0.2059, ("Weather", 336): 0.2631, ("Weather", 720): 0.3485,
              ("Solar", 96): 0.1784, ("Solar", 192): 0.1871, ("Solar", 336): 0.2031, ("Solar", 720): 0.2113,
              ("PEMS08", 12): 0.0744, ("PEMS08", 24): 0.0991, ("PEMS08", 48): 0.1491, ("PEMS08", 96): 0.2527,
              ("PEMS04", 12): 0.0662, ("PEMS04", 24): 0.0750, ("PEMS04", 48): 0.0867, ("PEMS04", 96): 0.1003}


def stgnn():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    sg = AR.store("rv_stgnn"); lf_ = AR.store("rv_lift"); sl = AR.store("rv_stlong")
    st = AR.single_table(sg, ST_ORDER, ["PEMS08", "PEMS04"])
    lf = AR.single_table(lf_, ["LIFT"], ["Weather", "Solar", "PEMS08", "PEMS04"])
    allr = pd.concat([st, lf])
    allr.to_csv(os.path.join(OUT, "stgnn_lift.csv"), index=False)
    cols = ["SheafMix", "LIFT"] + ST_ORDER
    def val(ds, H, m):
        if m == "SheafMix":
            return SHEAF_MAIN.get((ds, H))
        r = allr[(allr.ds == ds) & (allr.H == H) & (allr.model == m)]
        return float(r.mse.iloc[0]) if len(r) else None
    rows = []
    for ds in ["PEMS08", "PEMS04"]:
        for H in [12]:                         # the horizon of design of the graph models; longer horizons in the Supplement
            v = {m: val(ds, H, m) for m in cols}
            if all(v[m] is None for m in cols[2:]):
                continue
            best = min((x for x in v.values() if x is not None))
            rows.append(f"{ds} & {H} & " + " & ".join("n/a" if v[m] is None else (f"\\textbf{{{v[m]:.4f}}}" if v[m] == best else f"{v[m]:.4f}") for m in cols) + "\\\\")
    # four-fold schedule on PEMS08, H = 12
    lng = {}
    for k, v in sl.items():
        if v.get("status") == "done":
            lng[k.split("|")[0]] = v["mse"]
    if lng:
        v = {m: lng.get(m) for m in cols}
        best = min(x for x in v.values() if x is not None)
        rows.append("\\midrule")
        rows.append(f"\\multicolumn{{{len(cols) + 2}}}{{l}}{{Four-fold training schedule}}\\\\")
        rows.append("PEMS08 & 12 & " + " & ".join("n/a" if v[m] is None else (f"\\textbf{{{v[m]:.4f}}}" if v[m] == best else f"{v[m]:.4f}") for m in cols) + "\\\\")
    # SheafMix restricted to the last twelve input steps, the input of the graph models
    ctl = AR.store("rv_ctrl"); l12 = {}; c12 = {}; l12a = {}; c12a = {}
    for k, v in ctl.items():
        p = k.split("|")
        if p[0] == "Sheaf-L12" and v.get("status") == "done":
            l12[p[1]] = v["mse"]; l12a[p[1]] = v.get("mae")
        if p[0] == "CI-L12" and v.get("status") == "done":
            c12[p[1]] = v["mse"]; c12a[p[1]] = v.get("mae")
    if l12:
        rows.append("\\midrule")
        rows.append(f"\\multicolumn{{{len(cols) + 2}}}{{l}}{{Input of twelve steps}}\\\\")
        for ds in ["PEMS08", "PEMS04"]:
            if ds in l12:
                note = f" & \\multicolumn{{{len(cols) - 1}}}{{l}}{{CI backbone: {c12[ds]:.4f}}}" if ds in c12 else " &" * (len(cols) - 1)
                sm = f"\\textbf{{{l12[ds]:.4f}}}" if ds not in c12 or l12[ds] < c12[ds] else f"{l12[ds]:.4f}"
                rows.append(f"{ds} & 12 & {sm}" + note + "\\\\")
    tabular = (r"""\begin{tabular}{lrccccccc}
\toprule
Benchmark & $H$ & SheafMix & LIFT & DCRNN & STGCN & Graph WaveNet & AGCRN & MTGNN\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")
    write("letter_stgnn_tabular.tex", "\\setlength{\\tabcolsep}{2.6pt}\n" + tabular)
    write("tab_stgnn.tex", r"""\begin{table}[t]
\centering
\caption{\rev{Test MSE of SheafMix, of LIFT (in the form of LightMTS), and of the spatial-temporal graph models on PEMS08 and PEMS04 at the shortest horizon under the shared training schedule. Every model is trained with one seed, and all errors are on the normalized scale of Section~\ref{sec:setup}. DCRNN, STGCN, and Graph WaveNet receive the road graph in symmetric form. The four-fold training schedule stretches the shared schedule by a factor of four for STGCN, Graph WaveNet, MTGNN, and SheafMix. With the input of twelve steps, SheafMix and the CI backbone receive only the last twelve steps of every input window, the input of the spatial-temporal graph models. The best value in each row is in bold, and n/a marks settings in which a model is not evaluated.}}
\label{tab:stgnn}
\revon
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lrccccccc}
\toprule
Benchmark & $H$ & SheafMix & LIFT & DCRNN & STGCN & Graph WaveNet & AGCRN & MTGNN\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    # Supplementary: MSE and MAE of every model at every trained setting
    fl = []
    for ds in ["Weather", "Solar", "PEMS08", "PEMS04"]:
        for H in AR.HS[ds]:
            for m in ["LIFT"] + (ST_ORDER if H == 12 else []):   # graph models at the horizon for which they were designed
                r = allr[(allr.ds == ds) & (allr.H == H) & (allr.model == m)]
                if len(r):
                    fl.append(f"{ds} & {H} & {ST_LABEL[m]} & {r.mse.iloc[0]:.4f} & {r.mae.iloc[0]:.4f}\\\\")
    for k, v in sl.items():
        if v.get("status") == "done":
            m = k.split("|")[0]
            fl.append(f"PEMS08, four-fold training schedule & 12 & {ST_LABEL.get(m, m)} & {v['mse']:.4f} & {v['mae']:.4f}\\\\")
    dir_models = []
    for k, v in sorted(sg.items()):
        p = k.split("|")
        if p[0] == "GWNet-dir" and v.get("status") == "done":
            if ST_LABEL[p[0][:-4]] not in dir_models: dir_models.append(ST_LABEL[p[0][:-4]])
            fl.append(f"{p[1]}, directed road graph & 12 & {ST_LABEL[p[0][:-4]]} & {v['mse']:.4f} & {v['mae']:.4f}\\\\")
    for ds, v in l12.items():
        fl.append(f"{ds}, input of twelve steps & 12 & SheafMix & {v:.4f} & " + (f"{l12a[ds]:.4f}" if l12a.get(ds) is not None else "n/a") + "\\\\")
    for ds, v in c12.items():
        fl.append(f"{ds}, input of twelve steps & 12 & CI backbone & {v:.4f} & " + (f"{c12a[ds]:.4f}" if c12a.get(ds) is not None else "n/a") + "\\\\")
    write("supp_stgnn_full.tex", r"""\begin{longtable}{llrcc}
\caption{MSE and MAE of LIFT (in the form of LightMTS) and of the spatial-temporal graph models in every evaluated setting. The last rows give the models trained with the four-fold training schedule, """ + " and ".join(sorted(dir_models, reverse=True)) + r""" with the directed road graph, and SheafMix and the CI backbone with the input of twelve steps.}\label{tab:s-stgnn-full}\\
\toprule
Benchmark & $H$ & Model & MSE & MAE\\
\midrule
\endfirsthead
\toprule
Benchmark & $H$ & Model & MSE & MAE\\
\midrule
\endhead
""" + "\n".join(fl) + r"""
\bottomrule
\end{longtable}
""")
    return allr


def dynamic():
    """Supplementary tables of the time-varying analysis: regimes, correlation shift, and gate variants."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR, plot_revision as PR
    res = AR.store("rv_seeds"); var = AR.store("rv_var")
    cache = os.environ.get("SHEAF_ANA")
    rt = AR.regime_table(res, dss=[d for d in ORDER8 if d in AR.DATED])
    rt = rt[rt.H == rt.ds.map(lambda d: AR.HS[d][0])]
    st = AR.shift_table(res, dss=ORDER8, cache=cache)
    vt = PR.variant_table(res, var)
    rt.to_csv(os.path.join(OUT, "dyn_regimes.csv"), index=False); st.to_csv(os.path.join(OUT, "dyn_shift.csv"), index=False)
    vt.to_csv(os.path.join(OUT, "dyn_variants.csv"), index=False)
    regs = ["weekday", "weekend", "holiday", "daytime", "night"]
    lines = []
    for d in [x for x in ORDER8 if x in set(rt.ds)]:
        r = rt[rt.ds == d].set_index("regime")
        cell = lambda g: ("n/a" if g not in r.index else pct(r.loc[g, "reduction"])
                          + (f" ({int(r.loc[g, 'windows']):,})".replace(",", "{,}") if g == "holiday" else ""))
        lines.append(f"{d} & {int(r.seeds.iloc[0])} & " + " & ".join(cell(g) for g in regs) + "\\\\")
    sl = []
    for d in [x for x in ORDER8 if x in set(st.ds)]:
        g = st[st.ds == d].sort_values("bin")
        sl.append(f"{d} & " + " & ".join(f"{pct(x)} ({y:.2f})" for x, y in zip(g.reduction, g["shift"])) + "\\\\")
    dv = []
    import glob as _g
    pw = [f for pat in ("Sheaf-dyn__*__s0__*.npz", "Sheaf-dynal__*__s0__*.npz")
          for f in _g.glob(os.path.join(RES, "perwin", pat))]
    form = {"Sheaf-dyn": "whole", "Sheaf-dynal": "shared"}
    for f in sorted(pw, key=lambda f: (ORDER8.index(os.path.basename(f).split("__")[1]), int(os.path.basename(f).split("__")[2]),
                                       os.path.basename(f).split("__")[0])):
        z = np.load(f); ds_, H_ = os.path.basename(f).split("__")[1:3]; fm = form[os.path.basename(f).split("__")[0]]
        if "dyn_W" not in z.files:
            continue
        Wm = z["dyn_W"]; iu = np.triu_indices(Wm.shape[1], 1); mean = Wm.mean(0)[iu]
        cors = np.array([np.corrcoef(w[iu], mean)[0, 1] for w in Wm]); ci = z["dyn_ci"]
        dv.append(f"{ds_} & {H_} & {fm} & {np.median(cors):.2f} ({np.percentile(cors, 25):.2f} to {np.percentile(cors, 75):.2f}) & "
                  f"{ci.std() / ci.mean():.3f} & {np.percentile(ci, 5):.2f} to {np.percentile(ci, 95):.2f}\\\\")
    vl = []
    lab = {"Sheaf-dyn": "input-dependent", "Sheaf-dynal": "input-dependent, shared coordinates", "Sheaf-asym": "directed",
           "Sheaf-topk": "sparse top-$K$"}
    sets = sorted({(r.ds, r.H) for r in vt.itertuples()}, key=lambda t: (ORDER8.index(t[0]), t[1]))
    for ds, H in sets:
        cells = []
        for m in ("Sheaf-dyn", "Sheaf-dynal", "Sheaf-asym", "Sheaf-topk"):
            r = vt[(vt.model == m) & (vt.ds == ds) & (vt.H == H)]
            cells.append(f"{r.rel.iloc[0]:.3f} ({int(r.seeds.iloc[0])})" if len(r) else "n/a")
        vl.append(f"{ds} & {H} & " + " & ".join(cells) + "\\\\")
    write("supp_dynamic.tex", r"""\paragraph{Regimes} The regimes are formed on the benchmarks whose recordings have known dates, namely Weather and the four traffic flow networks, whose steps are dated as in Section~\ref{sec:s-data}. Every test window is assigned to the time of day of its first forecast step, with daytime from 7:00 to 19:00, and on the traffic flow networks also to its calendar regime. Weekends are Saturdays and Sundays, holidays are the US federal holidays, and weekdays exclude holidays. Weather, a meteorological station, is split by time of day only. ECL and Traffic are distributed with substitute time stamps and Solar without time stamps, and these benchmarks enter only the analysis of shifted relations below. Table~\ref{tab:s-regimes} lists the MSE reduction of SheafMix relative to the CI backbone in every regime, computed from the per-window errors averaged over the available seeds.

\begin{table}[h]
\centering
\caption{MSE reduction (\%) of SheafMix relative to the CI backbone in each regime at the shortest horizon. Seeds gives the number of seeds averaged, and the number of holiday windows is given in parentheses. The entry n/a marks regimes that do not occur in a test period or are not defined for a benchmark.}
\label{tab:s-regimes}
\small
\begin{tabular}{lcccccc}
\toprule
Benchmark & Seeds & Weekday & Weekend & Holiday & Daytime & Night\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}

\paragraph{Shifted relations} For every benchmark, 3{,}000 channel pairs are drawn at random (all pairs for Weather). In every input window, the Pearson correlation of the two input series of each pair is computed. The day is divided into 24 equal parts by the position of the first forecast step in the daily cycle, and the reference correlation of a pair is its mean over the training windows in the same part of the day, taken from 6{,}000 evenly spaced training windows. The reference thereby follows the daily pattern of the relations. The correlation shift of a test window is the mean absolute difference between its correlations and the reference correlations over all sampled pairs. Table~\ref{tab:s-shift} lists the MSE reduction of SheafMix relative to the CI backbone in the quartiles of this shift at the shortest horizon.

\begin{table}[h]
\centering
\caption{MSE reduction (\%) of SheafMix relative to the CI backbone in the quartiles of the correlation shift of the test windows, from the windows whose correlations are closest to those of the training period (Q1) to those that depart most (Q4), at the shortest horizon, computed from the per-window errors averaged over three seeds. The mean shift of each quartile is given in parentheses.}
\label{tab:s-shift}
\small
\begin{tabular}{lcccc}
\toprule
Benchmark & Q1 & Q2 & Q3 & Q4\\
\midrule
""" + "\n".join(sl) + r"""
\bottomrule
\end{tabular}
\end{table}

\paragraph{Gate variants} The input-dependent gates use $u_{i,r}(z)=u_{i,r}+A_r^{\top}z_i$ with $A_r\in\R^{d\times m}$ initialized at zero, computed from the whole embedding of a channel. The input-dependent gates from the shared coordinates use $u_{i,r}(z)=u_{i,r}+A_r^{\top}V_iz_i$ with $A_r\in\R^{k\times m}$ initialized at zero. The directed gates use $w_{ij,r}=\sigma(u_{i,r}^{\top}v_{j,r}/\sqrt{m}+b_r)$ with separate sender and receiver embeddings. The sparse gates keep the $K=32$ partners of every channel with the largest gate logits summed over the shared coordinates, refreshed every 20 training steps and before evaluation. Every variant shares all other settings, the learning rate, and the normalization choice of SheafMix. Table~\ref{tab:s-variants} lists their MSE relative to SheafMix.

\begin{table}[h]
\centering
\caption{MSE of the gate variants relative to SheafMix in the same setting, averaged over the seeds given in parentheses. Values below one favor the variant.}
\label{tab:s-variants}
\small
\begin{tabular}{lrcccc}
\toprule
Benchmark & $H$ & \makecell{Input-dependent,\\whole embedding} & \makecell{Input-dependent,\\shared coordinates} & Directed & Sparse gates\\
\midrule
""" + "\n".join(vl) + r"""
\bottomrule
\end{tabular}
\end{table}

\paragraph{Variation of the input-dependent gates} For every benchmark, the input-dependent gates of the first layer, averaged over the shared coordinates, are taken in 96 test windows evenly spaced over the test period, and the coupling index of Section~\ref{M-sec:sheaf} is computed in every test window, for both forms of input-dependent gates. Table~\ref{tab:s-dyn-variation} lists the correlation between the gates of each of these windows and their mean over the 96 windows, over all channel pairs, and the variation of the coupling index over the test windows.

\begin{table}[h]
\centering
\caption{Variation of the input-dependent gates over the test windows (first seed), computed from the whole embedding of a channel (whole) or from its shared coordinates (shared). Correlation of the gates of a window with the mean gates, median and interquartile range over 96 windows, and coefficient of variation (CV) and 5th to 95th percentiles of the coupling index over all test windows.}
\label{tab:s-dyn-variation}
\small
\begin{tabular}{lrcccc}
\toprule
Benchmark & $H$ & Form & \makecell{Correlation with\\mean gates} & \makecell{Coupling\\index CV} & \makecell{Coupling\\index range}\\
\midrule
""" + "\n".join(dv) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return rt, st, vt


# SheafMix and graph diffusion in the settings of the component ablation; values of the main comparison (seed 0)
ABL_REF = {("Weather", 96): 0.1562, ("Weather", 336): 0.2631, ("Solar", 96): 0.1784, ("PEMS08", 12): 0.0744,
           ("PEMS08", 96): 0.2527, ("ECL", 96): 0.1350}


def ctrl():
    """Supplementary table of the further controlled variants (frames without exchange, signed graph
    diffusion) and of SheafMix with the 12-step input of the graph models."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    res = AR.store("rv_seeds"); ctl = AR.store("rv_ctrl")
    def get(m, ds, H, L="L96", tag=None):
        for k, v in ctl.items():
            p = k.split("|")
            if p[0] == m and p[1] == ds and int(p[2]) == H and p[5] == L and v.get("status") == "done" \
                    and (tag is None and len(p) == 6 or tag is not None and len(p) > 6 and p[6] == tag):
                return v["mse"]
        return float("nan")
    rows, out = [], []
    for (ds, H), ref in ABL_REF.items():
        g = AR.runs(res, "Graph", ds, H, seeds=(0,))
        vals = {"SheafMix": ref, "Sheaf-ciframe": get("Sheaf-ciframe", ds, H),
                "Graph": g[0][1]["mse"] if 0 in g else float("nan"), "Sheaf-gsigned": get("Sheaf-gsigned", ds, H),
                "Sheaf-nsd": get("Sheaf-nsd", ds, H), "Sheaf-ciclust": get("Sheaf-ciclust", ds, H)}
        rows.append(dict(ds=ds, H=H, **vals))
        best = min(v for m, v in vals.items() if v == v and m != "Graph")
        cell = lambda v: "n/a" if v != v else (f"\\textbf{{{v:.4f}}}" if v == best else f"{v:.4f}")
        out.append(f"{ds} & {H} & " + " & ".join(cell(vals[m]) for m in
                   ("SheafMix", "Sheaf-ciclust", "Sheaf-ciframe", "Sheaf-gsigned", "Sheaf-nsd")) + "\\\\")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ctrl_new.csv"), index=False)
    # component variants on PEMS04 at the first horizon
    p4 = []
    ci = AR.runs(res, "CI", "PEMS04", 12, seeds=(0,)); gd = AR.runs(res, "Graph", "PEMS04", 12, seeds=(0,))
    p4v = [("CI backbone", ci[0][1]["mse"] if 0 in ci else float("nan")),
           ("Graph diffusion", gd[0][1]["mse"] if 0 in gd else float("nan")),
           ("SheafMix", SHEAF_MAIN[("PEMS04", 12)]),
           ("One scalar gate per pair", get("Sheaf-scalar", "PEMS04", 12)), ("Uniform coupling", get("Sheaf-nogate", "PEMS04", 12)),
           ("One frame for all channels", get("Sheaf-sharedV", "PEMS04", 12)),
           ("Cluster-wise feed-forward layers", get("Sheaf-ciclust", "PEMS04", 12)),
           ("Frames without coupling", get("Sheaf-ciframe", "PEMS04", 12))]
    for lab, v in p4v:
        p4.append(f"{lab} & " + ("n/a" if v != v else f"{v:.4f}") + " & " + ("n/a" if v != v else f"{v / SHEAF_MAIN[('PEMS04', 12)]:.3f}") + "\\\\")
    lb = {t: (get("SheafMix", "PEMS08", 12, "L336", t), get("CI", "PEMS08", 12, "L336", t)) for t in ("lb", "lbx4")}
    lb["lb3"] = (get("SheafMix", "PEMS08", 12, "L336", "lb3"), float("nan"))
    json.dump({k: list(v) for k, v in lb.items()}, open(os.path.join(OUT, "lookback_diag.json"), "w"), indent=1)
    write("supp_ctrl_new.tex", r"""\begin{table}[h]
\centering
\caption{Test MSE of SheafMix and of four controlled variants (one random seed). Cluster-wise feed-forward layers keep the CI backbone without coupling and replace its feed-forward layers by one layer per cluster of channels, mixed by a learned soft assignment of every channel to four clusters, the mechanism by which CCM relates channels. Frames without coupling give every channel the frame of SheafMix and a learned map inside its own shared coordinates, with no coupling between channels and the same number of parameters. Signed graph diffusion lets the weight of every pair of channels take either sign. Diagonal maps per edge follow the diagonal form of neural sheaf diffusion and compute a diagonal restriction map for every channel and edge from the features of both channels in every window, on stalks of $k$ coordinates. The best value in each row is in bold, and n/a marks settings in which a variant is not evaluated.}
\label{tab:s-ctrl-new}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrccccc}
\toprule
Benchmark & $H$ & SheafMix & \makecell{Cluster-wise\\feed-forward\\layers} & \makecell{Frames without\\coupling} & \makecell{Signed graph\\diffusion} & \makecell{Diagonal maps\\per edge}\\
\midrule
""" + "\n".join(out) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering
\caption{Test MSE of the component variants on PEMS04 at $H=12$ and MSE relative to SheafMix (one seed per variant).}
\label{tab:s-ctrl-p4}
\small
\begin{tabular}{lcc}
\toprule
Variant & MSE & Relative to SheafMix\\
\midrule
""" + "\n".join(p4) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return rows, lb


SYN2_COND = [("base", "Base design"), ("groups8", "Eight groups of 4"), ("unequal", "Groups of 2, 6, 10, 14"),
             ("multi", "Two latents per channel")]


def syn2():
    """Supplementary table: component variants inside the synthetic benchmark."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    res = AR.store("rv_syn")
    ms = ["SheafMix", "Sheaf-nogate", "Sheaf-sharedV", "Graph", "Sheaf-gsigned"]
    am = ["SheafMix", "Sheaf-sharedV", "Graph", "Sheaf-gsigned"]
    rows, lines = [], []
    for c, name in SYN2_COND:
        rel, au = {}, {}
        for m in ms:
            r, a = [], []
            for sd in range(3):
                v = res.get(f"{m}|{c}|s{sd}"); ci = res.get(f"CI|{c}|s{sd}")
                if v and ci and v.get("status") == "done" and ci.get("status") == "done":
                    r.append(v["mse"] / ci["mse"])
                    if v.get("auroc") is not None: a.append(v["auroc"])
            rel[m] = (np.mean(r), np.std(r, ddof=1)) if r else (float("nan"), float("nan"))
            au[m] = np.mean(a) if a else float("nan")
            rows.append(dict(cond=c, model=m, rel=rel[m][0], sd=rel[m][1], auroc=au[m], n=len(r)))
        bm = min(ms, key=lambda m: rel[m][0])
        cell = lambda m: (f"\\textbf{{{rel[m][0]:.3f}}}" if m == bm else f"{rel[m][0]:.3f}") + f" $\\pm$ {rel[m][1]:.3f}"
        lines.append(f"{name} & " + " & ".join(cell(m) for m in ms) + " & " + " & ".join(f"{au[m]:.3f}" for m in am) + "\\\\")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "syn2.csv"), index=False)
    write("supp_synthetic_components.tex", r"""\begin{table}[h]
\centering
\caption{Component variants in the synthetic benchmark. Test MSE relative to the CI backbone (mean $\pm$ standard deviation over three seeds, best in bold) and AUROC of the first-layer edge weights for related against unrelated channel pairs. Uniform coupling keeps the frames and sets every gate to one and therefore has no edge weights to rank.}
\label{tab:s-syn-components}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lccccc cccc}
\toprule
 & \multicolumn{5}{c}{MSE relative to the CI backbone} & \multicolumn{4}{c}{Edge AUROC}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-10}
Condition & SheafMix & \makecell{Uniform\\coupling} & \makecell{One frame\\for all\\channels} & \makecell{Graph\\diffusion} & \makecell{Signed\\graph\\diffusion} & SheafMix & \makecell{One frame\\for all\\channels} & \makecell{Graph\\diffusion} & \makecell{Signed\\graph\\diffusion}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return pd.DataFrame(rows)


# MSE at the first and last horizon of DLinear and TSMixer in the main comparison (Supplementary Table S4)
BASE_MAIN = {"DLinear": {("Weather", 96): 0.1973, ("Weather", 720): 0.3451, ("Solar", 96): 0.2837, ("Solar", 720): 0.3579,
                         ("PEMS08", 12): 0.1119, ("PEMS08", 96): 0.6425, ("PEMS04", 12): 0.1146, ("PEMS04", 96): 0.4288},
             "TSMixer": {("Weather", 96): 0.1746, ("Weather", 720): 0.3438, ("Solar", 96): 0.1869, ("Solar", 720): 0.2341,
                         ("PEMS08", 12): 0.1058, ("PEMS08", 96): 0.2470, ("PEMS04", 12): 0.0739, ("PEMS04", 96): 0.1279}}
PARTIAL_SETS = [("Weather", 96), ("Weather", 720), ("Solar", 96), ("Solar", 720), ("PEMS08", 12), ("PEMS08", 96),
                ("PEMS04", 12), ("PEMS04", 96)]


def syndyn():
    """Supplementary table: input-dependent gates computed from the raw embeddings or from the shared coordinates,
    against the static gates of SheafMix, on every synthetic condition."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    res = AR.store("rv_syn")
    ms = ["SheafMix", "Sheaf-dyn", "Sheaf-dynal"]
    rows, lines = [], []
    for c, name in COND_TEXT:
        rel, au = {}, {}
        for m in ms:
            r, a = [], []
            for sd in range(3):
                v = res.get(f"{m}|{c}|s{sd}"); ci = res.get(f"CI|{c}|s{sd}")
                if v and ci and v.get("status") == "done" and ci.get("status") == "done":
                    r.append(v["mse"] / ci["mse"])
                    if v.get("auroc") is not None: a.append(v["auroc"])
            rel[m] = np.mean(r) if r else float("nan"); au[m] = np.mean(a) if a else float("nan")
            rows.append(dict(cond=c, model=m, rel=rel[m], auroc=au[m], n=len(r)))
        bm = min(ms, key=lambda m: rel[m])
        lines.append(f"{name} & " + " & ".join((f"\\textbf{{{rel[m]:.3f}}}" if m == bm else f"{rel[m]:.3f}") for m in ms)
                     + " & " + " & ".join(f"{au[m]:.3f}" for m in ms) + "\\\\")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "syndyn.csv"), index=False)
    write("supp_synthetic_dyn.tex", r"""\begin{table}[h]
\centering
\caption{Static gates of SheafMix and input-dependent gates whose embeddings depend on the whole embedding of each channel or on its shared coordinates, in the synthetic benchmark. Test MSE relative to the CI backbone (mean over three seeds, best in bold) and AUROC of the first-layer edge weights, averaged over the test windows for the input-dependent gates.}
\label{tab:s-syn-dyn}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{MSE relative to the CI backbone} & \multicolumn{3}{c}{Edge AUROC}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Condition & Static & \makecell{From the whole\\embedding} & \makecell{From the shared\\coordinates} & Static & \makecell{From the whole\\embedding} & \makecell{From the shared\\coordinates}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return pd.DataFrame(rows)


SYN3_COND = [("base", "Base design"), ("switch", "Alternating groups"), ("multi", "Two latents per channel")]


def syn3():
    """Supplementary table: coordinate-wise gates against one scalar gate per pair in the synthetic benchmark."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analysis_revision as AR
    res = AR.store("rv_syn")
    ms = ["SheafMix", "Sheaf-scalar"]
    rows, lines = [], []
    for c, name in SYN3_COND:
        rel, au = {}, {}
        for m in ms:
            r, a = [], []
            for sd in range(3):
                v = res.get(f"{m}|{c}|s{sd}"); ci = res.get(f"CI|{c}|s{sd}")
                if v and ci and v.get("status") == "done" and ci.get("status") == "done":
                    r.append(v["mse"] / ci["mse"])
                    if v.get("auroc") is not None: a.append(v["auroc"])
            rel[m] = (np.mean(r), np.std(r, ddof=1)) if r else (float("nan"), float("nan"))
            au[m] = (np.mean(a), np.std(a, ddof=1)) if a else (float("nan"), float("nan"))
            rows.append(dict(cond=c, model=m, rel=rel[m][0], sd=rel[m][1], auroc=au[m][0], auroc_sd=au[m][1], n=len(r)))
        lines.append(f"{name} & " + " & ".join(f"{rel[m][0]:.3f} $\\pm$ {rel[m][1]:.3f}" for m in ms) + " & "
                     + " & ".join(f"{au[m][0]:.3f} $\\pm$ {au[m][1]:.3f}" for m in ms) + "\\\\")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "syn3.csv"), index=False)
    write("supp_synthetic_scalar.tex", r"""\begin{table}[h]
\centering
\caption{Coordinate-wise gates of SheafMix against one scalar gate per pair of channels in the synthetic benchmark. Test MSE relative to the CI backbone and AUROC of the first-layer edge weights for related against unrelated channel pairs (mean $\pm$ standard deviation over three seeds). For alternating groups and two latents per channel, a pair counts as related when it shares a latent in either partition.}
\label{tab:s-syn-scalar}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{MSE relative to the CI backbone} & \multicolumn{2}{c}{Edge AUROC}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Condition & Coordinate-wise & Scalar & Coordinate-wise & Scalar\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return pd.DataFrame(rows)


COST_ROWS = [("CI", "CI backbone"), ("Graph", "Graph diffusion"), ("Attn", "Attention mixing"),
             ("Sheaf-naive", "Direct sheaf Laplacian"), ("SheafMix", "SheafMix"), ("Sheaf-nogate", "SheafMix, uniform coupling"),
             ("Sheaf-topk", "SheafMix, sparse gates"),
             None, ("TSMixer", "TSMixer"), ("SOFTS", "SOFTS"), ("TQNet", "TQNet"), ("iTransformer", "iTransformer")]


def cost(ref_c=512):
    """Parameters, training-step time relative to the CI backbone, and peak memory (main article, at ref_c channels),
    and the step time and memory at every channel count (Supplementary Material)."""
    res = json.load(open(os.environ["EFF_OUT"]))
    CS = sorted({int(k.split("C=")[1]) for k in res})
    ci = res[f"CI|C={ref_c}"]["step_s"]
    def ok(m, C):
        r = res.get(f"{m}|C={C}", {})
        return r if r.get("status") == "ok" else None
    def largest(m):
        good = [C for C in CS if ok(m, C)]
        return max(good) if good else None
    fmt_c = lambda c: f"{c:,}".replace(",", "{,}")
    rows = []
    for e in COST_ROWS:
        if e is None:
            rows.append("\\midrule"); continue
        m, lab = e
        r = ok(m, ref_c)
        if r is None:
            rows.append(f"{lab} & n/a & n/a & n/a & n/a\\\\"); continue
        lc = largest(m)
        rows.append(f"{lab} & {r['params'] / 1e6:.2f} & {r['step_s'] / ci:.2f} & {fmt_c(round(r['peak_mb']))} & {fmt_c(lc)}\\\\")
    write("tab_efficiency.tex", r"""\begin{table}[t]
\centering
\caption{\rev{Parameters, training-step time relative to the CI backbone, and peak training memory at """ + fmt_c(ref_c) + r""" channels ($L=H=96$), and the largest number of channels at which a training step of each model fits in memory, among the numbers of channels of Fig.~\ref{fig:cost}.}}
\label{tab:efficiency}
\revon
\footnotesize
\begin{tabular}{lrrrr}
\toprule
Model & Parameters (M) & Step time & Memory (MB) & Largest $C$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    # Supplementary: every channel count
    lines = []
    for e in COST_ROWS:
        if e is None:
            lines.append("\\midrule"); continue
        m, lab = e
        cells = []
        for C in CS:
            r = res.get(f"{m}|C={C}", {})
            st = r.get("status")
            base = ok("CI", C)
            if st == "ok" and base:
                cells.append(f"{r['step_s'] / base['step_s']:.2f} / {fmt_c(round(r['peak_mb']))}")
            elif st == "ok":                       # the CI backbone exceeds the memory: no relative time
                cells.append(f"n/a / {fmt_c(round(r['peak_mb']))}")
            elif st in ("oom", "timeout", "skipped") or any(
                    res.get(f"{m}|C={c}", {}).get("status") in ("oom", "timeout") for c in CS if c < C):
                cells.append("memory")
            else:
                cells.append("n/a")
        lines.append(f"{lab} & " + " & ".join(cells) + "\\\\")
    write("supp_cost.tex", r"""Table~\ref{tab:s-cost} lists the time of one training step relative to the CI backbone at the same number of channels and the peak training memory in MB for every model and number of channels $C$, with $L=H=96$ and the same mini-batch size for every model. The entry memory marks numbers of channels at which a training step of a model does not fit in memory, and n/a marks a step time without a reference because the training step of the CI backbone does not fit in memory. The sparse gates keep $K=32$ partners per channel and include the partner search, averaged over its refresh interval.

\begin{sidewaystable}
\centering
\caption{Training-step time relative to the CI backbone at the same $C$ and peak training memory (MB) against the number of channels $C$.}
\label{tab:s-cost}
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{l""" + "c" * len(CS) + r"""}
\toprule
Model & """ + " & ".join(fmt_c(c) for c in CS) + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{sidewaystable}
""")
    return res

if __name__ == "__main__":
    for p in PARTS:
        globals()[p]()

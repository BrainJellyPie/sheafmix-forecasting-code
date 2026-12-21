"""Experiment groups added in the revision of the manuscript.

Groups
  rv_seeds   three seeds at the first and last horizon of all eight benchmarks for SheafMix, the CI backbone, graph
             diffusion and the strongest published baselines; learning rate (and instance normalisation where the
             official baselines switch it off) chosen as in the main comparison, on seed 0 at the first horizon
  rv_core    seed-0 runs of SheafMix, the CI backbone and graph diffusion at the first horizon (part of rv_seeds)
  rv_stgnn   spatial-temporal graph models (DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN) on PEMS08 and PEMS04
  rv_stlong  STGCN, Graph WaveNet, MTGNN and SheafMix on PEMS08 with the shared schedule stretched four-fold
  rv_lift    LIFT (LightMTS) on Weather, Solar, PEMS08 and PEMS04
  rv_var     gate variants of SheafMix: input-dependent gates, directed gates and sparse top-K gates
  rv_ctrl    controlled variants (frames without exchange, signed graph diffusion),
             SheafMix with the 12-step input of the graph models, and the long-input diagnostic
  rv_syn     extended synthetic benchmark (run_synthetic_ext.py)
  rv_syn2    component variants on four synthetic conditions
  rv_syn3    one scalar gate per pair of channels on three synthetic conditions

Every run also stores its test error per window (and, for SheafMix, the size of the exchange per window and channel)
in $SHEAF_RES/perwin/, which the regime and significance analyses use.

usage:  python run_revision.py <group>[,<group>...]
"""
import os, sys, json, time, argparse, traceback
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all_sheaf_experiments as R
from common import load, train_eval, Store
from sheaf_models import build_ours, SheafMix
from baselines import build_baseline, NO_REVIN
from stgnn import STGNN, build_stgnn
import extra_baselines as EB

RES = R.RES
PW = os.path.join(RES, "perwin")
ALL8 = ["Weather", "PEMS08", "Solar", "PEMS04", "ECL", "PEMS03", "Traffic", "PEMS07"]
HFIRST = {ds: R.HD_H[ds][0] for ds in ALL8}
HLAST = {ds: R.HD_H[ds][-1] for ds in ALL8}


def seed_models(ds):
    """Models of the three-seed comparison: our backbone family and the strongest published baselines on each benchmark
    (TQNet and iTransformer only where they were part of the main comparison)."""
    base = ["CycleNet", "TSMixer", "SOFTS"]
    if ds not in ("Traffic", "PEMS07"):
        base.append("TQNet")
    if ds in ("Weather", "Solar", "PEMS08"):
        base.append("iTransformer")
    return ["SheafMix", "CI", "Graph"] + base


def _cfg(m, ds):
    return R.hd_cfg(m, ds) if m in R.OURS else None


# ------------------------------------------------------------------------------------------------ experiment lists
def exps_rv_seeds():
    """Three seeds of SheafMix, the CI backbone, graph diffusion and the strongest published baselines at the first
    horizon of every benchmark and at the last horizon of the four benchmarks with up to 307 channels."""
    core, rest = [], []
    for ds in ALL8:
        H0, HL = HFIRST[ds], HLAST[ds]
        ms = seed_models(ds)
        for m in ms:                                   # learning-rate grid on seed 0 at the first horizon
            dst = core if m in ("SheafMix", "CI", "Graph") else rest
            for lr in R.LR_GRID:
                if m == "SheafMix" and ds in NO_REVIN:
                    for rv in (1, 0):
                        c = _cfg(m, ds); c["revin"] = bool(rv)
                        dst.append(dict(group="rv_seeds", model=m, ds=ds, H=H0, seed=0, lr=lr, H0=H0, cfg=c,
                                        tag=f"rv{rv}", ref="rv_seeds"))
                    continue
                dst.append(dict(group="rv_seeds", model=m, ds=ds, H=H0, seed=0, lr=lr, H0=H0, cfg=_cfg(m, ds),
                                ref="rv_seeds"))
        for s in (1, 2):
            for m in ms:
                rest.append(dict(group="rv_seeds", model=m, ds=ds, H=H0, seed=s, lr="auto", H0=H0, cfg=_cfg(m, ds),
                                 ref="rv_seeds"))
        for s in (0, 1, 2):
            for m in (ms if ds in HL_FULL else []):   # last horizon on the four benchmarks with up to 307 channels
                rest.append(dict(group="rv_seeds", model=m, ds=ds, H=HL, seed=s, lr="auto", H0=H0, cfg=_cfg(m, ds),
                                 ref="rv_seeds"))
    return core + rest


def exps_rv_core():
    """Seed-0 runs of SheafMix, the CI backbone and graph diffusion at the first horizon (stored with rv_seeds)."""
    return [j for j in exps_rv_seeds() if j["seed"] == 0 and j["lr"] != "auto" and j["model"] in ("SheafMix", "CI", "Graph")]


HL_FULL = ("Weather", "PEMS08", "Solar", "PEMS04")     # last horizon with every baseline


ST_DS = ["PEMS08", "PEMS04"]
ST_MODELS = ["STGCN", "MTGNN", "AGCRN", "GWNet"]
ST_LR = {"DCRNN": 0.01, "STGCN": 0.001, "GWNet": 0.001, "AGCRN": 0.003, "MTGNN": 0.001}   # learning rates of the releases


def exps_rv_stgnn():
    """Graph models at the shortest horizon of PEMS08 and PEMS04, the setting of their design. The recurrent AGCRN and
    DCRNN are trained on PEMS08."""
    plan = {("PEMS08", 12): ["STGCN", "MTGNN", "AGCRN", "GWNet", "DCRNN"], ("PEMS04", 12): ["STGCN", "MTGNN", "GWNet"]}
    out = []
    for (ds, H), ms in plan.items():
        for m in ms:
            out.append(dict(group="rv_stgnn", model=m, ds=ds, H=H, seed=0, lr=ST_LR[m], ref="rv_stgnn"))
    return out


def exps_rv_stlong():
    """Graph models at the horizon of their design with the shared schedule stretched four-fold (1,000 training steps
    between validation checks instead of 250)."""
    out = []
    for ds in ["PEMS08"]:
        for m in ("STGCN", "MTGNN", "GWNet"):
            out.append(dict(group="rv_stlong", model=m, ds=ds, H=12, seed=0, lr=ST_LR[m], ipe=1000, tag="x4",
                            ref="rv_stgnn"))
        out.append(dict(group="rv_stlong", model="SheafMix", ds=ds, H=12, seed=0, lr="auto", H0=12,
                        cfg=_cfg("SheafMix", ds), ipe=1000, tag="x4", ref="rv_seeds"))
    return out


ABL_SETTINGS = [("Weather", 96), ("Weather", 336), ("Solar", 96), ("PEMS08", 12), ("PEMS08", 96), ("ECL", 96)]
CTRL = {"Sheaf-ciframe": (dict(mode="ciframe"), "SheafMix"),      # per-channel frames, no exchange (same parameters)
        "Sheaf-gsigned": (dict(mode="graph", signed=True), "Graph")}  # graph diffusion with signed weights


def exps_rv_clust():
    """The CI backbone with cluster-wise feed-forward layers (the mechanism of CCM, no exchange between channels) on
    the six settings of the component ablation and on PEMS04 at the first horizon."""
    out = []
    for ds, H in ABL_SETTINGS + [("PEMS04", 12)]:
        c = dict(R.hd_cfg("SheafMix", ds)); c.update(mode="ci", clusters=4)
        out.append(dict(group="rv_clust", model="Sheaf-ciclust", ds=ds, H=H, seed=0, lr="auto", H0=HFIRST[ds], cfg=c,
                        lr_model="CI", ref="rv_seeds"))
    return out


def exps_rv_stdir():
    """Graph WaveNet with the directed road graph (edges in the direction of the distance lists), at the first horizon."""
    return [dict(group="rv_stdir", model=m, ds=ds, H=12, seed=0, lr=ST_LR[m.split("-")[0]], H0=12, L=96)
            for m, ds in (("GWNet-dir", "PEMS08"), ("GWNet-dir", "PEMS04"))]


def exps_rv_core2():
    """Seeds 1 and 2 of SheafMix, the CI backbone and graph diffusion on the three largest benchmarks."""
    return [j for j in exps_rv_seeds() if j["model"] in ("SheafMix", "CI", "Graph") and j["seed"] in (1, 2)
            and j["ds"] in ("PEMS03", "Traffic", "PEMS07")]


def exps_rv_ctrl():
    """Further controlled variants on the six settings of the component ablation, and SheafMix restricted to the
    12-step input of the graph models on the two benchmarks with a road network."""
    out = []
    for ds, H in ABL_SETTINGS:
        for m, (over, lm) in CTRL.items():
            c = dict(R.hd_cfg("SheafMix", ds)); c.update(over)
            out.append(dict(group="rv_ctrl", model=m, ds=ds, H=H, seed=0, lr="auto", H0=HFIRST[ds], cfg=c,
                            lr_model=lm, ref="rv_seeds"))
    for ds in ("PEMS08", "PEMS04"):
        out.append(dict(group="rv_ctrl", model="Sheaf-L12", ds=ds, H=12, seed=0, lr="auto", H0=12,
                        cfg=R.hd_cfg("SheafMix", ds), lr_model="SheafMix", ref="rv_seeds"))
    lb = [dict(group="rv_ctrl", model=m, ds="PEMS08", H=12, seed=0, lr="auto", H0=12, L=336, cfg=_cfg(m, "PEMS08"),
               ref="rv_seeds", tag="lb") for m in ("SheafMix", "CI")]
    lbx4 = [dict(j, ipe=1000, tag="lbx4") for j in lb]   # long input with the four-fold schedule
    lb3 = [dict(lb[0], lr=0.003, tag="lb3")]               # long input with the larger learning rate of the grid
    # the CI backbone on the 12-step input of the graph models
    ci12 = [dict(group="rv_ctrl", model="CI-L12", ds=ds, H=12, seed=0, lr="auto", H0=12, cfg=R.hd_cfg("CI", ds),
                 lr_model="CI", ref="rv_seeds") for ds in ("PEMS08", "PEMS04")]
    # component variants on PEMS04 at the first horizon
    p4 = []
    for m, over in CTRL_P4.items():
        c = dict(R.hd_cfg("SheafMix", "PEMS04")); c.update(over)
        p4.append(dict(group="rv_ctrl", model=m, ds="PEMS04", H=12, seed=0, lr="auto", H0=12, cfg=c,
                       lr_model="SheafMix", ref="rv_seeds"))
    # restriction maps computed from the features of both nodes, in the style of neural sheaf diffusion
    nsd = []
    for ds, H in NSD_SETTINGS:
        c = dict(R.hd_cfg("SheafMix", ds)); c.update(mode="nsd")
        nsd.append(dict(group="rv_ctrl", model="Sheaf-nsd", ds=ds, H=H, seed=0, lr="auto", H0=HFIRST[ds], cfg=c,
                        lr_model="SheafMix", ref="rv_seeds"))
    return ci12 + p4 + nsd + lb + lb3 + out + lbx4


NSD_SETTINGS = [("Weather", 96), ("Weather", 336), ("Solar", 96), ("PEMS08", 12), ("PEMS08", 96)]


CTRL_P4 = {"Sheaf-nogate": dict(gate="ones"), "Sheaf-scalar": dict(scalar_gate=True), "Sheaf-sharedV": dict(shared_V=True),
           "Sheaf-ciframe": dict(mode="ciframe")}


VAR_SETTINGS = {
    "Sheaf-asym": [("PEMS08", 12), ("PEMS08", 96), ("PEMS04", 12), ("PEMS04", 96), ("Weather", 96), ("Solar", 96),
                   ("ECL", 96), ("PEMS03", 12), ("Traffic", 96), ("PEMS07", 12)],
    "Sheaf-dyn": [("PEMS08", 12), ("PEMS08", 96), ("PEMS04", 12), ("PEMS04", 96), ("Weather", 96), ("Solar", 96),
                  ("ECL", 96)],
    "Sheaf-topk": [("PEMS08", 12), ("Solar", 96), ("PEMS04", 12), ("ECL", 96), ("PEMS03", 12), ("Traffic", 96),
                   ("PEMS07", 12)],
}
VAR_GATE = {"Sheaf-asym": "asym", "Sheaf-dyn": "dynamic", "Sheaf-dynal": "dynalign", "Sheaf-topk": "topk"}


def var_cfg(v, ds):
    c = R.hd_cfg("SheafMix", ds)
    c["gate"] = VAR_GATE[v]
    if v == "Sheaf-topk":
        c["topk"] = 32
    return c


def exps_rv_var():
    out = []
    for v, sets in VAR_SETTINGS.items():
        for ds, H in sets:
            out.append(dict(group="rv_var", model=v, ds=ds, H=H, seed=0, lr="auto", H0=HFIRST[ds], cfg=var_cfg(v, ds),
                            lr_model="SheafMix", ref="rv_seeds"))
    # three seeds of the variants on the traffic flow network of the regime analysis
    for v in ("Sheaf-dyn", "Sheaf-asym"):
        for s in (1, 2):
            for H in (12, 96):
                out.append(dict(group="rv_var", model=v, ds="PEMS08", H=H, seed=s, lr="auto", H0=12,
                                cfg=var_cfg(v, "PEMS08"), lr_model="SheafMix", ref="rv_seeds"))
    return out


LIFT_DS = ["Weather", "PEMS08", "Solar", "PEMS04"]


def exps_rv_var2():
    """Input-dependent gates computed from the shared coordinates of each channel, in the settings of the
    input-dependent gates and on every synthetic condition."""
    out = [dict(group="rv_var2", model="Sheaf-dynal", ds=ds, H=H, seed=0, lr="auto", H0=HFIRST[ds],
                cfg=var_cfg("Sheaf-dynal", ds), lr_model="SheafMix", ref="rv_seeds") for ds, H in VAR_SETTINGS["Sheaf-dyn"]]
    return out


def exps_rv_syn4():
    import run_synthetic_ext as RSX
    return [dict(group="rv_syn", model="Sheaf-dynal", cond=c, seed=s) for s in range(3) for c in RSX.CONDS]


def exps_rv_lift():
    """LIFT (LightMTS) with the learning-rate protocol of every other published baseline."""
    out = []
    for ds in LIFT_DS:
        Hs = R.HD_H[ds]
        for lr in R.LR_GRID:
            out.append(dict(group="rv_lift", model="LIFT", ds=ds, H=Hs[0], seed=0, lr=lr, H0=Hs[0], ref="rv_lift"))
        for H in Hs[1:]:
            out.append(dict(group="rv_lift", model="LIFT", ds=ds, H=H, seed=0, lr="auto", H0=Hs[0], ref="rv_lift"))
    return out


def exps_rv_syn():
    import run_synthetic_ext as RSX
    return [dict(group="rv_syn", model=m, cond=c, seed=s) for s in range(3) for c in RSX.CONDS for m in RSX.MODELS]


SYN2_CONDS = ["base", "groups8", "unequal", "multi"]
SYN2_MODELS = {"Sheaf-nogate": dict(gate="ones"), "Sheaf-sharedV": dict(shared_V=True),
               "Sheaf-gsigned": dict(mode="graph", signed=True)}


def exps_rv_syn2():
    """Uniform coupling, one frame for all channels and signed graph diffusion on four synthetic conditions."""
    return [dict(group="rv_syn", model=m, cond=c, seed=s) for s in range(3) for c in SYN2_CONDS for m in SYN2_MODELS]


SYN3_CONDS = ["base", "switch", "multi"]


def exps_rv_syn3():
    """One scalar gate per pair of channels on the conditions with one partition, alternating partitions and two
    overlapping partitions."""
    return [dict(group="rv_syn", model="Sheaf-scalar", cond=c, seed=s) for s in range(3) for c in SYN3_CONDS]


def syn_key(j):
    return f"{j['model']}|{j['cond']}|s{j['seed']}"


def syn_cfg(m):
    if m == "Sheaf-dyn":
        c = dict(R._cfg("SheafMix") or {}); c["gate"] = "dynamic"; return c
    if m == "Sheaf-dynal":
        c = dict(R._cfg("SheafMix") or {}); c["gate"] = "dynalign"; return c
    if m in SYN2_MODELS:
        c = dict(R._cfg("SheafMix") or {}); c.update(SYN2_MODELS[m]); return c
    if m == "Sheaf-scalar":
        c = dict(R._cfg("SheafMix") or {}); c["scalar_gate"] = True; return c
    return R._cfg(m)


GROUPS = {"rv_seeds": exps_rv_seeds, "rv_stgnn": exps_rv_stgnn, "rv_var": exps_rv_var, "rv_syn": exps_rv_syn,
          "rv_lift": exps_rv_lift, "rv_stlong": exps_rv_stlong, "rv_core": exps_rv_core, "rv_ctrl": exps_rv_ctrl,
          "rv_syn2": exps_rv_syn2, "rv_syn3": exps_rv_syn3,
          "rv_var2": exps_rv_var2, "rv_syn4": exps_rv_syn4, "rv_clust": exps_rv_clust,
          "rv_stdir": exps_rv_stdir, "rv_core2": exps_rv_core2}
STORE_OF = {"rv_core": "rv_seeds", "rv_syn2": "rv_syn", "rv_syn3": "rv_syn", "rv_var2": "rv_var", "rv_syn4": "rv_syn",
            "rv_clust": "rv_ctrl", "rv_stdir": "rv_stgnn",
            "rv_core2": "rv_seeds"}


# ------------------------------------------------------------------------------------------------ running
def build(j, C, T=None):
    L, H = j.get("L", 96), j["H"]
    if j["model"] in EB.EXTRA:
        return EB.build_extra(j["model"], j["ds"], L, H, C, T=T)
    if j["model"] in STGNN:
        return build_stgnn(j["model"], j["ds"], L, H, C)
    if j["model"] in ("Sheaf-L12", "CI-L12"):     # SheafMix or the CI backbone on the 12-step input of the graph models
        from sheaf_models import LastSteps
        inner = "SheafMix" if j["model"] == "Sheaf-L12" else "CI"
        return LastSteps(build_ours(inner, 12, H, C, **dict(j.get("cfg") or {})), L, 12)
    if j["model"] in R.OURS or j["model"].startswith("Sheaf-"):
        cfg = dict(j.get("cfg") or {})
        name = j["model"] if j["model"] in R.OURS else "SheafMix"
        return build_ours(name, L, H, C, **cfg)
    return build_baseline(j["model"], j["ds"], L, H, C)


@torch.no_grad()
def perwin_eval(model, split, bs, sheaf=False, dyn=False):
    """Test error of every window (MSE and MAE over horizon and channels) and MSE of every channel; for SheafMix the
    relative size of the first-layer exchange |z' - z| / |z| per window and channel; for input-dependent gates the
    coupling index of every window."""
    model.eval()
    n = split.n
    mse = np.zeros(n, np.float32); mae = np.zeros(n, np.float32); ch = None
    exch, dci, dW = [], [], {}
    hooks = []
    if sheaf and isinstance(model, SheafMix) and model.mixers[0].mode == "sheaf":
        mx = model.mixers[0]
        def hk(mod, inp, out):
            z = inp[0]; r = (out - z).norm(dim=-1) / z.norm(dim=-1).clamp_min(1e-8)
            exch.append(r.numpy().astype(np.float16))
        hooks.append(mx.register_forward_hook(hk))
        if dyn:
            mx.keep_last = True
    pick = set(np.linspace(0, n - 1, 96).astype(int).tolist()) if dyn else set()
    for s in range(0, n, bs):
        idx = np.arange(s, min(n, s + bs))
        b = split.batch(idx); p = model(b)
        d = (p - b["y"]).double()
        mse[idx] = (d ** 2).mean((1, 2)).numpy(); mae[idx] = d.abs().mean((1, 2)).numpy()
        c = (d ** 2).sum((0, 1)); ch = c if ch is None else ch + c
        if dyn:
            mx = model.mixers[0]; Wb = mx._last_W                               # (B, C, C, k)
            a = torch.sigmoid(mx.alpha); deg = Wb.sum(2)
            dci.append((a * deg / (1 + deg)).mean((1, 2)).numpy().astype(np.float32))
            for t, i in enumerate(idx):
                if int(i) in pick:
                    dW[int(i)] = Wb[t].mean(-1).numpy().astype(np.float16)
    for h in hooks: h.remove()
    if dyn: model.mixers[0].keep_last = False
    model.train()
    out = dict(mse=mse, mae=mae, ch_mse=(ch / (n * split.H)).numpy().astype(np.float32))
    if exch: out["exch"] = np.concatenate(exch, 0)
    if dci: out["dyn_ci"] = np.concatenate(dci)
    if dW:
        ks = sorted(dW); out["dyn_idx"] = np.array(ks); out["dyn_W"] = np.stack([dW[k] for k in ks])
    return out


@torch.no_grad()
def raw_eval(model, split, mu, sd, bs):
    """Errors on the original scale, averaged over the horizon and at its 3rd, 6th and 12th step, with the zero
    readings masked as in the papers of the graph models (MAE, RMSE, MAPE), and the unmasked MAE and RMSE."""
    model.eval()
    mu_t, sd_t = torch.from_numpy(mu).double(), torch.from_numpy(sd).double()
    acc = {k: np.zeros(split.H) for k in ("ae", "se", "ape", "cnt", "ae_all", "se_all", "cnt_all")}
    for s in range(0, split.n, bs):
        idx = np.arange(s, min(split.n, s + bs)); b = split.batch(idx)
        p = model(b).double() * sd_t + mu_t; y = b["y"].double() * sd_t + mu_t
        e = p - y; m = (y.abs() > 0.01).double()
        acc["ae"] += (e.abs() * m).sum((0, 2)).numpy(); acc["se"] += (e ** 2 * m).sum((0, 2)).numpy()
        acc["ape"] += (e.abs() / y.abs().clamp_min(0.01) * m).sum((0, 2)).numpy(); acc["cnt"] += m.sum((0, 2)).numpy()
        acc["ae_all"] += e.abs().sum((0, 2)).numpy(); acc["se_all"] += (e ** 2).sum((0, 2)).numpy()
        acc["cnt_all"] += e.shape[0] * e.shape[2]
    model.train()
    out = {}
    for name, sl in (("avg", slice(None)), ("h3", slice(2, 3)), ("h6", slice(5, 6)), ("h12", slice(11, 12))):
        c = acc["cnt"][sl].sum()
        out[f"raw_mae_{name}"] = float(acc["ae"][sl].sum() / c)
        out[f"raw_rmse_{name}"] = float(np.sqrt(acc["se"][sl].sum() / c))
        out[f"raw_mape_{name}"] = float(acc["ape"][sl].sum() / c)
    out["raw_mae_all"] = float(acc["ae_all"].sum() / acc["cnt_all"].sum())
    out["raw_rmse_all"] = float(np.sqrt(acc["se_all"].sum() / acc["cnt_all"].sum()))
    return out


def run_experiment(j, lr, log):
    torch.manual_seed(j["seed"]); np.random.seed(j["seed"])
    L = j.get("L", 96)
    splits = load(j["ds"], L, j["H"])
    C = splits[0].x.shape[1]
    model = build(j, C, T=splits[2].start + len(splits[2].x))
    reg = getattr(model, "reg", None)
    eval_bs = 32 if C > 500 else (64 if C > 100 else 128)
    dyn = (j.get("cfg") or {}).get("gate") in ("dynamic", "dynalign")
    if dyn:
        eval_bs = 16
    budget = dict(R.BUDGET); budget["bs"] = R.BATCH.get(j["ds"], budget["bs"])
    if j.get("ipe"):          # longer schedule: every check, halving and stopping rule kept, more steps between checks
        budget["iters_per_epoch"] = j["ipe"]
    out, model = train_eval(model, splits, lr=lr, seed=j["seed"], eval_bs=eval_bs, reg_fn=reg, log=log,
                            return_model=True, **budget)
    out["lr"] = lr; out["C"] = C
    if j["model"] in EB.EXTRA:
        EB.save_cache(j["ds"])
    if j.get("raw") and out.get("mse") == out.get("mse"):
        import common as CM
        x_, _ = CM._raw(j["ds"]); b1, b2 = CM.borders(j["ds"], len(x_), L)
        mu = x_[b1[0]:b2[0]].mean(0); sd = x_[b1[0]:b2[0]].std(0); sd[sd < 1e-8] = 1.0
        out.update(raw_eval(model, splits[2], mu.astype(np.float64), sd.astype(np.float64), eval_bs))
    if j.get("cfg") is not None:
        out["cfg"] = j["cfg"]
    if out.get("mse") == out.get("mse"):
        pw = perwin_eval(model, splits[2], eval_bs, sheaf=(j["model"] == "SheafMix" and j["seed"] == 0)
                         or j["model"].startswith("Sheaf-"), dyn=dyn)
        os.makedirs(PW, exist_ok=True)
        np.savez_compressed(os.path.join(PW, R.key_of(j).replace("|", "__") + ".npz"), **pw)
        out["mse_pw"] = float(pw["mse"].mean())
    if j["model"] == "SheafMix" and j["seed"] == 0:
        os.makedirs(R.ART, exist_ok=True)
        R.save_artifacts(model, os.path.join(R.ART, R.key_of(j).replace("|", "__") + ".npz"))
    return out


def resolve(j, stores_res):
    """Learning rate (and instance normalisation for the controls) from the reference runs of seed 0 at the first
    horizon, as in the main comparison."""
    if j["group"] == "rv_syn" or j["model"] in STGNN:
        return (1e-3 if j["group"] == "rv_syn" else j["lr"]), None
    return R.resolve_hd(j, stores_res[j["ref"]])


def jkey(j):
    return syn_key(j) if j["group"] == "rv_syn" else R.key_of(j)


def run_groups(groups, name, opts):
    LOGD = os.environ.get("SHEAF_LOGS", os.path.join(RES, "logs")); os.makedirs(LOGD, exist_ok=True)
    logf = open(os.path.join(LOGD, f"{name}.log"), "a")
    def log(s):
        logf.write(s + "\n"); logf.flush()
    stores = {g: Store(os.path.join(RES, f"{STORE_OF.get(g, g)}.json")) for g in set(groups) | {"rv_seeds", "rv_stgnn", "rv_lift"}}
    for st in stores.values():     # interrupted experiments of this process start again
        st._locked(lambda d: {k: v for k, v in d.items() if not (v.get("status") == "running" and v.get("process") == name)})
    while True:
        picked = None; pending = 0
        res_all = {g: st.get() for g, st in stores.items()}
        for g in groups:
            res = res_all[g]
            for j in GROUPS[g]():
                k = jkey(j)
                if k in res:
                    continue
                pending += 1
                rr = resolve(j, res_all)
                if rr is None:
                    continue
                lr, cfg_ = rr
                if cfg_ is not None:
                    j = dict(j, cfg=cfg_)
                if stores[g].start(k, name):
                    picked = (g, j, k, lr); break
            if picked: break
        if picked is None:
            if pending == 0:
                log("finished"); return
            time.sleep(30); continue
        g, j, k, lr = picked
        log(f"[{time.strftime('%H:%M:%S')}] START {g} {k} lr={lr}")
        t0 = time.time()
        try:
            if j["group"] == "rv_syn":
                import run_synthetic_ext as RSX
                out = RSX.run_one_ext(j["model"], j["cond"], j["seed"], syn_cfg(j["model"]))
            else:
                out = run_experiment(j, lr, log)
            out["status"] = "done"
        except Exception as e:
            out = {"status": "error", "err": f"{type(e).__name__}: {e}"[:500], "lr": lr}
            log(traceback.format_exc())
        out["wall"] = time.time() - t0; out["process"] = name
        stores[g].put(k, out)
        log(f"[{time.strftime('%H:%M:%S')}] END   {g} {k} mse={out.get('mse')} val={out.get('val')} "
            f"steps={out.get('steps')} wall={out['wall']:.0f}s {out['status']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("name", nargs="?", default="main")
    a = ap.parse_args()
    run_groups(a.groups.split(","), a.name, None)

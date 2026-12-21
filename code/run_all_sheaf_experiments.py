"""Runner for the SheafMix experiment groups.

usage:  python run_all_sheaf_experiments.py <group>[,<group>...] [--reset]
The result of every experiment is added to ../results_fullval/<group>.json when it finishes, so an interrupted group
continues where it stopped (--reset clears the entries of interrupted experiments).  Sheaf parameters of selected
experiments are saved to ../results_fullval/artifacts/.
"""
import os, sys, json, time, math, argparse, traceback
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, train_eval, Store, ROOT
from sheaf_models import build_ours, SheafMixPilot, SheafMix
from baselines import BASELINES, build_baseline

RES = os.environ.get("SHEAF_RES", os.path.join(ROOT, "results_fullval"))
ART = os.path.join(RES, "artifacts")
HS = [96, 192, 336, 720]
LR_GRID = [3e-3, 1e-3]
BUDGET = dict(iters_per_epoch=250, max_epochs=6, patience=2, bs=32, val_windows=2000)
BATCH = {"Traffic": 16, "PEMS07": 16}  # official iTransformer/PatchTST Traffic scripts also use small batches
OURS = {"SheafMix", "CI", "CI+ID", "Graph", "Attn", "MLPmix", "Sheaf-scalar", "Sheaf-sharedV", "Sheaf-nogate",
        "Sheaf-lowrank", "Sheaf-noortho"}

LOWDIM = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange"]
HIGHDIM = ["Solar", "ECL", "Traffic"]
ALL_DS = LOWDIM + HIGHDIM

# Baselines run per dataset
BASE_LOW = ["DLinear", "RLinear", "FITS", "SparseTSF", "CycleNet", "TQNet", "iTransformer", "SOFTS", "DUET",
            "TSMixer", "PatchTST", "xPatch", "TimeMixer", "TimeKAN", "SegRNN", "PAttn", "TiDE"]
_CHEAP = ["DLinear", "RLinear", "FITS", "SparseTSF", "CycleNet", "TSMixer", "SOFTS"]
BASE_HIGH = {"Solar": _CHEAP + ["TQNet", "iTransformer", "SegRNN", "xPatch"],
             "ECL": _CHEAP + ["TQNet"],
             "Traffic": _CHEAP}
FINAL = os.path.join(ROOT, "configs", "final_config.json")


def ours_cfg():
    """Final configuration of the proposed model and its controls (written after the validation-only design study)."""
    return json.load(open(FINAL)) if os.path.exists(FINAL) else None
MAIN_OURS = ["SheafMix", "CI", "Graph"]


def key_of(j):
    parts = [j["model"], j["ds"], str(j["H"]), f"s{j['seed']}", f"lr{j['lr']}", f"L{j.get('L', 96)}"]
    if j.get("tag"): parts.append(j["tag"])
    return "|".join(parts)


# ------------------------------------------------------------------------------------------------ experiment lists
def exps_design():
    out = []
    variants = {"D-base": {}, "D-k01": dict(kappa0=0.1), "D-lowrank": dict(gate="lowrank"),
                "D-nolin": dict(lin_path=False), "D-pilot": "pilot", "D-CI": dict(mode="ci"),
                "D-lowrank-sharedframe": dict(gate="lowrank", frame_init="shared")}
    for ds in ["ETTh1", "Exchange", "Weather", "Solar", "ECL"]:
        for v, cfg in variants.items():
            out.append(dict(group="design", model="SheafMix" if cfg != "pilot" else "Pilot", ds=ds, H=96, seed=0,
                            lr=1e-3, cfg=cfg, tag=v, eval_test=False))
    return out


def main_models(ds):
    ours = MAIN_OURS if ours_cfg() is not None else []
    if ds in LOWDIM:
        return ours + BASE_LOW
    return ours + BASE_HIGH[ds]


def _cfg(m):
    c = ours_cfg()
    return (c or {}).get(m) if m in OURS else None


def exps_main():
    out = []
    order = ["ETTh1", "ETTh2", "Exchange", "ETTm1", "ETTm2", "Weather", "Solar", "ECL", "Traffic"]
    for ds in order:
        ms = main_models(ds)
        for m in ms:  # lr grid at H=96 first
            for lr in LR_GRID:
                out.append(dict(group="main", model=m, ds=ds, H=96, seed=0, lr=lr, save=(m == "SheafMix"), cfg=_cfg(m)))
        for H in HS[1:]:
            for m in ms:
                out.append(dict(group="main", model=m, ds=ds, H=H, seed=0, lr="auto", save=(m == "SheafMix"), cfg=_cfg(m)))
    return out


def exps_seeds():
    if ours_cfg() is None:
        return []
    out = []
    for s in (1, 2):
        for ds in ["ETTh1", "ETTh2", "Exchange", "ETTm1", "ETTm2", "Weather", "Solar", "ECL"]:
            for H in (HS if ds not in ("Solar", "ECL") else (96, 336)):   # high-dim: two horizons
                for m in ("SheafMix", "CI"):
                    out.append(dict(group="seeds", model=m, ds=ds, H=H, seed=s, lr="auto", cfg=_cfg(m)))
    return out


ABL_DS = ["ETTh1", "Exchange", "ETTm1", "Weather", "Solar", "ECL"]
ABL_VARIANTS = ["CI+ID", "MLPmix", "Attn", "Sheaf-scalar", "Sheaf-sharedV", "Sheaf-nogate", "Sheaf-noortho", "Sheaf-alt",
                "Sheaf-randframe"]


def _variant(v):
    """Ablation variants are the final SheafMix config with one component changed."""
    base = dict(_cfg("SheafMix") or {})
    if v in ("CI+ID", "MLPmix", "Attn"):
        return v, {k: x for k, x in base.items() if k in ("lin_path",)}
    flag = {"Sheaf-scalar": ("scalar_gate", True), "Sheaf-sharedV": ("shared_V", True), "Sheaf-nogate": ("gate", "ones"),
            "Sheaf-noortho": ("ortho", False),
            "Sheaf-alt": ("gate", "dense" if base.get("gate") == "lowrank" else "lowrank"),
            "Sheaf-randframe": ("frame_init", "random")}[v]
    base[flag[0]] = flag[1]
    return "SheafMix", base


def exps_ablation():
    if ours_cfg() is None:
        return []
    out = []
    for ds in ABL_DS:
        for H in ((96,) if ds == "ECL" else (96, 336)):   # ECL: one horizon
            for v in ABL_VARIANTS:
                m, cfg = _variant(v)
                out.append(dict(group="ablation", model=m, ds=ds, H=H, seed=0, lr="auto", lr_model="SheafMix", cfg=cfg,
                                tag=v))
    return out


SENS = {"ETTh1": dict(k=[1, 4, 64], nl=[1, 3], kappa0=[0.1, 10.0], L=[48, 192, 336, 512]),
        "Weather": dict(k=[1, 2, 4, 8, 32, 64], nl=[1, 3, 4], kappa0=[0.01, 0.1, 10.0], L=[48, 192, 336, 512]),
        "Solar": dict(k=[1, 2, 4, 8, 32, 64], nl=[1, 3, 4], kappa0=[0.01, 0.1, 10.0], L=[48, 192, 336, 512]),
        "ECL": dict(k=[4, 64], nl=[1], kappa0=[0.1], L=[192, 336])}


def exps_sens():
    if ours_cfg() is None:
        return []
    out = []
    for ds, grid in SENS.items():
        for name, vals in grid.items():
            for v in vals:
                if name == "L":
                    for m in ("SheafMix", "CI"):
                        out.append(dict(group="sens", model=m, ds=ds, H=96, seed=0, lr="auto", lr_model=m, L=v,
                                        cfg=_cfg(m), tag=f"L={v}"))
                    continue
                cfg = dict(_cfg("SheafMix") or {}); cfg[{"k": "k", "nl": "nl", "kappa0": "kappa0"}[name]] = v
                out.append(dict(group="sens", model="SheafMix", ds=ds, H=96, seed=0, lr="auto", lr_model="SheafMix",
                                cfg=cfg, tag=f"{name}={v}"))
    return out


SCALE_C = [8, 16, 32, 64, 128]


def exps_scale():
    if ours_cfg() is None:
        return []
    out = []
    for C in SCALE_C:
        for sub in range(3):
            ch = sorted(np.random.default_rng(100 + sub).choice(321, C, replace=False).tolist())
            for m in MAIN_OURS:
                out.append(dict(group="scale", model=m, ds="ECL", H=96, seed=0, lr="auto", lr_model=m, cfg=_cfg(m),
                                channels=ch, tag=f"C={C}|sub{sub}"))
    return out


def exps_synthetic():
    if ours_cfg() is None:
        return []
    import run_synthetic as RS
    return [dict(group="synthetic", model=m, ds=f"syn{rho}", H=RS.H, seed=s, lr=1e-3, rho=rho, tag="syn")
            for s in range(3) for rho in RS.RHOS for m in RS.MODELS]


def exps_rcf():
    """Preliminary: orthogonality of channel coupling and periodic modelling (residual cycle forecasting)."""
    if ours_cfg() is None:
        return []
    from common import DATASETS
    out = []
    for ds in ["ETTh1", "ETTm1", "Weather", "Solar", "ECL"]:
        for m in ("SheafMix", "CI"):
            for lr in LR_GRID:
                cfg = dict(_cfg(m) or {}); cfg["cycle"] = DATASETS[ds][2]
                out.append(dict(group="rcf", model=m, ds=ds, H=96, seed=0, lr=lr, cfg=cfg, tag="RCF"))
    return out


# ================================================================== high-dimensional benchmark
HD_DS = ["PEMS08", "Weather", "Solar", "PEMS04", "PEMS03", "ECL", "PEMS07", "Traffic"]
HD_H = {ds: ([12, 24, 48, 96] if ds.startswith("PEMS") else [96, 192, 336, 720]) for ds in HD_DS}
HD_BASE_PEMS = ["DLinear", "RLinear", "FITS", "SparseTSF", "CycleNet", "TSMixer", "SOFTS", "TQNet"]
HD_BASE_EXTRA = {"PEMS08": ["iTransformer", "SegRNN", "xPatch"]}
HD_NORM_ALT = {"Solar": ["CycleNet", "TQNet"]}          # official scripts switch instance normalisation off on Solar


def hd_cfg(m, ds):
    """Final model: SheafMix with the residual cycle component; CI and graph controls share every setting.
    On datasets where the official baselines switch instance normalisation off (Solar, PEMS), RevIN on/off is chosen
    together with the learning rate on the validation set of SheafMix at the first horizon and shared by the controls."""
    from common import DATASETS
    from baselines import NO_REVIN
    c = dict(_cfg(m) or {})
    c["cycle"] = DATASETS[ds][2]; c["revin"] = "auto" if ds in NO_REVIN else True
    return c


def _hd_cands(res, model, ds, H0):
    pre = f"{model}|{ds}|{H0}|s0|lr"
    out = []
    for k, v in res.items():
        if not k.startswith(pre) or "|L96" not in k:
            continue
        rest = k.split("|L96", 1)[1]
        if rest in ("", "|rv0", "|rv1"):
            out.append((k, v))
    return out


def _best(c):
    return min(c, key=lambda kv: kv[1]["val"] if kv[1].get("val") == kv[1].get("val") else 1e9)


def resolve_hd(j, hd_res):
    """Returns (lr, cfg) for an experiment that refers to the hd group, or None if the reference runs are not finished."""
    from baselines import NO_REVIN
    cfg = dict(j["cfg"]) if j.get("cfg") is not None else None
    ds, H0 = j["ds"], j.get("H0", 96)
    lm = j.get("lr_model", j["model"])
    need_sheaf = cfg is not None and cfg.get("revin") == "auto"
    sheaf_best = None
    if need_sheaf or (j["lr"] == "auto" and lm == "SheafMix"):
        c = _hd_cands(hd_res, "SheafMix", ds, H0)
        n_exp = 4 if ds in NO_REVIN else 2
        if len(c) < n_exp or any(v.get("status") != "done" for _, v in c):
            return None
        sheaf_best = _best(c)
    if need_sheaf:
        cfg["revin"] = not sheaf_best[0].endswith("|rv0")
    lr = j["lr"]
    if lr == "auto":
        if lm == "SheafMix":
            lr = sheaf_best[1]["lr"]
        else:
            c = [(k, v) for k, v in _hd_cands(hd_res, lm, ds, H0) if k.endswith("|L96")]
            if len(c) < len(LR_GRID) or any(v.get("status") != "done" for _, v in c):
                return None
            lr = _best(c)[1]["lr"]
    return lr, cfg


def hd_models(ds):
    base = list(HD_NORM_ALT.get(ds, []))
    if ds.startswith("PEMS"):
        base = [b for b in HD_BASE_PEMS if not (ds == "PEMS07" and b == "TQNet")] + HD_BASE_EXTRA.get(ds, [])
    return ["SheafMix", "CI", "Graph"] + base


def exps_hd():
    if ours_cfg() is None:
        return []
    out = []
    from baselines import NO_REVIN
    for ds in HD_DS:
        Hs = HD_H[ds]; ms = hd_models(ds)
        for m in ms:
            for lr in LR_GRID:
                if m == "SheafMix" and ds in NO_REVIN:
                    for rv in (1, 0):
                        c = hd_cfg(m, ds); c["revin"] = bool(rv)
                        out.append(dict(group="hd", model=m, ds=ds, H=Hs[0], seed=0, lr=lr, H0=Hs[0], lr_group="hd",
                                        save=True, cfg=c, tag=f"rv{rv}"))
                    continue
                out.append(dict(group="hd", model=m, ds=ds, H=Hs[0], seed=0, lr=lr, H0=Hs[0], lr_group="hd",
                                save=(m == "SheafMix"), cfg=hd_cfg(m, ds) if m in OURS else None))
        for H in Hs[1:]:
            for m in ms:
                out.append(dict(group="hd", model=m, ds=ds, H=H, seed=0, lr="auto", H0=Hs[0], lr_group="hd",
                                save=(m == "SheafMix"), cfg=hd_cfg(m, ds) if m in OURS else None))
    return out


def exps_hd_seeds():
    if ours_cfg() is None:
        return []
    return [dict(group="hd_seeds", model=m, ds=ds, H=HD_H[ds][0], seed=s, lr="auto", H0=HD_H[ds][0], lr_group="hd",
                 cfg=hd_cfg(m, ds)) for s in (1, 2) for ds in HD_DS for m in ("SheafMix", "CI")]


HD_ABL = [("Weather", 96), ("Weather", 336), ("PEMS08", 12), ("PEMS08", 96), ("Solar", 96), ("ECL", 96)]


def exps_hd_ablation():
    if ours_cfg() is None:
        return []
    out = []
    for ds, H in HD_ABL:
        for v in ABL_VARIANTS:
            m, cfg = _variant(v)
            cfg = dict(cfg); cfg.update({k: x for k, x in hd_cfg("SheafMix", ds).items() if k in ("cycle", "revin")})
            out.append(dict(group="hd_ablation", model=m, ds=ds, H=H, seed=0, lr="auto", H0=HD_H[ds][0], lr_group="hd",
                            lr_model="SheafMix", cfg=cfg, tag=v))
    return out


HD_SENS = {"Weather": dict(k=[1, 4, 64], nl=[1, 3], kappa0=[0.1, 10.0], L=[48, 192, 336, 512]),
           "PEMS08": dict(k=[1, 4, 64], nl=[1, 3], kappa0=[0.1, 10.0], L=[48, 192, 336, 512])}


def exps_hd_sens():
    if ours_cfg() is None:
        return []
    out = []
    for ds, grid in HD_SENS.items():
        H0 = HD_H[ds][0]
        for name, vals in grid.items():
            for v in vals:
                if name == "L":
                    for m in ("SheafMix", "CI"):
                        out.append(dict(group="hd_sens", model=m, ds=ds, H=H0, seed=0, lr="auto", H0=H0, lr_group="hd",
                                        lr_model=m, L=v, cfg=hd_cfg(m, ds), tag=f"L={v}"))
                    continue
                cfg = hd_cfg("SheafMix", ds); cfg[name] = v
                out.append(dict(group="hd_sens", model="SheafMix", ds=ds, H=H0, seed=0, lr="auto", H0=H0, lr_group="hd",
                                lr_model="SheafMix", cfg=cfg, tag=f"{name}={v}"))
    return out


def exps_hd_scale():
    if ours_cfg() is None:
        return []
    out = []
    for C in SCALE_C:
        for sub in range(2):
            ch = sorted(np.random.default_rng(100 + sub).choice(321, C, replace=False).tolist())
            for m in MAIN_OURS:
                out.append(dict(group="hd_scale", model=m, ds="ECL", H=96, seed=0, lr="auto", H0=96, lr_group="hd",
                                lr_model=m, cfg=hd_cfg(m, "ECL"), channels=ch, tag=f"C={C}|sub{sub}"))
    return out


GROUPS = {"hd": exps_hd, "hd_seeds": exps_hd_seeds, "hd_ablation": exps_hd_ablation, "hd_sens": exps_hd_sens,
          "hd_scale": exps_hd_scale, "rcf": exps_rcf, "design": exps_design, "main": exps_main, "seeds": exps_seeds, "ablation": exps_ablation,
          "sens": exps_sens, "scale": exps_scale, "synthetic": exps_synthetic}


def resolve_lr(j, main_res, all_res=None):
    """lr='auto': pick the lr with the lowest validation MSE at the first horizon (seed 0) of the reference group."""
    if j["lr"] != "auto":
        return j["lr"]
    if j.get("lr_group") and all_res is not None:
        main_res = all_res[j["lr_group"]]
    vals = []
    for lr in LR_GRID:
        k = key_of(dict(model=j.get("lr_model", j["model"]), ds=j["ds"], H=j.get("H0", 96), seed=0, lr=lr, L=96))
        r = main_res.get(k)
        if r is None or r.get("status") == "running":
            return None
        v = r.get("val", float("nan"))
        vals.append((v if v == v else float("inf"), lr))
    return min(vals)[1]


# ------------------------------------------------------------------------------------------------ running
def build(j, C):
    L, H = j.get("L", 96), j["H"]
    if j["model"] == "Pilot":
        return SheafMixPilot(L, H, C)
    if j["model"] in OURS:
        cfg = j.get("cfg") or {}
        return build_ours(j["model"], L, H, C, **cfg)
    return build_baseline(j["model"], j["ds"], L, H, C)


def save_artifacts(model, path):
    if not isinstance(model, SheafMix):
        return
    d = {"emb_w": model.emb.weight.detach().numpy().astype(np.float32), "emb_b": model.emb.bias.detach().numpy()}
    for l, mx in enumerate(model.mixers):
        if mx.mode == "sheaf":
            with torch.no_grad():
                d[f"W{l}"] = mx.weights().numpy().astype(np.float16)
                d[f"V{l}"] = mx.bases().numpy().astype(np.float16)
                d[f"alpha{l}"] = float(torch.sigmoid(mx.alpha))
        elif mx.mode == "graph":
            with torch.no_grad():
                d[f"W{l}"] = mx.weights().numpy().astype(np.float16); d[f"alpha{l}"] = float(torch.sigmoid(mx.alpha))
    np.savez_compressed(path, **d)


def run_experiment(j, lr, log):
    if j["group"] == "synthetic":
        import run_synthetic as RS
        return RS.run_one(j["model"], j["rho"], j["seed"], _cfg(j["model"]))
    torch.manual_seed(j["seed"]); np.random.seed(j["seed"])
    L = j.get("L", 96)
    chans = None
    if j.get("channels") is not None:
        chans = j["channels"]
    splits = load(j["ds"], L, j["H"], channels=chans)
    C = splits[0].x.shape[1]
    model = build(j, C)
    reg = getattr(model, "reg", None)
    eval_bs = 32 if C > 500 else (64 if C > 100 else 128)
    budget = dict(BUDGET); budget["bs"] = BATCH.get(j["ds"], budget["bs"])
    out, model = train_eval(model, splits, lr=lr, seed=j["seed"], eval_bs=eval_bs, reg_fn=reg, log=log,
                            return_model=True, eval_test=j.get("eval_test", True), **budget)
    out["lr"] = lr; out["C"] = C
    if j.get("cfg") is not None:
        out["cfg"] = j["cfg"]
    if j.get("save"):
        os.makedirs(ART, exist_ok=True)
        save_artifacts(model, os.path.join(ART, key_of(j).replace("|", "__") + ".npz"))
    return out


def run_groups(groups, name, opts, reset):
    LOGD = os.environ.get("SHEAF_LOGS", os.path.join(ROOT, "logs")); os.makedirs(LOGD, exist_ok=True)
    logf = open(os.path.join(LOGD, f"{name}.log"), "a")
    def log(s):
        logf.write(s + "\n"); logf.flush()
    stores = {g: Store(os.path.join(RES, f"{g}.json")) for g in set(groups) | {"main", "hd"}}
    if reset:
        for g, st in stores.items():
            st._locked(lambda d: {k: v for k, v in d.items() if v.get("status") != "running"})
    while True:
        picked = None; pending = 0
        main_res = stores["main"].get()
        all_res = {"main": main_res, "hd": stores["hd"].get()}
        for g in groups:
            res = stores[g].get()
            for j in GROUPS[g]():
                k = key_of(j)
                if k in res:
                    continue
                pending += 1
                if j.get("lr_group") == "hd":
                    rr = resolve_hd(j, all_res["hd"])
                    if rr is None:
                        continue
                    lr, cfg_ = rr
                    if cfg_ is not None:
                        j = dict(j, cfg=cfg_)
                else:
                    lr = resolve_lr(j, main_res, all_res)
                if lr is None:
                    continue
                if stores[g].start(k, name):
                    picked = (g, j, k, lr); break
            if picked: break
        if picked is None:
            if pending == 0:
                log("finished"); return
            time.sleep(20); continue
        g, j, k, lr = picked
        log(f"[{time.strftime('%H:%M:%S')}] START {g} {k} lr={lr}")
        t0 = time.time()
        try:
            out = run_experiment(j, lr, log)
            out["status"] = "done"
        except Exception as e:
            out = {"status": "error", "err": f"{type(e).__name__}: {e}"[:500], "lr": lr}
            log(traceback.format_exc())
        out["wall"] = time.time() - t0; out["process"] = name
        stores[g].put(k, out)
        log(f"[{time.strftime('%H:%M:%S')}] END   {g} {k} mse={out.get('mse')} val={out.get('val')} "
            f"wall={out['wall']:.0f}s {out['status']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("name", nargs="?", default="main")
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    run_groups(a.groups.split(","), a.name, None, a.reset)

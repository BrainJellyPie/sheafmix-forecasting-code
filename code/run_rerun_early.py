"""Protocol rule: a run whose validation error is lowest at the first validation check is repeated with two further
seeds (same learning rate and settings), and the mean of the three runs is reported. Usage: run_rerun_early.py MODEL DS H SEED"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import run_all_sheaf_experiments as R
from common import Store

model, ds, H, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(1)
hd = Store(os.path.join(R.RES, "hd.json")).get()
H0 = R.HD_H[ds][0]
j = dict(group="hd_rerun", model=model, ds=ds, H=H, seed=seed, lr="auto", H0=H0, lr_group="hd",
         cfg=R.hd_cfg(model, ds) if model in R.OURS else None)
lr, cfg = R.resolve_hd(j, hd)
if cfg is not None: j["cfg"] = cfg
t0 = time.time()
out = R.run_job(j, lr, lambda s: print(s, flush=True))
out["status"] = "done"; out["wall"] = time.time() - t0
st = Store(os.path.join(R.RES, "hd_rerun.json"))
st._locked(lambda d: {**d, f"{model}|{ds}|{H}|s{seed}|lr{lr}|L96": out})
print("RESULT", model, ds, H, seed, lr, round(out["mse"], 4), round(out["mae"], 4), [round(h["val"], 4) for h in out["hist"]], flush=True)

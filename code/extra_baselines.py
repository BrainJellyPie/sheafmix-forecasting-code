"""LIFT (Zhao and Shen, ICLR 2024) in the form of LightMTS, the lightweight forecaster released by its authors.

LightMTS = linear backbone on instance-normalised inputs + the LIFT lead refiner, which estimates for every target
channel its K leading channels, their lead steps and the signs of their correlations from the cross-correlation of
the lookback windows, shifts and sign-corrects the leaders, and fuses them with the backbone forecast through
frequency-domain filters.  The official code is used unchanged; the leaders are estimated with the official routine
on chunks of the batch so that the C x C x L cross-correlation tensor of a whole batch is never held in memory
(identical results).
"""
import os, sys, types, importlib, contextlib
import torch, torch.nn as nn

EXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ext")
_PKGS = ("models", "util", "layers")


@contextlib.contextmanager
def _repo(path):
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in _PKGS}
    for k in saved: del sys.modules[k]
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)
        for k in [k for k in sys.modules if k.split(".")[0] in _PKGS]: del sys.modules[k]
        sys.modules.update(saved)


_LEAD = {}          # dataset -> leaders of every window (the official code also precomputes them once per dataset)
CACHE = os.environ.get("SHEAF_CACHE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))


def _lead_cache(ds, T, C, K):
    if ds not in _LEAD:
        f = os.path.join(CACHE, f"lift_leaders_{ds}_K{K}.pt")
        if os.path.exists(f):
            _LEAD[ds] = torch.load(f)
        else:
            _LEAD[ds] = dict(ids=torch.zeros(T, C, K, dtype=torch.int16), sh=torch.zeros(T, C, K, dtype=torch.int16),
                             r=torch.zeros(T, C, K), have=torch.zeros(T, dtype=torch.bool), new=0)
    return _LEAD[ds]


def save_cache(ds):
    for k, c in _LEAD.items():
        if k == ds and c.get("new", 0) > 0:
            c["new"] = 0
            f = os.path.join(CACHE, f"lift_leaders_{ds}_K{c['ids'].shape[-1]}.pt")
            torch.save(c, f + ".tmp"); os.replace(f + ".tmp", f)


class LIFT(nn.Module):
    def __init__(self, L, H, C, leader_num=4, state_num=8, temperature=1.0, chunk=4, ds=None, T=None):
        super().__init__()
        with _repo(os.path.join(EXT, "LIFT")):
            LM = importlib.import_module("models.LightMTS")
            LE = importlib.import_module("util.lead_estimate")
            LI = importlib.import_module("models.LIFT")
        cfg = types.SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, in_dim=1, leader_num=leader_num,
                                    state_num=state_num, temperature=temperature, local_rank=-1)
        self.net = LM.Model(cfg)
        self._est, self._norm = LE.estimate_indicator, LI.instance_norm
        self.K, self.chunk, self.ds, self.T = self.net.K, chunk, ds, T

    def leaders(self, x, ab=None):
        """Leading channels, lead steps and correlations of every window, from the official estimator."""
        xn, _, _ = self._norm(x.permute(0, 2, 1), -1)                 # as inside LightMTS.forward
        if ab is None or self.ds is None:
            out = [self._est(xn[s:s + self.chunk], self.K) for s in range(0, xn.shape[0], self.chunk)]
            return [torch.cat(t) for t in zip(*out)]
        c = _lead_cache(self.ds, self.T, xn.shape[1], self.K)
        miss = (~c["have"][ab]).nonzero().flatten()
        for s in range(0, len(miss), self.chunk):
            sel = miss[s:s + self.chunk]
            a, b_, r = self._est(xn[sel], self.K)
            c["ids"][ab[sel]] = a.to(torch.int16); c["sh"][ab[sel]] = b_.to(torch.int16); c["r"][ab[sel]] = r
            c["have"][ab[sel]] = True; c["new"] += len(sel)
        return c["ids"][ab].long(), c["sh"][ab].long(), c["r"][ab]

    def forward(self, b):
        x = b["x"]                                                    # (B, L, C)
        with torch.no_grad():
            ids, sh, r = self.leaders(x, b.get("abs"))
        return self.net(x, ids, sh, r)


EXTRA = {"LIFT": LIFT}


def build_extra(name, ds, L, H, C, T=None):
    return EXTRA[name](L, H, C, ds=ds, T=T)

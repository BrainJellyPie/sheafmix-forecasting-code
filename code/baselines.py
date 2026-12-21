"""Adapters around the official baseline implementations (cloned from GitHub, see ext/).

Every baseline keeps its official architecture code; only hyper-parameters are set here.  All models
share one capacity cap (d_model <= 128, d_ff <= 256, <= 2 encoder layers), which is also the size of
the proposed model; values below the cap are taken from the official ETT/Weather scripts.
"""
import os, sys, importlib, types, contextlib, torch, torch.nn as nn

EXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ext")
_PKGS = ("layers", "models", "utils", "ts_benchmark")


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


_CACHE = {}


def _cls(repo, module, attr="Model"):
    key = (repo, module, attr)
    if key not in _CACHE:
        with _repo(os.path.join(EXT, repo)):
            _CACHE[key] = getattr(importlib.import_module(module), attr)
    return _CACHE[key]


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # device argument of the library models
TSLIB_DEFAULTS = dict(task_name="long_term_forecast", seq_len=96, label_len=48, pred_len=96, enc_in=7, dec_in=7, c_out=7,
                      d_model=128, n_heads=8, e_layers=2, d_layers=1, d_ff=256, moving_avg=25, factor=3, distil=True,
                      dropout=0.1, embed="timeF", activation="gelu", channel_independence=1, decomp_method="moving_avg",
                      use_norm=1, down_sampling_layers=0, down_sampling_window=1, down_sampling_method=None, seg_len=96,
                      top_k=5, num_kernels=6, freq="h", features="M", num_class=1, patch_len=16, expand=2, d_conv=4,
                      batch_size=32, use_amp=False, device=DEV, alpha=0.1, top_p=0.5, pos=1,
                      output_attention=False, individual=False, d_core=64, fc_dropout=0.1)


class Wrap(nn.Module):
    """Uniform call: model(batch) -> (B, H, C)."""

    def __init__(self, net, kind, H):
        super().__init__(); self.net, self.kind, self.H = net, kind, H
        self.extra_loss = None

    def forward(self, b):
        x = b["x"]
        if self.kind == "tslib":
            B, _, C = x.shape
            dec = torch.cat([b["ylab"][:, :48], torch.zeros(B, self.H, C)], 1)
            y = self.net(x, b["xm"], dec, b["ym"])
        elif self.kind == "x":
            y = self.net(x)
        elif self.kind == "fits":
            y = self.net(x)[0]
        elif self.kind == "rlinear":
            y = self.net(x, torch.zeros(x.shape[0], self.H, x.shape[2]))[0]
        elif self.kind == "cycle":
            y = self.net(x, b["cyc"])
        elif self.kind == "duet":
            y, imp = self.net(x)
            self.extra_loss = imp if self.training else None
        if isinstance(y, tuple):
            y = y[0]
        return y[:, -self.H:, :]

    def reg(self):
        return self.extra_loss if self.extra_loss is not None else 0.0


def _ns(**kw):
    d = dict(TSLIB_DEFAULTS); d.update(kw); return types.SimpleNamespace(**d)


PEMS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")
PERIOD = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 4, "ETTm2": 4, "Weather": 4, "Exchange": 4, "ECL": 24, "Traffic": 24, "Solar": 4,
          **{p: 12 for p in PEMS}}
BASE_T = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96, "Weather": 144, "Exchange": 7, "ECL": 24, "Traffic": 24, "Solar": 144,
          **{p: 288 for p in PEMS}}
CYCLE = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96, "Weather": 144, "Exchange": 7, "ECL": 168, "Traffic": 168, "Solar": 144,
         **{p: 288 for p in PEMS}}
# instance normalisation switched off where the official CycleNet / TQNet / SOFTS scripts switch it off
NO_REVIN = ("Solar",) + PEMS


def _revin_cycle(ds, L, H, C):        # CycleNet, TQNet official scripts: use_revin 0 on Solar and PEMS
    return 0 if ds in NO_REVIN else 1


def _norm_softs(ds, L, H, C):         # SOFTS official scripts: use_norm 0 on PEMS03/04/07, PEMS08 only for H = 96
    if ds in ("PEMS03", "PEMS04", "PEMS07"): return 0
    if ds == "PEMS08": return 1 if H <= 48 else 0
    return 1


def _norm_itr(ds, L, H, C):           # iTransformer shares the SOFTS code base; same PEMS rule
    return _norm_softs(ds, L, H, C)

# name -> (family, builder(ds, L, H, C) -> Wrap)
def _tslib(module, kind="tslib", **cfg):
    def build(ds, L, H, C):
        M = _cls("tslib", f"models.{module}")
        c = {k: (v(ds, L, H, C) if callable(v) else v) for k, v in cfg.items()}
        return Wrap(M(_ns(seq_len=L, pred_len=H, enc_in=C, dec_in=C, c_out=C, **c)), kind, H)
    return build


def _ext(repo, module, kind, attr="Model", **cfg):
    def build(ds, L, H, C):
        M = _cls(repo, module, attr)
        c = dict(cfg)
        for k, v in list(c.items()):
            if callable(v): c[k] = v(ds, L, H, C)
        return Wrap(M(_ns(seq_len=L, pred_len=H, enc_in=C, dec_in=C, c_out=C, channel=C, **c)), kind, H)
    return build


BASELINES = {
    # ---- channel-dependent / channel-mixing
    "iTransformer": ("CD", _tslib("iTransformer", d_model=128, d_ff=256, e_layers=2, n_heads=8, use_norm=_norm_itr)),
    "SOFTS": ("CD", _ext("SOFTS", "models.SOFTS", "tslib", d_model=128, d_core=64, d_ff=256, e_layers=2, use_norm=_norm_softs)),
    "TQNet": ("CD", _ext("TQNet", "models.TQNet", "cycle", model_type="mlp", d_model=256, use_revin=_revin_cycle, dropout=0.1,
                         cycle=lambda ds, L, H, C: CYCLE[ds])),
    "DUET": ("CD", _ext("DUET", "ts_benchmark.baselines.duet.models.duet_model", "duet", attr="DUETModel",
                        CI=1, d_model=128, d_ff=256, e_layers=2, n_heads=8, k=2, num_experts=4, noisy_gating=True,
                        hidden_size=256, patch_len=48, norm=True, horizon=lambda ds, L, H, C: H, output_attention=0)),
    "TimeFilter": ("CD", _tslib("TimeFilter", d_model=128, d_ff=256, e_layers=2, n_heads=8, patch_len=16, alpha=0.1, top_p=0.5, pos=1)),
    "Crossformer": ("CD", _tslib("Crossformer", d_model=64, d_ff=128, e_layers=2, n_heads=4)),
    "TSMixer": ("CD", _tslib("TSMixer", d_model=128, e_layers=2)),
    "TimesNet": ("CD", _tslib("TimesNet", d_model=32, d_ff=64, e_layers=2, top_k=5, num_kernels=6)),
    # ---- channel-independent
    "DLinear": ("CI", _tslib("DLinear", moving_avg=25)),
    "RLinear": ("CI", _ext("RTSF", "models.RLinear", "rlinear", individual=False, rev=True, drop=0.0)),
    "FITS": ("CI", _ext("FITS", "models.FITS", "fits", individual=False,
                       cut_freq=lambda ds, L, H, C: min(int(L // BASE_T[ds] + 1) * 6 + 10, L // 2))),
    "SparseTSF": ("CI", _ext("SparseTSF", "models.SparseTSF", "x", model_type="linear", d_model=128,
                             period_len=lambda ds, L, H, C: PERIOD[ds])),
    "CycleNet": ("CI", _ext("CycleNet", "models.CycleNet", "cycle", model_type="mlp", d_model=256, use_revin=_revin_cycle,
                            cycle=lambda ds, L, H, C: CYCLE[ds])),
    "PatchTST": ("CI", _tslib("PatchTST", d_model=64, d_ff=128, e_layers=2, n_heads=4)),
    "xPatch": ("CI", _ext("xPatch", "models.xPatch", "x", ma_type="ema", alpha=0.3, beta=0.3, patch_len=16, stride=8,
                          padding_patch="end", revin=1)),
    "TimeMixer": ("CI", _tslib("TimeMixer", d_model=16, d_ff=32, e_layers=2, down_sampling_layers=3,
                               down_sampling_window=2, down_sampling_method="avg", channel_independence=1)),
    "TimeKAN": ("CI", _ext("TimeKAN", "models.TimeKAN", "tslib", d_model=16, d_ff=32, e_layers=2, down_sampling_layers=1,
                           down_sampling_window=2, begin_order=0, use_future_temporal_feature=0, channel_independence=1)),
    "SegRNN": ("CI", _tslib("SegRNN", d_model=128, dropout=0.1, seg_len=lambda ds, L, H, C: 12 if ds in PEMS else 24)),
    "PAttn": ("CI", _tslib("PAttn", d_model=128, d_ff=256, n_heads=8)),
    "TiDE": ("CI", _tslib("TiDE", d_model=128, d_ff=128, e_layers=2, d_layers=2, dropout=0.3)),
    "WPMixer": ("CI", _tslib("WPMixer", d_model=128, patch_len=16, dropout=0.1)),
}


def build_baseline(name, ds, L, H, C):
    return BASELINES[name][1](ds, L, H, C)

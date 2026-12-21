"""Spatial-temporal graph baselines on the PEMS benchmarks, built from the code of their original releases.

DCRNN (chnsh/DCRNN_PyTorch), STGCN (hazdzz/STGCN, Chebyshev graph convolution), Graph WaveNet (nnzhan/Graph-WaveNet),
AGCRN (LeiBAI/AGCRN) and MTGNN (nnzhan/MTGNN).  Each model keeps its official architecture and hyperparameters and
its standard input of the last 12 steps (one hour at 5-minute sampling).  The windows, forecast targets, normalization,
loss and training budget are those of every other model in the study, so all models are scored on the same test
windows.  DCRNN, STGCN and Graph WaveNet receive the road graph of the benchmark (Gaussian kernel of road distance);
AGCRN, MTGNN and Graph WaveNet learn an adaptive graph from data.
"""
import os, sys, types, importlib, logging, contextlib
import numpy as np, pandas as pd, torch, torch.nn as nn
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "ext")
DATA_DIR = os.environ.get("SHEAF_DATA", os.path.join(ROOT, "data"))
LIN = 12           # standard input length of the spatial-temporal graph models
STEPS_PER_DAY = 288
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # device argument of the release constructors
# normalization of the releases: DCRNN, Graph WaveNet, MTGNN and AGCRN standardize all sensors with one mean and one
# standard deviation of the training data; STGCN standardizes every sensor separately, as the shared pipeline does
GLOBAL_SCALE = {"DCRNN", "GWNet", "MTGNN", "AGCRN", "GWNet-dir"}


def release_scale(ds, C, glob):
    """Affine map from the per-channel standardized values of the shared pipeline to the scale of the release:
    x_release = a * x + c, with a = sd_c / sd and c = (mu_c - mu) / sd for one global mean mu and deviation sd of the
    training data (identity for per-channel releases)."""
    if not glob:
        return torch.ones(C), torch.zeros(C)
    from common import _raw, borders
    x, _ = _raw(ds)
    b1, b2 = borders(ds, len(x), 96)
    tr = x[b1[0]:b2[0]].astype(np.float64)
    mu_c = tr.mean(0); sd_c = tr.std(0); sd_c[sd_c < 1e-8] = 1.0
    mu, sd = tr.mean(), tr.std()
    return torch.tensor(sd_c / sd, dtype=torch.float32), torch.tensor((mu_c - mu) / sd, dtype=torch.float32)


def road_adjacency(ds, n, directed=False):
    """Weighted road graph from the distance edge list: w = exp(-(d / sigma)^2), sigma = std of distances, with
    self-loops (the convention of the DCRNN/Graph WaveNet sensor graphs). The lists hold one entry per connected
    sensor pair. directed=False uses the symmetric form, directed=True keeps the orientation of the lists, whose first
    sensor leads the second in most entries on PEMS04 and PEMS08."""
    e = pd.read_csv(os.path.join(DATA_DIR, "pems", f"{ds}_adj.csv"))
    d = e["cost"].to_numpy(float); sig = d.std() if d.std() > 0 else 1.0
    A = np.zeros((n, n), np.float32)
    w = np.exp(-(d / sig) ** 2)
    A[e["from_id"].to_numpy(), e["to_id"].to_numpy()] = w
    if not directed:
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1.0)
    return A


@contextlib.contextmanager
def _path(p):
    sys.path.insert(0, p)
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in ("model", "util", "layer", "net", "lib")}
    for k in saved: del sys.modules[k]
    try:
        yield
    finally:
        sys.path.remove(p)
        for k in [k for k in sys.modules if k.split(".")[0] in ("model", "util", "layer", "net", "lib")]: del sys.modules[k]
        sys.modules.update(saved)


def _features(b, with_tod, sc=None):
    """Last 12 steps of the window, as (B, T, N, F) with F = value [, time of day], on the scale of the release."""
    x = b["x"][:, -LIN:, :]                                   # (B, T, N)
    if sc is not None:
        x = x * sc[0] + sc[1]
    feats = [x]
    if with_tod:
        L = b["x"].shape[1]
        t0 = b["cyc"].view(-1, 1) + (L - LIN) + torch.arange(LIN)  # cycle phase of each input step
        tod = ((t0 % STEPS_PER_DAY).float() / STEPS_PER_DAY)[..., None].expand_as(x)
        feats.append(tod)
    return torch.stack(feats, -1)


class _Release(nn.Module):
    def set_scale(self, a, c):
        self.register_buffer("sa", a); self.register_buffer("sc", c)

    def sc_(self):
        return (self.sa, self.sc)

    def back(self, y):                                        # release scale -> shared per-channel scale
        return (y - self.sc) / self.sa


# --------------------------------------------------------------------------------------------- Graph WaveNet
def _asym_adj(A):
    d = A.sum(1); d[d == 0] = 1.0
    return (A / d[:, None]).astype(np.float32)


class GWNet(_Release):
    def __init__(self, ds, H, C, directed=False):
        super().__init__()
        with _path(os.path.join(EXT, "GWN")):
            M = importlib.import_module("model").gwnet
        A = road_adjacency(ds, C, directed=directed)
        sup = [torch.tensor(_asym_adj(A)), torch.tensor(_asym_adj(A.T))]   # double transition (official default)
        self.net = M(DEV, C, dropout=0.3, supports=sup, gcn_bool=True, addaptadj=True, aptinit=None,
                     in_dim=2, out_dim=H, residual_channels=32, dilation_channels=32, skip_channels=256,
                     end_channels=512)
        self.H = H
        # the release builds some 1x1 and (1, 2) convolutions as nn.Conv1d on 4-D tensors, which current PyTorch
        # rejects; replace them by the nn.Conv2d with the same weights, which computes exactly the same map
        for lst in (self.net.gate_convs, self.net.residual_convs, self.net.skip_convs):
            for i, c in enumerate(lst):
                if isinstance(c, nn.Conv1d):
                    c2 = nn.Conv2d(c.in_channels, c.out_channels, c.weight.shape[2:], dilation=(1, c.dilation[-1]),
                                   bias=c.bias is not None)
                    with torch.no_grad():
                        c2.weight.copy_(c.weight.view_as(c2.weight))
                        if c.bias is not None: c2.bias.copy_(c.bias)
                    lst[i] = c2

    def forward(self, b):
        x = _features(b, True, self.sc_()).permute(0, 3, 2, 1)  # (B, F, N, T)
        y = self.net(x)                                       # (B, H, N, 1)
        return self.back(y[..., -1])


# --------------------------------------------------------------------------------------------- MTGNN
class MTGNN(_Release):
    def __init__(self, ds, H, C):
        super().__init__()
        with _path(os.path.join(EXT, "MTGNN")):
            M = importlib.import_module("net").gtnet
        self.net = M(True, True, 2, C, DEV, dropout=0.3, subgraph_size=min(20, C), node_dim=40,
                     dilation_exponential=1, conv_channels=32, residual_channels=32, skip_channels=64, end_channels=128,
                     seq_length=LIN, in_dim=2, out_dim=H, layers=3, propalpha=0.05, tanhalpha=3, layer_norm_affline=True)

    def forward(self, b):
        x = _features(b, True, self.sc_()).permute(0, 3, 2, 1)
        return self.back(self.net(x)[..., -1])


# --------------------------------------------------------------------------------------------- AGCRN
AGCRN_EMBED = {"PEMS08": 2, "PEMS04": 10}          # node-embedding size of the release configurations

class AGCRN(_Release):
    def __init__(self, ds, H, C):
        super().__init__()
        with _path(os.path.join(EXT, "AGCRN")):
            M = importlib.import_module("model.AGCRN").AGCRN
        a = types.SimpleNamespace(num_nodes=C, input_dim=1, rnn_units=64, output_dim=1, horizon=H, num_layers=2,
                                  default_graph=True, embed_dim=AGCRN_EMBED.get(ds, 10), cheb_k=2)
        self.net = M(a)
        for p in self.net.parameters():            # official initialisation
            if p.dim() > 1: nn.init.xavier_uniform_(p)
            else: nn.init.uniform_(p)

    def forward(self, b):
        x = _features(b, False, self.sc_())                    # (B, T, N, 1)
        return self.back(self.net(x, None)[..., 0])            # (B, H, N)


# --------------------------------------------------------------------------------------------- STGCN
class STGCN(_Release):
    def __init__(self, ds, H, C):
        super().__init__()
        with _path(os.path.join(EXT, "STGCN")):
            models = importlib.import_module("model.models"); utility = importlib.import_module("script.utility")
        A = road_adjacency(ds, C); np.fill_diagonal(A, 0.0)
        gso = utility.calc_gso(sp.csc_matrix(A), "sym_norm_lap").toarray()
        # rescaled Laplacian 2L/lmax - I of the release (calc_chebynet_gso); lmax is taken from the dense symmetric
        # eigenvalue routine, since the iterative sparse solver of the release fails to converge on some road graphs
        lmax = float(np.linalg.eigvalsh(0.5 * (gso + gso.T)).max())
        I = np.eye(C)
        gso = (gso - I if lmax >= 2 else 2.0 * gso / lmax - I).astype(np.float32)
        a = types.SimpleNamespace(Kt=3, Ks=3, n_his=LIN, act_func="glu", graph_conv_type="cheb_graph_conv",
                                  gso=torch.from_numpy(gso), enable_bias=True, droprate=0.5)
        blocks = [[1], [64, 16, 64], [64, 16, 64], [128, 128], [H]]
        self.net = models.STGCNChebGraphConv(a, blocks, C)

    def forward(self, b):
        x = _features(b, False, self.sc_()).permute(0, 3, 1, 2)  # (B, 1, T, N)
        return self.back(self.net(x)[:, :, 0, :])              # (B, H, N)


# --------------------------------------------------------------------------------------------- DCRNN
class DCRNN(_Release):
    def __init__(self, ds, H, C, directed=False):
        super().__init__()
        stub = "tensorflow" not in sys.modules
        if stub:   # lib/utils.py of the release imports tensorflow for its TF summaries only; the PyTorch path never uses it
            sys.modules["tensorflow"] = types.ModuleType("tensorflow")
        try:
            with _path(os.path.join(EXT, "DCRNN")):
                M = importlib.import_module("model.pytorch.dcrnn_model").DCRNNModel
        finally:
            if stub: sys.modules.pop("tensorflow", None)
        A = road_adjacency(ds, C, directed=directed)
        # curriculum (scheduled sampling): the release decays teacher forcing over its long schedule (cl_decay_steps =
        # 2000 of many thousand steps); the decay is compressed to the shared budget so that the decoder is trained
        # on its own predictions before training ends
        kw = dict(max_diffusion_step=2, cl_decay_steps=200, filter_type="dual_random_walk", horizon=H, input_dim=2,
                  l1_decay=0, num_nodes=C, num_rnn_layers=2, output_dim=1, rnn_units=64, seq_len=LIN,
                  use_curriculum_learning=True)
        self.net = M(A, logging.getLogger("dcrnn"), **kw)
        self.H, self.C, self.seen = H, C, 0
        # the five diffusion supports are tiny (C x C); multiplying them as dense matrices gives the same result as
        # the release's sparse products and is faster
        for m in self.net.modules():
            if hasattr(m, "_supports"):
                m._supports = [s_.to_dense() if s_.is_sparse else s_ for s_ in m._supports]
        self._dense_mm = True

    def forward(self, b):
        x = _features(b, True, self.sc_())                     # (B, T, N, 2)
        B = x.shape[0]
        inp = x.permute(1, 0, 2, 3).reshape(LIN, B, self.C * 2)
        if self.training:
            lab = (b["y"] * self.sa + self.sc).permute(1, 0, 2)  # (H, B, N): teacher forcing with curriculum (official)
            out = self.net(inp, lab, self.seen); self.seen += 1
        else:
            out = self.net(inp)
        return self.back(out.reshape(self.H, B, self.C).permute(1, 0, 2))


STGNN = {"DCRNN": DCRNN, "STGCN": STGCN, "GWNet": GWNet, "AGCRN": AGCRN, "MTGNN": MTGNN}
STGNN["GWNet-dir"] = lambda ds, H, C: GWNet(ds, H, C, directed=True)      # road graph in the direction of the lists


def build_stgnn(name, ds, L, H, C):
    m = STGNN[name](ds, H, C)
    m.set_scale(*release_scale(ds, C, name in GLOBAL_SCALE))
    if name == "DCRNN":
        with torch.no_grad():                                  # DCRNN creates its parameters lazily on the first call
            dummy = dict(x=torch.zeros(2, L, C), y=torch.zeros(2, H, C), cyc=torch.zeros(2, dtype=torch.long))
            m.eval(); m(dummy); m.train()
    return m

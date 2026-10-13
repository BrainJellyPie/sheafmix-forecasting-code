"""SheafMix: learned cellular sheaves over channels for multivariate forecasting, plus controlled variants.

Backbone (shared by all variants):
    RevIN -> series embedding z_i = W_e x_i + b  (L -> d, shared) ->
    [ channel-mixing operator  ->  z <- z + FFN(LN(z)) ] x n_layers -> head (d -> H)  (+ linear path L -> H)
Only the channel-mixing operator differs between variants.

Sheaf operator (mode="sheaf"):
    node stalk R^d, edge stalk R^k, restriction map F_{i<e} = diag(w_e)^{1/2} V_i with V_i in St(k, d)
    (orthonormal rows, obtained by QR), edge weights w_e in [0,1]^k (one per shared coordinate).
    Shared coordinates p_i = V_i z_i;  normalised (lazy random-walk) sheaf Laplacian step
        p_i <- p_i + a * sum_j w_ij (p_j - p_i) / (1 + sum_j w_ij)        (per coordinate r)
        z_i <- z_i + V_i^T (p_i_new - p_i)                                  (private part untouched)
    w = 0  -> channel independence;  V = I, k = d, scalar w  -> ordinary graph diffusion (full dependence).
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class RevIN(nn.Module):
    def norm(self, x):
        mu = x.mean(1, keepdim=True).detach()
        sd = torch.sqrt(torch.var(x, 1, keepdim=True, unbiased=False) + 1e-5).detach()
        return (x - mu) / sd, (mu, sd)

    def denorm(self, y, st):
        return y * st[1] + st[0]


def logit(p):
    return math.log(p / (1 - p))


class Mixer(nn.Module):
    """Channel-mixing operators acting on z (B, C, d)."""

    def __init__(self, C, d, k=16, mode="sheaf", gate="dense", gate_rank=8, kappa0=1.0, ortho=True,
                 shared_V=False, scalar_gate=False, heads=4, alpha0=0.0, frame_init="random"):
        super().__init__()
        self.C, self.d, self.k, self.mode, self.gate, self.ortho = C, d, k, mode, gate, ortho
        self.shared_V, self.scalar_gate = shared_V, scalar_gate
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        th0 = logit(min(max(kappa0 / max(C - 1, 1), 1e-4), 0.5))  # initial total coupling sum_j w_ij ~ kappa0
        self.register_buffer("offdiag", 1 - torch.eye(C))
        kk = 1 if scalar_gate else k
        if mode == "sheaf":
            nV = 1 if shared_V else C
            self.frame_init = frame_init
            if frame_init == "shared" and not shared_V:
                # all frames start identical (V_i = V_0 + D_i, D_i = 0): permutation-equivariant at initialisation
                self.V0 = nn.Parameter(torch.randn(1, k, d) / math.sqrt(d))
                self.V = nn.Parameter(torch.zeros(nV, k, d))
            else:
                self.V = nn.Parameter(torch.randn(nV, k, d) / math.sqrt(d))
            if gate == "dense":
                self.theta = nn.Parameter(torch.full((C, C, kk), th0))
            elif gate == "lowrank":
                self.U = nn.Parameter(torch.randn(kk, C, gate_rank) * 0.1)
                self.b = nn.Parameter(torch.full((kk,), th0))
            elif gate == "ones":
                pass
        elif mode == "graph":
            self.theta = nn.Parameter(torch.full((C, C), th0))
        elif mode == "attn":
            self.ln = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        elif mode == "mlpmix":
            self.ln = nn.LayerNorm(d)
            hid = max(16, min(4 * C, 256))
            self.mix = nn.Sequential(nn.Linear(C, hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid, C))
        elif mode == "ciid":
            self.idemb = nn.Parameter(torch.zeros(C, d))

    # ---------------------------------------------------------------- sheaf quantities (also used for analysis)
    def bases(self):
        V = self.V + self.V0 if hasattr(self, "V0") else self.V
        if self.ortho:
            Q, R = torch.linalg.qr(V.transpose(1, 2))  # (nV, d, k)
            Q = Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2)).unsqueeze(1)
            V = Q.transpose(1, 2)
        return V  # (nV, k, d)

    def weights(self):
        if self.mode == "graph":
            th = 0.5 * (self.theta + self.theta.T)
            return torch.sigmoid(th) * self.offdiag  # (C, C)
        if self.gate == "dense":
            th = 0.5 * (self.theta + self.theta.transpose(0, 1))
        elif self.gate == "lowrank":
            th = torch.einsum("rim,rjm->ijr", self.U, self.U) / math.sqrt(self.U.shape[-1]) + self.b
        else:  # "ones": every shared coordinate fully coupled
            return self.offdiag[..., None].expand(self.C, self.C, self.k)
        W = torch.sigmoid(th) * self.offdiag[..., None]
        return W.expand(self.C, self.C, self.k) if self.scalar_gate else W  # (C, C, k)

    def forward(self, z):
        if self.mode == "ci":
            return z
        if self.mode == "ciid":
            return z + self.idemb
        if self.mode == "attn":
            h = self.ln(z); return z + self.att(h, h, h, need_weights=False)[0]
        if self.mode == "mlpmix":
            return z + self.mix(self.ln(z).transpose(1, 2)).transpose(1, 2)
        a = torch.sigmoid(self.alpha)
        if self.mode == "graph":
            W = self.weights(); deg = W.sum(1)
            agg = torch.einsum("ij,bjd->bid", W, z) - deg[None, :, None] * z
            return z + a * agg / (1.0 + deg)[None, :, None]
        V = self.bases()
        if V.shape[0] == 1:
            P = torch.einsum("kd,bcd->bck", V[0], z)
        else:
            P = torch.einsum("ckd,bcd->bck", V, z)  # shared coordinates (B, C, k)
        W = self.weights(); deg = W.sum(1)  # (C, k)
        agg = torch.einsum("ijk,bjk->bik", W, P) - deg[None] * P
        dP = a * agg / (1.0 + deg)[None]
        if V.shape[0] == 1:
            return z + torch.einsum("kd,bck->bcd", V[0], dP)
        return z + torch.einsum("ckd,bck->bcd", V, dP)


class SheafMix(nn.Module):
    def __init__(self, L, H, C, d=128, k=16, nl=2, mode="sheaf", dropout=0.1, lin_path=True, l1=0.0, cycle=0, revin=True,
                 **mix_kw):
        super().__init__()
        self.rev = RevIN(); self.nl, self.l1, self.mode, self.use_revin = nl, l1, mode, revin
        self.cycle, self.L, self.H = cycle, L, H
        if cycle > 0:  # optional residual cycle forecasting (CycleNet-style learned periodic component), in RevIN space
            self.Q = nn.Parameter(torch.zeros(cycle, C))
        self.emb = nn.Linear(L, d)
        self.mixers = nn.ModuleList([Mixer(C, d, k=k, mode=mode, **mix_kw) for _ in range(nl)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                                nn.Linear(2 * d, d)) for _ in range(nl)])
        self.head = nn.Linear(d, H)
        self.lin = nn.Linear(L, H) if lin_path else None

    def forward(self, b):
        x = b["x"] if isinstance(b, dict) else b
        xn, st = self.rev.norm(x) if self.use_revin else (x, None)
        if self.cycle > 0:
            c0 = b["cyc"].view(-1, 1)
            xn = xn - self.Q[(c0 + torch.arange(self.L)) % self.cycle]
        xt = xn.transpose(1, 2)
        z = self.emb(xt)
        for mix, ffn in zip(self.mixers, self.ffn):
            z = mix(z); z = z + ffn(z)
        y = self.head(z)
        if self.lin is not None:
            y = y + self.lin(xt)
        y = y.transpose(1, 2)
        if self.cycle > 0:
            y = y + self.Q[(c0 + self.L + torch.arange(self.H)) % self.cycle]
        return self.rev.denorm(y, st) if self.use_revin else y

    def reg(self):
        if self.l1 <= 0 or self.mode not in ("sheaf", "graph"):
            return 0.0
        return self.l1 * sum(m.weights().mean() for m in self.mixers)


class SheafMixPilot(nn.Module):
    """Earlier reference implementation, kept for parity checks."""

    def __init__(self, L, H, C, d=128, k=16, nl=2, mode="sheaf", dropout=0.1, **kw):
        super().__init__(); self.rev = RevIN(); self.mode, self.C, self.k, self.nl = mode, C, k, nl
        self.emb = nn.Linear(L, d)
        self.V = nn.Parameter(torch.randn(nl, C, k, d) / math.sqrt(d))
        self.gate = nn.Parameter(torch.full((nl, C, C, k), -1.0))
        self.w = nn.Parameter(torch.full((nl, C, C), -1.0))
        self.alpha = nn.Parameter(torch.full((nl,), -1.0))
        self.mlp = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                                nn.Linear(2 * d, d)) for _ in range(nl)])
        self.head = nn.Linear(d, H)
        self.register_buffer("offdiag", 1 - torch.eye(C))

    def diffuse(self, z, l):
        if self.mode == "ci":
            return z
        a = torch.sigmoid(self.alpha[l])
        if self.mode == "graph":
            W = torch.sigmoid(self.w[l]) * self.offdiag; W = 0.5 * (W + W.T)
            Lz = W.sum(1)[None, :, None] * z - torch.einsum("ij,bjd->bid", W, z)
            return z - a * Lz / (W.sum(1).max() + 1e-6)
        g = torch.sigmoid(self.gate[l]); g = 0.5 * (g + g.transpose(0, 1)) * self.offdiag[..., None]
        P = torch.einsum("ckd,bcd->bck", self.V[l], z)
        G2 = g ** 2
        msg = P * G2.sum(1)[None] - torch.einsum("ijk,bjk->bik", G2, P)
        Lz = torch.einsum("ckd,bck->bcd", self.V[l], msg)
        norm = (g ** 2).sum((1, 2)).max() * (self.V[l] ** 2).sum((1, 2)).max() / self.C + 1e-6
        return z - a * Lz / norm

    def forward(self, b):
        x = b["x"] if isinstance(b, dict) else b
        xn, st = self.rev.norm(x)
        z = self.emb(xn.transpose(1, 2))
        for l in range(self.nl):
            z = self.diffuse(z, l); z = z + self.mlp[l](z)
        return self.rev.denorm(self.head(z).transpose(1, 2), st)


def build_ours(name, L, H, C, **over):
    """Named configurations used throughout the study."""
    base = dict(d=128, k=16, nl=2)
    cfg = {
        "SheafMix": dict(mode="sheaf"),
        "CI": dict(mode="ci"),
        "CI+ID": dict(mode="ciid"),
        "Graph": dict(mode="graph"),
        "Attn": dict(mode="attn"),
        "MLPmix": dict(mode="mlpmix"),
        "Sheaf-scalar": dict(mode="sheaf", scalar_gate=True),
        "Sheaf-sharedV": dict(mode="sheaf", shared_V=True),
        "Sheaf-nogate": dict(mode="sheaf", gate="ones"),
        "Sheaf-lowrank": dict(mode="sheaf", gate="lowrank"),
        "Sheaf-noortho": dict(mode="sheaf", ortho=False),
    }[name]
    kw = {**base, **cfg, **over}
    return SheafMix(L, H, C, **kw)

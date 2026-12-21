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
                 shared_V=False, scalar_gate=False, heads=4, alpha0=0.0, frame_init="random", topk=32, refresh=20,
                 signed=False):
        super().__init__()
        self.C, self.d, self.k, self.mode, self.gate, self.ortho = C, d, k, mode, gate, ortho
        self.shared_V, self.scalar_gate, self.signed = shared_V, scalar_gate, signed
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        th0 = logit(min(max(kappa0 / max(C - 1, 1), 1e-4), 0.5))  # initial total coupling sum_j w_ij ~ kappa0
        if not (mode == "sheaf" and gate == "topk"):
            self.register_buffer("offdiag", 1 - torch.eye(C))
        kk = 1 if scalar_gate else k
        if mode in ("sheaf", "ciframe"):
            nV = 1 if shared_V else C
            self.frame_init = frame_init
            if frame_init == "shared" and not shared_V:
                # all frames start identical (V_i = V_0 + D_i, D_i = 0): permutation-equivariant at initialisation
                self.V0 = nn.Parameter(torch.randn(1, k, d) / math.sqrt(d))
                self.V = nn.Parameter(torch.zeros(nV, k, d))
            else:
                self.V = nn.Parameter(torch.randn(nV, k, d) / math.sqrt(d))
            if mode == "ciframe":       # per-channel frames without any exchange: z_i + V_i^T M V_i z_i
                self.M = nn.Parameter(torch.zeros(k, k))
            elif gate == "dense":
                self.theta = nn.Parameter(torch.full((C, C, kk), th0))
            elif gate in ("lowrank", "asym", "dynamic", "dynalign", "topk"):
                self.U = nn.Parameter(torch.randn(kk, C, gate_rank) * 0.1)
                self.b = nn.Parameter(torch.full((kk,), th0))
                if gate == "asym":      # directed gates w_ij = s(u_i . v_j / sqrt(m) + b), w_ij != w_ji in general
                    self.Vg = nn.Parameter(torch.randn(kk, C, gate_rank) * 0.1)
                if gate == "dynamic":   # input-dependent gate embeddings u_i(x) = u_i + A_r h_i(x)
                    self.Ag = nn.Parameter(torch.zeros(kk, d, gate_rank))
                if gate == "dynalign":  # input-dependent gate embeddings from the shared coordinates, u_i(x) = u_i + A_r V_i h_i(x)
                    self.Ag = nn.Parameter(torch.zeros(kk, k, gate_rank))
                if gate == "topk":      # sparse gates: each channel keeps its topk neighbours (refreshed periodically)
                    th0 = logit(min(max(kappa0 / max(topk, 1), 1e-4), 0.5)); self.b.data.fill_(th0)
                    self.topk, self.refresh = topk, refresh; self._nbr = None; self._calls = 0
            elif gate == "ones":
                pass
        elif mode == "graph":
            if signed:   # signed weights w_ij in (-1, 1): a neighbour can enter with reversed sign
                self.theta = nn.Parameter(torch.full((C, C), math.atanh(min(kappa0 / max(C - 1, 1), 0.5))))
            else:
                self.theta = nn.Parameter(torch.full((C, C), th0))
        elif mode == "attn":
            self.ln = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        elif mode == "mlpmix":
            self.ln = nn.LayerNorm(d)
            hid = max(16, min(4 * C, 256))
            self.mix = nn.Sequential(nn.Linear(C, hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid, C))
        elif mode == "ciid":
            self.idemb = nn.Parameter(torch.zeros(C, d))
        elif mode == "nsd":
            # restriction maps in the style of neural sheaf diffusion: a diagonal map on a stalk of k coordinates for
            # every node and edge, computed from the features of both nodes, phi_ij = tanh(W_a z_i + W_b z_j + c)
            self.Wa = nn.Linear(d, k); self.Wb = nn.Linear(d, k, bias=False)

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
            if self.signed:
                return torch.tanh(th) * self.offdiag
            return torch.sigmoid(th) * self.offdiag  # (C, C)
        if self.gate == "dense":
            th = 0.5 * (self.theta + self.theta.transpose(0, 1))
        elif self.gate in ("lowrank", "dynamic", "dynalign", "topk"):
            th = torch.einsum("rim,rjm->ijr", self.U, self.U) / math.sqrt(self.U.shape[-1]) + self.b
        elif self.gate == "asym":
            th = torch.einsum("rim,rjm->ijr", self.U, self.Vg) / math.sqrt(self.U.shape[-1]) + self.b
        else:  # "ones": every shared coordinate fully coupled
            return self.offdiag[..., None].expand(self.C, self.C, self.k)
        W = torch.sigmoid(th) * self.offdiag[..., None]
        return W.expand(self.C, self.C, self.k) if self.scalar_gate else W  # (C, C, k)

    @torch.no_grad()
    def neighbours(self):
        """Top-K neighbours of every channel by the coordinate-averaged gate logit, computed in row blocks so that
        no C x C x k tensor is formed; refreshed every `refresh` training calls and at every evaluation call."""
        self._calls += 1
        if self._nbr is not None and self.training and (self._calls % self.refresh) != 1:
            return self._nbr
        C, K = self.C, min(self.topk, self.C - 1)
        E = self.U.permute(1, 0, 2).reshape(C, -1)                                 # (C, k*m)
        out = torch.empty(C, K, dtype=torch.long)
        for s0 in range(0, C, 1024):
            sc = E[s0:s0 + 1024] @ E.T
            sc[torch.arange(sc.shape[0]), torch.arange(s0, s0 + sc.shape[0])] = -float("inf")
            out[s0:s0 + 1024] = sc.topk(K, dim=1).indices
        self._nbr = out
        return out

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
        if self.mode == "nsd":
            B, C, d = z.shape; k = self.k; f = d // k
            phi = torch.tanh(self.Wa(z)[:, :, None, :] + self.Wb(z)[:, None, :, :])   # (B, C, C, k), map of i on edge ij
            phi = phi * self.offdiag[None, :, :, None]
            deg = (phi * phi).sum(2)                                                  # (B, C, k)
            A = phi * phi.transpose(1, 2)                                             # phi_ij * phi_ji
            Z = z.reshape(B, C, k, f)
            agg = torch.einsum("bijk,bjkf->bikf", A, Z) - deg[..., None] * Z
            return z + (a * agg / (1.0 + deg)[..., None]).reshape(B, C, d)
        if self.mode == "graph":
            W = self.weights(); deg = W.abs().sum(1) if self.signed else W.sum(1)
            agg = torch.einsum("ij,bjd->bid", W, z) - deg[None, :, None] * z
            return z + a * agg / (1.0 + deg)[None, :, None]
        if self.mode == "ciframe":
            V = self.bases(); P = torch.einsum("ckd,bcd->bck", V, z)
            return z + torch.einsum("ckd,bck->bcd", V, P @ self.M.T)
        V = self.bases()
        if V.shape[0] == 1:
            P = torch.einsum("kd,bcd->bck", V[0], z)
        else:
            P = torch.einsum("ckd,bcd->bck", V, z)  # shared coordinates (B, C, k)
        if self.gate in ("dynamic", "dynalign"):
            if self.gate == "dynamic":
                Ub = self.U[None] + torch.einsum("bcd,rdm->brcm", z, self.Ag)      # (B, k, C, m)
            else:
                Ub = self.U[None] + torch.einsum("bcs,rsm->brcm", P, self.Ag)      # from the shared coordinates
            th = torch.einsum("brim,brjm->bijr", Ub, Ub) / math.sqrt(self.U.shape[-1]) + self.b
            W = torch.sigmoid(th) * self.offdiag[None, ..., None]                  # (B, C, C, k)
            deg = W.sum(2)                                                         # (B, C, k)
            agg = torch.einsum("bijk,bjk->bik", W, P) - deg * P
            dP = a * agg / (1.0 + deg)
            self._last_W = W.detach() if getattr(self, "keep_last", False) else None
            return z + torch.einsum("ckd,bck->bcd", V, dP)
        if self.gate == "topk":
            nbr = self.neighbours()                                                # (C, K)
            Ui = self.U.permute(1, 0, 2)                                           # (C, k, m)
            th = (Ui[:, None] * Ui[nbr]).sum(-1) / math.sqrt(self.U.shape[-1]) + self.b   # (C, K, k)
            Wn = torch.sigmoid(th); deg = Wn.sum(1)                                 # (C, k)
            Pn = P[:, nbr]                                                         # (B, C, K, k)
            agg = (Wn[None] * Pn).sum(2) - deg[None] * P
            dP = a * agg / (1.0 + deg)[None]
            return z + torch.einsum("ckd,bck->bcd", V, dP)
        if self.gate == "ones":   # uniform coupling: the sum over partners is the sum over all channels, linear in C
            dP = a * (P.sum(1, keepdim=True) - self.C * P) / self.C
            if V.shape[0] == 1:
                return z + torch.einsum("kd,bck->bcd", V[0], dP)
            return z + torch.einsum("ckd,bck->bcd", V, dP)
        W = self.weights(); deg = W.sum(1)  # (C, k)
        agg = torch.einsum("ijk,bjk->bik", W, P) - deg[None] * P
        dP = a * agg / (1.0 + deg)[None]
        if V.shape[0] == 1:
            return z + torch.einsum("kd,bck->bcd", V[0], dP)
        return z + torch.einsum("ckd,bck->bcd", V, dP)


class SheafMix(nn.Module):
    def __init__(self, L, H, C, d=128, k=16, nl=2, mode="sheaf", dropout=0.1, lin_path=True, l1=0.0, cycle=0, revin=True,
                 clusters=0, **mix_kw):
        super().__init__()
        self.rev = RevIN(); self.nl, self.l1, self.mode, self.use_revin = nl, l1, mode, revin
        self.cycle, self.L, self.H = cycle, L, H
        if cycle > 0:  # optional residual cycle forecasting (CycleNet-style learned periodic component), in RevIN space
            self.Q = nn.Parameter(torch.zeros(cycle, C))
        self.emb = nn.Linear(L, d)
        self.mixers = nn.ModuleList([Mixer(C, d, k=k, mode=mode, **mix_kw) for _ in range(nl)])
        mk_ffn = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(2 * d, d))
        self.clusters = clusters
        if clusters > 0:
            # cluster-wise feed-forward layers in the manner of CCM: soft assignment of every channel to a few clusters
            # from learned channel and cluster embeddings, one feed-forward layer per cluster, mixed by the assignment
            self.cemb = nn.Parameter(torch.randn(C, 16))
            self.cproto = nn.Parameter(torch.randn(clusters, 16))
            self.ffn = nn.ModuleList([nn.ModuleList([mk_ffn() for _ in range(clusters)]) for _ in range(nl)])
        else:
            self.ffn = nn.ModuleList([mk_ffn() for _ in range(nl)])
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
        if self.clusters > 0:
            pc = torch.softmax(self.cemb @ self.cproto.T / 4.0, dim=1)          # (C, K) soft cluster assignment
        for mix, ffn in zip(self.mixers, self.ffn):
            z = mix(z)
            if self.clusters > 0:
                z = z + sum(pc[None, :, c, None] * f(z) for c, f in enumerate(ffn))
            else:
                z = z + ffn(z)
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
    """Reference implementation of the sheaf update, used to check SheafMix."""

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


class LastSteps(nn.Module):
    """A model that sees only the last `lin` steps of each window (the input length of the spatial-temporal graph
    models), scored on the same windows and targets as every other model."""

    def __init__(self, inner, L, lin):
        super().__init__(); self.inner, self.L, self.lin = inner, L, lin
        self.reg = getattr(inner, "reg", None)

    def forward(self, b):
        b2 = dict(b); b2["x"] = b["x"][:, -self.lin:]
        if getattr(self.inner, "cycle", 0) > 0:
            b2["cyc"] = (b["cyc"] + (self.L - self.lin)) % self.inner.cycle
        return self.inner(b2)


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
        "Sheaf-dyn": dict(mode="sheaf", gate="dynamic"),
        "Sheaf-asym": dict(mode="sheaf", gate="asym"),
        "Sheaf-topk": dict(mode="sheaf", gate="topk"),
        "Sheaf-ciframe": dict(mode="ciframe"),
        "Sheaf-kfull": dict(mode="sheaf", k=128),
        "Sheaf-gsigned": dict(mode="graph", signed=True),
        "Sheaf-nsd": dict(mode="nsd"),
    }[name]
    kw = {**base, **cfg, **over}
    return SheafMix(L, H, C, **kw)

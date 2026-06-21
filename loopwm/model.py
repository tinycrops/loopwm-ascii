from __future__ import annotations

"""
Looped World Model (LoopWM) for the ASCII falling-sand world.

Faithful to the mechanism in arXiv:2606.18208 (and its real antecedents:
Universal Transformer, Geiping et al. recurrent-depth, Parcae spectral stability):

  prelude P  ->  shared recurrent block R (looped T times)  ->  coda C  -> heads

Recurrent update (the paper's Eq. 5), applied per token on the d channel:

    h^{t+1} = A_bar ⊙ h^t  +  B_bar ⊙ e  +  R_bar(h^t, e)

  * A_bar = exp(-Δ · exp(a))  with learnable a, Δ>0  ->  every entry in (0,1),
    so the linear retention is a strict contraction and rollouts can't explode,
    by construction, for any number of loops T  (Parcae spectral constraint).
  * B_bar = Δ ⊙ B  injects the (layer-normed) conditioning e.
  * R_bar  = the transformer block's nonlinear update (attention + MLP deltas).

Two decoders share the looped latent -> "mastery over both meaning and ascii art":
  * ArtHead     : per-cell next-glyph logits   (the art / dynamics axis)
  * MeaningHead : pooled -> sprite-category logits (the semantic axis)

ExitGate gives the per-loop halting signal for adaptive-depth inference.

A FixedDepthCore (unshared layers, no loop, no spectral retention) is provided as
the matched baseline for the parameter-efficiency comparison.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopWMConfig:
    H: int
    W: int
    vocab_size: int
    n_actions: int
    n_labels: int
    d: int = 128
    heads: int = 4
    mlp_mult: int = 4
    L_prelude: int = 2
    L_recur: int = 1          # layers inside the shared block (looped)
    L_coda: int = 2
    mu_rec: float = 8.0       # mean loop count (Poisson)
    dropout: float = 0.0


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.h, self.dh).transpose(1, 2)
        k = k.view(B, N, self.h, self.dh).transpose(1, 2)
        v = v.view(B, N, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v,
                                           dropout_p=self.drop if self.training else 0.0)
        o = o.transpose(1, 2).reshape(B, N, D)
        return self.proj(o)


class MLP(nn.Module):
    def __init__(self, d, mult, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d, d * mult)
        self.fc2 = nn.Linear(d * mult, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class DeltaBlock(nn.Module):
    """Pre-norm transformer block that returns its *residual update* (the delta),
    not input+delta. This is exactly the R_bar(.) of the looped update, so the
    caller controls how the delta is combined with the retained state."""

    def __init__(self, d, heads, mlp_mult, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, mlp_mult, dropout)

    def forward(self, x):
        a = self.attn(self.ln1(x))
        m = self.mlp(self.ln2(x + a))
        return a + m


class ResidualStack(nn.Module):
    """A few DeltaBlocks composed with standard residuals (for prelude/coda and
    the fixed-depth baseline)."""

    def __init__(self, n, d, heads, mlp_mult, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DeltaBlock(d, heads, mlp_mult, dropout) for _ in range(n)])

    def forward(self, x, cond=None):
        for b in self.blocks:
            inp = x if cond is None else x + cond
            x = x + b(inp)
        return x


# --------------------------------------------------------------------------- #
# Encoders / heads
# --------------------------------------------------------------------------- #
class GridEncoder(nn.Module):
    """Grid of glyph ids [B,H,W] -> spatial tokens [B, H*W, d] (glyph + 2D pos)."""

    def __init__(self, cfg: LoopWMConfig):
        super().__init__()
        self.cfg = cfg
        self.glyph = nn.Embedding(cfg.vocab_size, cfg.d)
        self.row = nn.Embedding(cfg.H, cfg.d)
        self.col = nn.Embedding(cfg.W, cfg.d)
        rr, cc = torch.meshgrid(torch.arange(cfg.H), torch.arange(cfg.W), indexing="ij")
        self.register_buffer("rr", rr.reshape(-1), persistent=False)
        self.register_buffer("cc", cc.reshape(-1), persistent=False)

    def forward(self, grid):
        B = grid.shape[0]
        ids = grid.reshape(B, -1)
        x = self.glyph(ids) + self.row(self.rr)[None] + self.col(self.cc)[None]
        return x


class SpectralRetention(nn.Module):
    """Diagonal A_bar = exp(-Δ·exp(a)) and B_bar = Δ·B, per channel.
    A_bar entries are guaranteed in (0,1): a strict contraction by construction."""

    def __init__(self, d):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(d))          # A = -exp(a)
        self.log_delta = nn.Parameter(torch.zeros(d))  # Δ = softplus(log_delta)
        self.b = nn.Parameter(torch.ones(d))           # B (unconstrained-ish)

    def A_bar(self):
        delta = F.softplus(self.log_delta)
        return torch.exp(-delta * torch.exp(self.a))   # in (0,1)

    def B_bar(self):
        delta = F.softplus(self.log_delta)
        return delta * self.b

    def spectral_radius(self):
        with torch.no_grad():
            return float(self.A_bar().max())


# --------------------------------------------------------------------------- #
# The Looped World Model
# --------------------------------------------------------------------------- #
class LoopWM(nn.Module):
    def __init__(self, cfg: LoopWMConfig):
        super().__init__()
        self.cfg = cfg
        self.enc = GridEncoder(cfg)
        self.act = nn.Embedding(cfg.n_actions, cfg.d)
        self.prelude = ResidualStack(cfg.L_prelude, cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        self.ln_e = nn.LayerNorm(cfg.d)               # Parcae: normalise conditioning
        # the SHARED, looped block + its spectral retention
        self.recur = DeltaBlock(cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        self.ret = SpectralRetention(cfg.d)
        self.coda = ResidualStack(cfg.L_coda, cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        # heads
        self.art = nn.Linear(cfg.d, cfg.vocab_size)
        self.meaning = nn.Sequential(nn.LayerNorm(cfg.d), nn.Linear(cfg.d, cfg.d),
                                     nn.GELU(), nn.Linear(cfg.d, cfg.n_labels))
        self.exit_gate = nn.Linear(cfg.d, 1)
        self.ln_h = nn.LayerNorm(cfg.d)

    # -- conditioning e from (grid, action[, prev hidden]) ------------------ #
    def condition(self, grid, action, h_prev=None):
        x = self.enc(grid) + self.act(action)[:, None, :]
        if h_prev is not None:
            x = x + h_prev
        e = self.prelude(x)
        return self.ln_e(e)

    # -- the looped core ---------------------------------------------------- #
    def loop(self, e, T, h0=None, bwd_window=None, collect_gates=False):
        """Run T iterations of the spectral looped update. Optionally truncate
        backprop to the last `bwd_window` steps (memory-cheap variable-depth)."""
        B, N, D = e.shape
        h = torch.zeros_like(e) if h0 is None else h0
        A, Bb = self.ret.A_bar(), self.ret.B_bar()
        start_grad = 0 if bwd_window is None else max(0, T - bwd_window)
        gates = []
        for t in range(T):
            if t < start_grad:
                with torch.no_grad():
                    delta = self.recur(h + e)
                    h = A * h + Bb * e + delta
            else:
                delta = self.recur(h + e)
                h = A * h + Bb * e + delta
            if collect_gates:
                g = torch.sigmoid(self.exit_gate(self.ln_h(h)).mean(dim=1).squeeze(-1))
                gates.append(g)
        if collect_gates:
            return h, torch.stack(gates, dim=1)        # [B, T]
        return h

    def decode(self, h):
        hc = self.coda(h)
        art_logits = self.art(hc)                       # [B, N, vocab]
        meaning_logits = self.meaning(hc.mean(dim=1))   # [B, n_labels]
        return art_logits, meaning_logits

    def forward(self, grid, action, T, h_prev=None, bwd_window=None, collect_gates=False):
        e = self.condition(grid, action, h_prev)
        if collect_gates:
            h, gates = self.loop(e, T, bwd_window=bwd_window, collect_gates=True)
            art, meaning = self.decode(h)
            return art, meaning, h, gates
        h = self.loop(e, T, bwd_window=bwd_window)
        art, meaning = self.decode(h)
        return art, meaning, h

    # -- adaptive-depth inference ------------------------------------------ #
    @torch.no_grad()
    def infer_adaptive(self, grid, action, tau=0.5, T_max=24, T_min=1):
        """Loop until the exit gate exceeds tau (or T_max). Returns predictions
        and the depth actually used -- the quantity we compare to ground-truth
        difficulty."""
        e = self.condition(grid, action)
        h = torch.zeros_like(e)
        A, Bb = self.ret.A_bar(), self.ret.B_bar()
        used = torch.zeros(grid.shape[0], dtype=torch.long, device=grid.device)
        done = torch.zeros(grid.shape[0], dtype=torch.bool, device=grid.device)
        for t in range(1, T_max + 1):
            h = A * h + Bb * e + self.recur(h + e)
            g = torch.sigmoid(self.exit_gate(self.ln_h(h)).mean(dim=1).squeeze(-1))
            newly = (g > tau) & (~done) & (t >= T_min)
            used = torch.where(newly, torch.full_like(used, t), used)
            done = done | newly
            if done.all():
                break
        used = torch.where(used == 0, torch.full_like(used, T_max), used)
        art, meaning = self.decode(h)
        return art, meaning, used


# --------------------------------------------------------------------------- #
# Matched baseline: unshared fixed-depth core (no loop, no spectral retention)
# --------------------------------------------------------------------------- #
class FixedDepthWM(nn.Module):
    """Same encoder/prelude/coda/heads, but the dynamics core is `depth` distinct
    transformer layers applied once (the conventional fixed-depth world model)."""

    def __init__(self, cfg: LoopWMConfig, depth: int):
        super().__init__()
        self.cfg = cfg
        self.depth = depth
        self.enc = GridEncoder(cfg)
        self.act = nn.Embedding(cfg.n_actions, cfg.d)
        self.prelude = ResidualStack(cfg.L_prelude, cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        self.ln_e = nn.LayerNorm(cfg.d)
        self.core = ResidualStack(depth, cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        self.coda = ResidualStack(cfg.L_coda, cfg.d, cfg.heads, cfg.mlp_mult, cfg.dropout)
        self.art = nn.Linear(cfg.d, cfg.vocab_size)
        self.meaning = nn.Sequential(nn.LayerNorm(cfg.d), nn.Linear(cfg.d, cfg.d),
                                     nn.GELU(), nn.Linear(cfg.d, cfg.n_labels))

    def forward(self, grid, action, T=None, **kw):
        x = self.enc(grid) + self.act(action)[:, None, :]
        e = self.ln_e(self.prelude(x))
        h = self.core(e, cond=e)
        hc = self.coda(h)
        return self.art(hc), self.meaning(hc.mean(dim=1)), h


def count_params(m: nn.Module, core_only=False):
    if not core_only:
        return sum(p.numel() for p in m.parameters())
    if isinstance(m, LoopWM):
        return sum(p.numel() for p in m.recur.parameters()) + \
               sum(p.numel() for p in m.ret.parameters())
    if isinstance(m, FixedDepthWM):
        return sum(p.numel() for p in m.core.parameters())
    return 0


if __name__ == "__main__":
    cfg = LoopWMConfig(H=16, W=24, vocab_size=70, n_actions=5, n_labels=3)
    m = LoopWM(cfg)
    grid = torch.randint(0, 70, (4, 16, 24))
    action = torch.randint(0, 5, (4,))
    art, meaning, h, gates = m(grid, action, T=8, bwd_window=4, collect_gates=True)
    print("art", tuple(art.shape), "meaning", tuple(meaning.shape),
          "gates", tuple(gates.shape))
    print("spectral radius rho(A_bar) =", round(m.ret.spectral_radius(), 4), "(< 1 by construction)")
    print("total params", count_params(m), "| looped core params", count_params(m, core_only=True))
    base = FixedDepthWM(cfg, depth=8)
    print("baseline total", count_params(base), "| fixed core params", count_params(base, core_only=True))
    a2, m2, used = m.infer_adaptive(grid, action, tau=0.5, T_max=16)
    print("adaptive depth used:", used.tolist())

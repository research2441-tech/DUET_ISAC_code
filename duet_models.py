"""
duet_models.py
DUET-ISAC: learnable subcarrier and sensing-period allocation, trained jointly with a PPG synthesis U-Net
under an achievable-rate constraint.

Allocation variables
  * inclusion of each selectable subcarrier k (relaxed Bernoulli / binary concrete, straight-through),
  * sensing period f in RATES (relaxed categorical / Gumbel-softmax, straight-through).
Channel-aware gating maps low-rate pilot statistics and per-subcarrier link capacity to logit offsets,
so that the allocation is context dependent. At deployment a budget-feasible rounding turns the logits
into a hard allocation whose rate loss never exceeds the budget.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vmodels import ResDil, UNetCore, T_OUT

K_ALL = 52
REF = 25
SEL = torch.tensor([i for i in range(K_ALL) if i != REF])
RATES = (100.0, 50.0, 25.0)            # sensing instances per second
T_S = 1e-3                             # airtime of one sensing instance (s)


# ----------------------------------------------------------------------- rate conversion
def to_rate(x100, ridx):
    """x100: (B, 2, K, 992) sanitised CSI at 100 Hz -> (B, 2, K, 496) as seen at sensing rate RATES[ridx]."""
    B, two, K, T = x100.shape
    if ridx == 0:
        return x100.view(B, two, K, T // 2, 2).mean(-1)
    if ridx == 1:
        return x100[..., ::2]
    x = x100[..., ::4].reshape(B, two * K, T // 4)
    return F.interpolate(x, size=T // 2, mode="linear", align_corners=False).view(B, two, K, T // 2)


def all_rates(x100):
    return torch.stack([to_rate(x100, r) for r in range(len(RATES))], 1)        # (B, R, 2, K, 496)


def rate_loss(mask_full, w_rate, cap):
    """Fraction of link throughput consumed by sensing. mask_full: (B, K) in [0,1] incl. reference;
    w_rate: (B, R); cap: (B, K) bits/s/Hz per subcarrier."""
    f = (w_rate * torch.tensor(RATES, device=cap.device)).sum(1)
    return T_S * f * (mask_full * cap).sum(1) / cap.sum(1)


# ----------------------------------------------------------------------- synthesis network
class SynthNet(nn.Module):
    """Masked multi-subcarrier CSI (+ mask and rate indicators) -> PPG (conditional-mean estimate)."""
    def __init__(self, K=K_ALL, C=32, base=16):
        super().__init__()
        self.inp = nn.Conv1d(3 * K + len(RATES), C, 7, padding=3)
        self.blocks = nn.Sequential(*[ResDil(C, d) for d in (1, 2, 4, 8, 16)])
        self.core = UNetCore(C, base)

    def forward(self, x, mask, w_rate):
        """x: (B, 2, K, T) at the chosen rate; mask: (B, K); w_rate: (B, R)."""
        B, _, K, T = x.shape
        m = mask[:, None, :, None]
        s = torch.sqrt((x ** 2).sum(1, keepdim=True).mean(-1, keepdim=True) + 1e-8)
        x = (x / s) * m                    # per-subcarrier RMS normalisation, then masking (gradient reaches the mask)
        feat = torch.cat([x.reshape(B, 2 * K, T), mask[:, :, None].expand(B, K, T),
                          w_rate[:, :, None].expand(B, len(RATES), T)], 1)
        h = self.blocks(F.gelu(self.inp(feat)))[..., -T_OUT:]
        return self.core(h)


# ----------------------------------------------------------------------- allocation policies
ALLOW = (0.5, 1.0, 1.5)                 # per-window allowance multipliers of the budget


class Gate(nn.Module):
    """Channel-aware gating: per-subcarrier context (pilot dynamic power, pilot noise, capacity) -> priority
    offsets for every subcarrier, and pooled offsets for the sensing period and the per-window allowance."""
    def __init__(self, nf=4, h=32):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(nf + 1, h, 1), nn.GELU(), nn.Conv1d(h, h, 5, padding=2), nn.GELU())
        self.inc = nn.Conv1d(h, 1, 1)
        self.rate = nn.Linear(2 * h, len(RATES))
        self.allow = nn.Linear(2 * h, len(ALLOW))
        for lin in (self.inc, self.rate, self.allow):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def forward(self, ctx):
        """ctx: (B, K, nf) standardised features."""
        pos = torch.linspace(-1, 1, ctx.shape[1], device=ctx.device)[None, :, None].expand(ctx.shape[0], -1, 1)
        h = self.local(torch.cat([ctx, pos], -1).transpose(1, 2))
        g = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.inc(h).squeeze(1), self.rate(g), self.allow(g)


class LearnedAllocator(nn.Module):
    """Priority logits over the selectable subcarriers, a sensing-period choice and a per-window allowance.
    Training draws Gumbel-perturbed priorities and relaxed (straight-through Gumbel-softmax) choices; the
    forward pass uses the same budget-feasible allocation as deployment, and gradients reach the priorities
    through a sigmoid relaxation around the budget cut."""
    def __init__(self, gated=True, learn_rate=True, learn_allow=True, fixed_rate=1):
        super().__init__()
        self.theta = nn.Parameter(spread_prior(len(SEL)))
        self.psi = nn.Parameter(torch.zeros(len(RATES)))
        self.phi = nn.Parameter(torch.zeros(len(ALLOW)))
        self.gate = Gate() if gated else None
        self.learn_rate, self.learn_allow, self.fixed_rate = learn_rate, learn_allow, fixed_rate

    def logits(self, ctx):
        B = ctx.shape[0]
        inc = self.theta[None].expand(B, -1)
        rt = self.psi[None].expand(B, -1)
        al = self.phi[None].expand(B, -1)
        if self.gate is not None:
            d_inc, d_rt, d_al = self.gate(ctx)
            inc = inc + 3.0 * torch.tanh(d_inc[:, SEL] / 3.0)
            rt = rt + 3.0 * torch.tanh(d_rt / 3.0)
            al = al + 3.0 * torch.tanh(d_al / 3.0)
        if not self.learn_rate:
            rt = torch.full_like(rt, -1e4); rt[:, self.fixed_rate] = 1e4
        if not self.learn_allow:
            al = torch.full_like(al, -1e4); al[:, ALLOW.index(1.0)] = 1e4
        return inc, rt, al


def spread_prior(n, top=4.0):
    """Initial priorities: a van der Corput ordering of the band, so that every prefix of the ranking is spread
    roughly evenly over frequency (the learned allocation starts from a uniform-like allocation)."""
    def vdc(i, b=2):
        v, d = 0.0, 1.0
        while i:
            d *= b; i, r = divmod(i, b); v += r / d
        return v
    rank, seen = [], set()
    for i in range(1, 4 * n):
        j = int(round(vdc(i) * (n - 1)))
        if j not in seen:
            seen.add(j); rank.append(j)
    rank += [j for j in range(n) if j not in seen]
    pr = torch.zeros(n)
    for pos, j in enumerate(rank):
        pr[j] = top * (1.0 - pos / n)
    return pr


def gumbel(shape, gen=None):
    u = torch.rand(shape, generator=gen).clamp(1e-6, 1 - 1e-6)
    return -torch.log(-torch.log(u))


def relaxed_masks(prio, cap, eps, tau):
    """For every (rate, allowance) pair: budget-feasible hard mask with straight-through sigmoid relaxation.
    prio: (B, |SEL|) perturbed priorities. Returns (B, R, A, |SEL|) masks and (B, R, A) rate losses."""
    B = prio.shape[0]
    M = torch.zeros(B, len(RATES), len(ALLOW), len(SEL))
    Lr = torch.zeros(B, len(RATES), len(ALLOW))
    for r in range(len(RATES)):
        for a, mult in enumerate(ALLOW):
            ridx = torch.full((B,), r, dtype=torch.long)
            hard = feasible_round(prio.detach(), ridx, cap, eps * mult, fill=True)
            # cut level: midpoint between the lowest kept and the highest dropped priority
            kept = torch.where(hard > 0, prio.detach(), torch.full_like(prio, 1e9)).amin(1, keepdim=True)
            drop = torch.where(hard > 0, torch.full_like(prio, -1e9), prio.detach()).amax(1, keepdim=True)
            lo_ = torch.where(kept > 1e8, drop, kept); hi_ = torch.where(drop < -1e8, kept, drop)
            cut = 0.5 * (lo_ + hi_)
            soft = torch.sigmoid((prio - cut) / tau)
            M[:, r, a] = hard + soft - soft.detach()
            Lr[:, r, a] = rate_loss(full_mask(hard), F.one_hot(ridx, len(RATES)).float(), cap)
    return M, Lr


def full_mask(z_sel):
    """Insert the always-on reference pilot: (B, |SEL|) -> (B, K)."""
    B = z_sel.shape[0]
    m = torch.ones(B, K_ALL, device=z_sel.device, dtype=z_sel.dtype)
    m[:, SEL] = z_sel
    return m


def feasible_round(score, ridx, cap, eps, fill=False):
    """Budget-feasible rounding. score: (B, |SEL|) priority; ridx: (B,) rate index; cap: (B, K).
    Keeps subcarriers in decreasing order of priority while the rate loss stays <= eps. Static allocations
    keep only positive priorities; a learned allocation (fill=True) fills the budget in its learned order."""
    B = score.shape[0]
    f = torch.tensor(RATES, device=cap.device)[ridx]
    unit = T_S * f[:, None] * cap / cap.sum(1, keepdim=True)          # cost of each subcarrier (B, K)
    budget = eps - unit[:, REF]
    order = torch.argsort(score, 1, descending=True)
    cs = torch.cumsum(torch.gather(unit[:, SEL], 1, order), 1)
    keep_sorted = cs <= budget[:, None] + 1e-12
    if not fill:
        keep_sorted = keep_sorted & (torch.gather(score, 1, order) > 0)
    z = torch.zeros_like(score)
    z.scatter_(1, order, keep_sorted.float())
    return z


def static_scores(kind, n_keep, rng=None, var_rank=None):
    """Priority vectors over SEL for static baselines; n_keep subcarriers get positive, decreasing scores."""
    n = len(SEL)
    s = np.full(n, -1.0)
    if kind == "uniform":
        idx = np.unique(np.round(np.linspace(0, n - 1, n_keep)).astype(int)) if n_keep > 0 else np.array([], int)
        s[idx] = 2.0 - np.arange(len(idx)) / max(len(idx), 1)
    elif kind == "random":
        idx = rng.choice(n, n_keep, replace=False)
        s[idx] = 2.0 - np.arange(n_keep) / max(n_keep, 1)
    elif kind == "variance":
        idx = np.argsort(-var_rank)[:n_keep]
        s[idx] = 2.0 - np.arange(n_keep) / max(n_keep, 1)
    elif kind == "all":
        s[:] = 1.0
    return s


def n_affordable(eps, ridx):
    """Number of selectable subcarriers affordable at equal capacity (excluding the reference)."""
    return int(max(0, math.floor(eps * K_ALL / (T_S * RATES[ridx]) + 1e-9) - 1))

"""
vmodels.py
VERITAS-PPG generator (conditional flow matching on OFDM channel responses) and the
deterministic, Monte Carlo dropout and deep-ensemble baselines that share its backbone.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T_OUT = 400


def zscore(y):
    return (y - y.mean(-1, keepdim=True)) / (y.std(-1, keepdim=True) + 1e-6)


class ResDil(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)
        self.n = nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n(self.c1(x))))


class CondEncoder(nn.Module):
    """Channel responses (2K real channels, T_in samples) -> C conditioning features on the 400-sample target grid."""
    def __init__(self, K=16, C=32):
        super().__init__()
        self.inp = nn.Conv1d(2 * K, C, 7, padding=3)
        self.blocks = nn.Sequential(*[ResDil(C, d) for d in (1, 2, 4, 8, 16)])

    def forward(self, xr, xi):
        h = self.blocks(F.gelu(self.inp(torch.cat([xr, xi], 1))))
        return h[..., -T_OUT:]


class FiLMBlock(nn.Module):
    def __init__(self, ci, co, temb, p_drop=0.0):
        super().__init__()
        self.c1 = nn.Conv1d(ci, co, 5, padding=2)
        self.c2 = nn.Conv1d(co, co, 5, padding=2)
        self.n1 = nn.GroupNorm(8, co)
        self.n2 = nn.GroupNorm(8, co)
        self.film = nn.Linear(temb, 2 * co) if temb else None
        self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()
        self.drop = nn.Dropout(p_drop)

    def forward(self, x, e=None):
        h = F.gelu(self.n1(self.c1(x)))
        if self.film is not None:
            g, b = self.film(e).unsqueeze(-1).chunk(2, 1)
            h = h * (1 + g) + b
        h = self.drop(F.gelu(self.n2(self.c2(h))))
        return h + self.skip(x)


class UNetCore(nn.Module):
    """Three-level 1-D U-Net with optional FiLM time conditioning; input length 400."""
    def __init__(self, ci, base=16, temb=0, p_drop=0.0):
        super().__init__()
        ch = [base, 2 * base, 4 * base]
        self.d0 = FiLMBlock(ci, ch[0], temb, p_drop)
        self.d1 = FiLMBlock(ch[0], ch[1], temb, p_drop)
        self.mid = FiLMBlock(ch[1], ch[2], temb, p_drop)
        self.u1 = FiLMBlock(ch[2] + ch[1], ch[1], temb, p_drop)
        self.u0 = FiLMBlock(ch[1] + ch[0], ch[0], temb, p_drop)
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x, e=None):
        h0 = self.d0(x, e)                       # 400
        h1 = self.d1(F.avg_pool1d(h0, 2), e)     # 200
        m = self.mid(F.avg_pool1d(h1, 2), e)     # 100
        u1 = self.u1(torch.cat([F.interpolate(m, scale_factor=2), h1], 1), e)
        u0 = self.u0(torch.cat([F.interpolate(u1, scale_factor=2), h0], 1), e)
        return self.out(u0).squeeze(1)


def time_embed(t, dim=64):
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = 1000.0 * t[:, None] * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class FlowPPG(nn.Module):
    """Conditional flow matching: v_theta(y_t, t | channel) on the straight path y_t = (1-t) y0 + t y1.
    With anchor=True (VERITAS-PPG), the flow models the residual y - mu(x) around a frozen squared-error
    regressor mu, receives mu(x) as an extra conditioning channel, and samples are mu(x) + residual draw."""
    def __init__(self, K=16, C=32, base=16, temb=64, anchor=False):
        super().__init__()
        self.enc = CondEncoder(K, C)
        self.temb = temb
        self.anchor = anchor
        self.mu = None                      # frozen DetPPG, attached with set_anchor (not a submodule)
        self.tmlp = nn.Sequential(nn.Linear(temb, 128), nn.GELU(), nn.Linear(128, 128))
        self.core = UNetCore(1 + C + int(anchor), base, temb=128)

    def set_anchor(self, det):
        det.eval()
        for p in det.parameters():
            p.requires_grad_(False)
        object.__setattr__(self, "mu", det)

    def cond(self, xr, xi):
        h = self.enc(xr, xi)
        if not self.anchor:
            return h, None
        with torch.no_grad():
            mu = self.mu(xr, xi)
        return torch.cat([h, mu.unsqueeze(1)], 1), mu

    def velocity(self, yt, t, h):
        e = self.tmlp(time_embed(t, self.temb))
        return self.core(torch.cat([yt.unsqueeze(1), h], 1), e)

    def loss(self, xr, xi, y1):
        h, mu = self.cond(xr, xi)
        if mu is not None:
            y1 = y1 - mu
        y0 = torch.randn_like(y1)
        t = torch.rand(len(y1), device=y1.device)
        yt = (1 - t[:, None]) * y0 + t[:, None] * y1
        v = self.velocity(yt, t, h)
        return F.mse_loss(v, y1 - y0)

    @torch.no_grad()
    def sample(self, xr, xi, M=32, steps=8, method="euler", gen=None):
        """Returns (B, M, 400) samples by integrating the learned ODE from Gaussian noise."""
        B = len(xr)
        h, mu = self.cond(xr, xi)
        h = h.repeat_interleave(M, 0)
        y = torch.randn(B * M, T_OUT, generator=gen)
        ts = torch.linspace(0, 1, steps + 1)
        for k in range(steps):
            t0, t1 = ts[k], ts[k + 1]
            dt = t1 - t0
            v0 = self.velocity(y, t0.expand(B * M), h)
            if method == "heun" and k < steps - 1:
                y_e = y + dt * v0
                v1 = self.velocity(y_e, t1.expand(B * M), h)
                y = y + dt * 0.5 * (v0 + v1)
            else:
                y = y + dt * v0
        if mu is not None:
            return (y.view(B, M, T_OUT) + mu[:, None])
        return zscore(y).view(B, M, T_OUT)


class DetPPG(nn.Module):
    """Deterministic backbone (same encoder and U-Net, no noise input); p_drop>0 gives the MC-dropout variant."""
    def __init__(self, K=16, C=32, base=16, p_drop=0.0):
        super().__init__()
        self.enc = CondEncoder(K, C)
        self.core = UNetCore(C, base, temb=0, p_drop=p_drop)

    def forward(self, xr, xi):
        # trained with the squared error, the output estimates the conditional mean of the z-scored PPG
        return self.core(self.enc(xr, xi))


def mse(yh, y):
    """Squared error: the minimiser is the conditional mean of the target given the radio window."""
    return F.mse_loss(yh, y)


def l1_deriv(yh, y, lam1=1.0, lam2=1.0):
    """Pointwise loss of the published Radio-PPG cascade: L1 on the signal and its first two differences."""
    return (F.l1_loss(yh, y) + lam1 * F.l1_loss(torch.diff(yh, 1), torch.diff(y, 1))
            + lam2 * F.l1_loss(torch.diff(yh, 2), torch.diff(y, 2)))


def n_params(m):
    return sum(p.numel() for p in m.parameters())

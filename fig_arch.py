"""Architecture diagram of DUET-ISAC (grayscale)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.environ.get("DUET_FIGS", os.path.join(os.environ.get("CS_WORKDIR", "."), "figures"))


def draw():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 3.7))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")

    def box(x, y, w, h, txt, fc="white", fs=6.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec="black", lw=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.15)

    def arrow(p, q, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, ls=ls, color="black", shrinkA=0, shrinkB=0))

    def line(xs, ys, ls="-"):
        ax.plot(xs, ys, lw=0.9, color="black", ls=ls)

    for x0, w, title in ((1, 30, "A  Cost-free channel context"), (34, 31, "B  Budget-feasible allocation"), (68, 31, "C  Sensing and synthesis")):
        ax.add_patch(FancyBboxPatch((x0, 13), w, 35, boxstyle="round,pad=0.3,rounding_size=1.2", fc="0.95", ec="0.55", lw=0.7))
        ax.text(x0 + w / 2, 49.4, title, ha="center", fontsize=7, weight="bold")

    # A: context
    box(3.5, 38.5, 25, 6.5, "Data-frame echoes $\\bar{Q}_k(t)$ at 5 Hz\n(already received, no airtime)")
    box(3.5, 28.5, 25, 6.5, "Pilot features $e_k^{(1..4)}$: echo power,\nnoise proxy, capacity $c_k$, echo SNR")
    box(3.5, 15.5, 25, 9.5, "Channel-aware gate\npointwise + 5-tap conv over $k$\nheads: $\\Delta_k$, period, allowance", fc="0.85")
    arrow((16, 38.25), (16, 35.25)); arrow((16, 28.25), (16, 25.25))

    # B: allocation
    box(36.5, 38.5, 26, 6.5, "Priorities $\\pi_k=\\theta_k+\\beta\\tanh(\\Delta_k/\\beta)$\nperiod $p_r$, allowance $q_a$")
    box(36.5, 28.0, 26, 7.0, "Rounding: add $k$ by priority while\n$\\ell(\\mathcal{A})\\leq a\\,\\varepsilon$, cost $u_k\\propto f_r\\,c_k$", fc="0.85")
    box(36.5, 15.5, 26, 9.0, "Training: Gumbel priorities, ST cut,\nexact expectation over $r$ and $a$\nLagrangian $J+\\mu(C-\\varepsilon)/\\varepsilon$")
    arrow((49.5, 38.25), (49.5, 35.25))
    line([28.75, 32.5, 32.5], [20.25, 20.25, 41.75]); arrow((32.5, 41.75), (36.25, 41.75))
    ax.text(32.5, 43.2, "$\\Delta_k$", fontsize=6.5, ha="center")

    # C: sensing and synthesis
    box(70.5, 38.5, 26, 6.5, "Sensing instances, $T_\\mathrm{s}=1$ ms\nsubset $\\mathcal{S}$ at $f\\in\\{100,50,25\\}$ Hz")
    box(70.5, 28.5, 26, 6.5, "Masked responses $\\mathbf{X}_{\\mathcal{A}}$\n+ mask and period code (159 ch)")
    box(70.5, 15.5, 26, 9.5, "Synthesis network $\\Phi_\\omega$\nconv(7), 5 dilated blocks, U-Net\n$\\rightarrow$ PPG $\\hat{\\mathbf{y}}$ (8 s)", fc="0.85")
    arrow((83.5, 38.25), (83.5, 35.25)); arrow((83.5, 28.25), (83.5, 25.25))
    line([62.75, 66.5, 66.5], [31.5, 31.5, 41.75]); arrow((66.5, 41.75), (70.25, 41.75))
    ax.text(66.5, 43.2, "$\\mathcal{A}=(\\mathcal{S},f)$", fontsize=6.5, ha="center")

    # bottom strip: dual and deployment
    box(3.5, 2.0, 40, 7.5, "Dual ascent: $\\mu\\leftarrow[\\mu+\\eta_\\mu(C-\\varepsilon)/\\varepsilon]_0^{\\mu_{\\max}}$\nbatch-mean rate loss $C$ against budget $\\varepsilon$")
    box(49, 2.0, 47.5, 7.5, "Deployment: $\\hat{r}=\\arg\\max_r p_r$; token bucket $\\hat{a}_t=\\min\\{\\bar{a}_t,b_{t-1}+1\\}$\nsession mean rate loss $\\leq\\varepsilon$, every window $\\leq1.5\\,\\varepsilon$ (Prop. 1)", fc="0.85")
    arrow((40.0, 15.25), (40.0, 9.75), ls="--")
    ax.text(41.2, 12.4, "$C$", fontsize=6.2, ha="center")
    line([43.75, 46.0, 46.0], [5.75, 5.75, 9.0], ls="--"); arrow((46.0, 9.0), (46.0, 15.25), ls="--")
    ax.text(47.3, 12.4, "$\\mu$", fontsize=6.2, ha="center")
    # fidelity gradient back from synthesis to allocation (dashed)
    line([70.25, 64.5, 64.5], [20.25, 20.25, 20.25], ls="--"); arrow((64.5, 20.25), (62.75, 20.25), ls="--")
    ax.text(66.4, 21.4, "$\\nabla D$", fontsize=6.2, ha="center")
    fig.savefig(f"{OUT}/fig_arch.png", dpi=400)
    return fig


if __name__ == "__main__":
    draw()

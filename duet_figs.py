"""
duet_figs.py — grayscale result figures for DUET-ISAC from results/duet_results.json and the per-run outputs.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import duet_analyse as A

FIG = os.environ.get("DUET_FIGS", os.path.join(os.environ.get("CS_WORKDIR", "."), "figures"))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.direction": "out", "ytick.direction": "out",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlelocation": "left"})
STY = {"DUET-ISAC": dict(color="0.0", marker="o", ls="-", lw=1.4, ms=4.2),
       "DUET-static": dict(color="0.35", marker="s", ls="--", lw=1.0, ms=3.6),
       "Uniform 100 Hz": dict(color="0.55", marker="^", ls="-", lw=0.9, ms=3.6, mfc="white"),
       "Uniform 50 Hz": dict(color="0.55", marker="v", ls=":", lw=0.9, ms=3.6, mfc="white"),
       "Uniform 25 Hz": dict(color="0.55", marker="D", ls="-.", lw=0.9, ms=3.2, mfc="white"),
       "Variance-ranked": dict(color="0.25", marker="x", ls=":", lw=0.9, ms=4.0),
       "Random": dict(color="0.7", marker="+", ls="--", lw=0.9, ms=4.5)}


def panel(ax, letter):
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=8.5, weight="bold", va="bottom")


def fig_pareto(R):
    S = R["summary"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for j, (key, lab) in enumerate((("mse", "Waveform MSE (z-scored)"), ("r", "Pearson $r$"))):
        ax = axs[j]
        for name, f in A.FAMILIES.items():
            xs = [100 * S[f(e)]["cost"]["mean"] for e in A.BUDGETS if f(e) in S]
            ys = [S[f(e)][key]["mean"] for e in A.BUDGETS if f(e) in S]
            ax.plot(xs, ys, label=name, **STY[name])
        for name, t in A.FIXED.items():
            if t in S:
                ax.plot(100 * S[t]["cost"]["mean"], S[t][key]["mean"], marker="*" if name == "Fixed-16" else "P", color="0.0",
                        ls="none", ms=6, mfc="white", label=name)
        ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 10]); ax.set_xticklabels(["0.5", "1", "2", "4", "10"])
        ax.set_xlabel("Realised rate loss (% of achievable rate, log scale)"); ax.set_ylabel(lab)
        ax.margins(0.05)
        panel(ax, "ab"[j])
        ax.text(0.98, 0.03 if key == "r" else 0.97, ("higher = better" if key == "r" else "lower = better"), transform=ax.transAxes,
                ha="right", va="bottom" if key == "r" else "top", fontsize=6, color="0.4")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_pareto.png"); plt.close(fig)


def fig_pairs(R, table):
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for j, e in enumerate(A.BUDGETS):
        ax = axs[j]
        a = A.FAMILIES["DUET-ISAC"](e)
        names = ["DUET-static", "Uniform 100 Hz", "Uniform 50 Hz", "Uniform 25 Hz", "Variance-ranked", "Random"]
        for i, n in enumerate(names):
            b = A.FAMILIES[n](e)
            if a not in table or b not in table:
                continue
            s = sorted(set(table[a]) & set(table[b]))
            d = np.array([table[a][u]["mse"] - table[b][u]["mse"] for u in s])
            x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(d))
            ax.scatter(x, d, s=3.5, color="0.45", lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="black", lw=1.4)
        ax.axhline(0, color="0.2", lw=0.6, ls="--")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(["static", "U100", "U50", "U25", "Var", "Rand"], rotation=45, ha="right")
        ax.set_title(f"$\\varepsilon$ = {100 * e:g} %")
        if j == 0:
            ax.set_ylabel("MSE difference\n(DUET-ISAC $-$ baseline)")
    axs[0].text(0.02, 0.02, "below 0: DUET-ISAC better", transform=axs[0].transAxes, fontsize=5.8, color="0.35")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_pairs.png"); plt.close(fig)


def fig_patterns(P):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axs[0]
    ks = np.array([i for i in range(52) if i != 25]) - 26
    for e, ls in zip(A.BUDGETS, ("-", "--", "-.", ":")):
        if e in P and P[e]["DUET-ISAC"]["freq"]:
            ax.plot(ks, P[e]["DUET-ISAC"]["freq"], color="0.1", ls=ls, lw=1.0, label=f"$\\varepsilon$ = {100 * e:g} %")
    ax.set_xlabel("Subcarrier index $k$"); ax.set_ylabel("Selection frequency (DUET-ISAC)")
    ax.legend(frameon=False, ncol=2, loc="upper right"); panel(ax, "a")
    ax = axs[1]
    x = np.arange(len(A.BUDGETS)); w = 0.38
    js = [P[e]["DUET-ISAC"]["jacc_subjects"] if e in P else np.nan for e in A.BUDGETS]
    jf = [P[e]["DUET-ISAC"]["jacc_folds"] if e in P else np.nan for e in A.BUDGETS]
    ax.bar(x - w / 2, js, w, color="0.35", label="across subjects")
    ax.bar(x + w / 2, jf, w, color="white", edgecolor="black", lw=0.7, label="across folds")
    ax.set_xticks(x); ax.set_xticklabels([f"{100 * e:g}" for e in A.BUDGETS]); ax.set_xlabel("Budget $\\varepsilon$ (%)")
    ax.set_ylabel("Jaccard index"); ax.set_ylim(0, 1.08); ax.legend(frameon=False, loc="upper left"); panel(ax, "b")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_patterns.png"); plt.close(fig)


def fig_cost(table, S):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    names = ["DUET-ISAC", "DUET-static", "Uniform 100 Hz", "Uniform 25 Hz", "Variance-ranked"]
    for j, e in enumerate(A.BUDGETS):
        for i, n in enumerate(names):
            t = A.FAMILIES[n](e)
            if t not in S:
                continue
            x = j + (i - 2) * 0.15
            m, mx = 100 * S[t]["cost"]["mean"] / (100 * e), 100 * S[t]["cost_max"]["max"] / (100 * e)
            ax.plot([x, x], [m, mx], color="0.5", lw=0.8)
            ax.plot(x, m, **{k: v for k, v in STY[n].items() if k in ("marker", "color", "ms", "mfc")}, ls="none", label=n if j == 0 else None)
    ax.axhline(1.0, color="black", lw=0.7, ls="--"); ax.axhline(1.5, color="0.5", lw=0.6, ls=":")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{100 * e:g}" for e in A.BUDGETS]); ax.set_xlabel("Budget $\\varepsilon$ (%)")
    ax.set_ylabel("Realised rate loss / $\\varepsilon$\n(dot: mean; bar to max window)")
    ax.legend(frameon=False, fontsize=5.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_ylim(0.55, 1.6)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_cost.png"); plt.close(fig)


def fig_patterns2(P, meta):
    """(a) learned allocation per budget as a subcarrier raster (fold 0 deployed masks, frequency over windows),
    with the uniform allocation for reference; (b) Jaccard of the learned subsets across folds; (c) selection rate
    of jammed subcarriers relative to the window's overall selection rate."""
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.3, 1, 1], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    ks = np.array([i for i in range(52) if i != 25]) - 26
    rows, labels = [], []
    for e in A.BUDGETS:
        for name in ("DUET-ISAC", "Uniform 50 Hz"):
            fr = P[str(e)][name]["freq"]
            if fr:
                rows.append(fr); labels.append(f"{'DUET' if name == 'DUET-ISAC' else 'Unif.'} {100 * e:g} %")
    im = ax.imshow(np.array(rows), aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
                   extent=[ks[0] - 0.5, ks[-1] + 0.5, len(rows) - 0.5, -0.5])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels)
    ax.set_xlabel("Subcarrier index $k$")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Selection frequency", fontsize=6.2); cb.ax.tick_params(labelsize=5.8)
    panel(ax, "a")
    ax = fig.add_subplot(gs[1])
    x = np.arange(len(A.BUDGETS)); w = 0.38
    for j, (name, fc) in enumerate((("DUET-ISAC", "0.2"), ("DUET-static", "white"))):
        v = [P[str(e)][name]["jacc_folds"] for e in A.BUDGETS]
        ax.bar(x + (j - 0.5) * w, v, w, color=fc, edgecolor="black", lw=0.6, label=name)
    ax.set_xticks(x); ax.set_xticklabels([f"{100 * e:g}" for e in A.BUDGETS]); ax.set_xlabel("Budget $\\varepsilon$ (%)")
    ax.set_ylabel("Jaccard across folds"); ax.set_ylim(0, 1.15); ax.legend(frameon=False, loc="upper left", fontsize=5.6)
    panel(ax, "b")
    ax = fig.add_subplot(gs[2])
    for j, (name, mk) in enumerate((("DUET-ISAC", "o"), ("DUET-static", "s"), ("Uniform 50 Hz", "^"))):
        jr = [P[str(e)][name]["jam_rate"] for e in A.BUDGETS]
        br = [P[str(e)][name]["base_rate"] for e in A.BUDGETS]
        ax.plot(br, jr, marker=mk, ls="none", color="0.1" if j == 0 else "0.5", mfc="white" if j else "0.1", ms=4, label=name)
    lim = [0, 0.9]
    ax.plot(lim, lim, color="0.4", lw=0.6, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Overall selection rate"); ax.set_ylabel("Selection rate of jammed\nsubcarriers")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    panel(ax, "c")
    fig.savefig(f"{FIG}/fig_patterns.png"); plt.close(fig)


def fig_example(subject, fold, e=0.01):
    """(a) reference and synthesised PPG for one 8-s window; (b) interference and echo-notch ground truth over the
    first session with the learned allocation of each window overlaid."""
    meta = np.load(os.path.join(A.OUT, f"testmeta_f{fold}.npz"), allow_pickle=True)
    info, y = meta["info"], meta["y"].astype(np.float32)
    zs = {n: A.load_cfg(t, fold) for n, t in (("DUET-ISAC", A.FAMILIES["DUET-ISAC"](e)), ("Uniform 100 Hz", A.FAMILIES["Uniform 100 Hz"](e)),
                                              ("Variance-ranked", A.FAMILIES["Variance-ranked"](e)))}
    idx = np.where((info[:, 0] == subject) & (info[:, 1] == 0))[0]
    idx = idx[np.argsort(info[idx, 2])]
    # window with the median DUET error in the session
    err = np.array([np.mean((zs["DUET-ISAC"]["yh"][i].astype(np.float32) - y[i]) ** 2) for i in idx])
    w = idx[np.argsort(err)[len(err) // 2]]
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.55)
    ax = fig.add_subplot(gs[0])
    t = np.arange(400) / 50
    ax.plot(t, y[w], color="0.0", lw=1.3, label="Reference PPG")
    for n, ls, c in (("DUET-ISAC", "-", "0.45"), ("Uniform 100 Hz", "--", "0.3"), ("Variance-ranked", ":", "0.2")):
        ax.plot(t, zs[n]["yh"][w].astype(np.float32), ls=ls, color=c, lw=1.0, label=n)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("z-scored PPG")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    panel(ax, "a")
    ax = fig.add_subplot(gs[1])
    sel = np.array([i for i in range(52) if i != 25])
    J = meta["gt"][idx][:, sel, 1]; G = meta["gt"][idx][:, sel, 0]
    tt = info[idx, 2] / 50.0
    bg = np.log10(np.maximum(J, 1)) * 2 + (G < np.percentile(G, 15)) * 0.6       # jammed = dark, deep notch = light grey
    ax.imshow(bg.T, aspect="auto", cmap="Greys", vmin=0, vmax=2.5, origin="lower",
              extent=[tt[0], tt[-1] + 8, sel[0] - 26 - 0.5, sel[-1] - 26 + 0.5], interpolation="nearest")
    M = zs["DUET-ISAC"]["mask"][idx]
    for j, i in enumerate(idx):
        ks = sel[M[j]] - 26
        ax.plot(np.full(len(ks), tt[j] + 4), ks, ls="none", marker="o", ms=2.2, mfc="white", mec="black", mew=0.5)
    ax.set_xlabel("Time in session (s)"); ax.set_ylabel("Subcarrier $k$")
    ax.text(1.01, 0.5, "dark: interference\nlight: echo notch\no: DUET-ISAC selection", transform=ax.transAxes, fontsize=5.8, va="center")
    panel(ax, "b")
    fig.savefig(f"{FIG}/fig_example.png"); plt.close(fig)
    return int(w)


def fig_channel(CH, subj_mse):
    """(a) coherence of the cardiac-band responses of two subcarriers against their separation; (b) rank stability of the
    per-subcarrier cardiac SNR profile against the time between windows; (c) subject MSE against subject cardiac SNR."""
    sids = sorted(CH, key=int)
    coh = np.array([CH[s]["coh"] for s in sids])[:, 1:]
    d = np.arange(1, coh.shape[1] + 1)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axs[0]
    ax.fill_between(d, np.percentile(coh, 25, 0), np.percentile(coh, 75, 0), color="0.85", lw=0)
    ax.plot(d, coh.mean(0), color="0.0", lw=1.2)
    ax.set_xlabel("Subcarrier separation $|k-j|$"); ax.set_ylabel("Cardiac-band coherence"); ax.set_ylim(0, 1)
    panel(ax, "a")
    ax = axs[1]
    lags = sorted(next(iter(CH.values()))["stab"], key=int)
    st = np.array([[CH[s]["stab"][L] for L in lags] for s in sids])
    x = np.array([int(L) * 10 for L in lags])
    ax.errorbar(x, st.mean(0), yerr=st.std(0, ddof=1) / np.sqrt(len(sids)) * 1.96, color="0.0", marker="o", ms=3.5, lw=1.0, capsize=2)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
    ax.set_xlabel("Time between windows (s)"); ax.set_ylabel("Rank correlation of\nper-subcarrier SNR"); ax.set_ylim(0, 0.6)
    panel(ax, "b")
    ax = axs[2]
    xs = [CH[s]["snr_median"] for s in sids if int(s) in subj_mse]
    ys = [subj_mse[int(s)] for s in sids if int(s) in subj_mse]
    ax.scatter(xs, ys, s=7, color="0.3", lw=0)
    ax.set_xlabel("Median cardiac SNR of subject (dB)"); ax.set_ylabel("MSE, DUET-ISAC at 2 %")
    panel(ax, "c")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_channel.png"); plt.close(fig)


def fig_train(meta):
    """(a) validation MSE by epoch at the 2 % budget, mean over folds; (b) training-time rate loss relative to the
    budget by epoch for DUET-ISAC at each budget."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax = axs[0]
    for name, tag in (("DUET-ISAC", "duet_rL_e0.0200"), ("DUET-static", "duet_static_rL_e0.0200"), ("Uniform 100 Hz", "uniform_r0_e0.0200"),
                      ("Variance-ranked", "variance_r1_e0.0200")):
        H = [meta[f"{tag}_f{k}"]["hist"] for k in range(5) if f"{tag}_f{k}" in meta]
        v = np.mean([[h["val"] for h in hh] for hh in H], 0)
        ax.plot(np.arange(1, len(v) + 1), v, label=name, **{k: x for k, x in STY[name].items() if k in ("color", "marker", "ls", "ms", "mfc")}, lw=1.0)
    ax.axvspan(0.5, 3.5, color="0.93", lw=0)
    ax.text(2.0, 0.995, "search", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color="0.35")
    ax.text(5.0, 0.995, "commit", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color="0.35")
    ax.set_xlabel("Fine-tuning epoch"); ax.set_ylabel("Validation MSE ($\\varepsilon$ = 2 %)")
    ax.legend(frameon=False, fontsize=5.6, loc="lower left")
    panel(ax, "a")
    ax = axs[1]
    for e, ls in zip(A.BUDGETS, ("-", "--", "-.", ":")):
        tag = f"duet_rL_e{e:.4f}"
        H = [meta[f"{tag}_f{k}"]["hist"] for k in range(5) if f"{tag}_f{k}" in meta]
        c = np.mean([[h["cost"] / e for h in hh] for hh in H], 0)
        ax.plot(np.arange(1, len(c) + 1), c, color="0.1", ls=ls, marker="o", ms=2.8, lw=1.0, label=f"$\\varepsilon$ = {100 * e:g} %")
    ax.axhline(1.0, color="0.5", lw=0.6, ls="--"); ax.axvspan(0.5, 3.5, color="0.93", lw=0)
    ax.set_xlabel("Fine-tuning epoch"); ax.set_ylabel("Training rate loss / $\\varepsilon$"); ax.set_ylim(0.7, 1.15)
    ax.legend(frameon=False, fontsize=5.6, ncol=2, loc="lower right")
    panel(ax, "b")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_train.png"); plt.close(fig)

"""
duet_analyse.py — subject-level metrics, statistics, Pareto fronts, allocation patterns and stability for the
DUET-ISAC experiments. Reads the per-configuration outputs written by duet_train.py and writes results/duet_*.json.
"""
import os, json, glob, itertools
import numpy as np
from scipy import stats
import metrics as M
RATES = (100, 50, 25)

OUT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "druns")
RES = os.path.join(os.environ.get("CS_WORKDIR", "."), "results")
os.makedirs(RES, exist_ok=True)
FOLDS = range(5)


def load_cfg(tag, k):
    p = os.path.join(OUT, f"{tag}_f{k}.npz")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def subject_metrics(z, meta):
    """Per-subject averages of the session metrics on stitched non-overlapping test windows."""
    yh, y, info = z["yh"].astype(np.float32), meta["y"].astype(np.float32), meta["info"]
    out = {}
    for s in np.unique(info[:, 0]):
        rows = []
        for ses in (0, 1):
            i = np.where((info[:, 0] == s) & (info[:, 1] == ses))[0]
            if len(i) == 0:
                continue
            i = i[np.argsort(info[i, 2])]
            rows.append(M.session_metrics(yh[i], y[i], info[i, 2]))
        d = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        j = info[:, 0] == s
        d["mse"] = float(np.mean((yh[j] - y[j]) ** 2))
        d["cost"] = float(np.mean(z["loss"][j])); d["cost_max"] = float(np.max(z["loss"][j]))
        d["n_sel"] = float(z["mask"][j].sum(1).mean())
        d["rate"] = float(np.mean(np.array(RATES)[z["ridx"][j]]))
        out[int(s)] = d
    return out


def collect(tags):
    table = {}
    for tag in tags:
        per = {}
        for k in FOLDS:
            z = load_cfg(tag, k)
            if z is None:
                continue
            meta = np.load(os.path.join(OUT, f"testmeta_f{k}.npz"), allow_pickle=True)
            per.update(subject_metrics(z, meta))
        if per:
            table[tag] = per
    return table


def summarise(table):
    S = {}
    for tag, per in table.items():
        keys = list(next(iter(per.values())).keys())
        S[tag] = {k: dict(mean=float(np.nanmean([d[k] for d in per.values()])),
                          sd=float(np.nanstd([d[k] for d in per.values()], ddof=1)),
                          max=float(np.nanmax([d[k] for d in per.values()]))) for k in keys}
        S[tag]["n"] = len(per)
    return S


def paired(table, a, b, key, lower_better=True):
    s = sorted(set(table[a]) & set(table[b]))
    x = np.array([table[a][i][key] for i in s]); y = np.array([table[b][i][key] for i in s])
    d = x - y
    if np.allclose(d, 0):
        return dict(n=len(s), p=1.0, rb=0.0, med=0.0)
    w = stats.wilcoxon(x, y, zero_method="wilcox")
    pos, neg = (d > 0).sum(), (d < 0).sum()
    rr = stats.rankdata(np.abs(d[d != 0]))
    rp, rn = rr[d[d != 0] > 0].sum(), rr[d[d != 0] < 0].sum()
    rb = (rn - rp) / (rn + rp) if lower_better else (rp - rn) / (rn + rp)       # positive favours a
    return dict(n=len(s), p=float(w.pvalue), rb=float(rb), med=float(np.median(d)), wins=int(neg if lower_better else pos))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def pareto(points):
    """points: list of (cost, error); returns the non-dominated subset sorted by cost."""
    P = sorted(points)
    front, best = [], np.inf
    for c, e in P:
        if e < best:
            front.append((c, e)); best = e
    return front


def hypervolume(front, ref):
    """2-D hypervolume (area dominated) of a minimisation front with reference point ref=(cost, error)."""
    hv, prev_c = 0.0, None
    pts = [p for p in sorted(front) if p[0] <= ref[0] and p[1] <= ref[1]]
    for i, (c, e) in enumerate(pts):
        c_next = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
        hv += (c_next - c) * (ref[1] - e)
    return hv


def jaccard(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ----------------------------------------------------------------------- experiment-level analysis
BUDGETS = (0.005, 0.01, 0.02, 0.04)
FAMILIES = {
    "DUET-ISAC": lambda e: f"duet_rL_e{e:.4f}",
    "DUET-static": lambda e: f"duet_static_rL_e{e:.4f}",
    "Uniform 100 Hz": lambda e: f"uniform_r0_e{e:.4f}",
    "Uniform 50 Hz": lambda e: f"uniform_r1_e{e:.4f}",
    "Uniform 25 Hz": lambda e: f"uniform_r2_e{e:.4f}",
    "Variance-ranked": lambda e: f"variance_r1_e{e:.4f}",
    "Random": lambda e: f"random_r1_e{e:.4f}",
}
ABL = {"DUET-fixed-period": lambda e: f"duet_fixrate_rL_e{e:.4f}", "DUET-flat": lambda e: f"duet_flat_rL_e{e:.4f}"}
FIXED = {"Fixed-16": "fixed16_r0_e1.0000", "Full band": "full_r0_e1.0000"}


def all_tags(folds=FOLDS):
    tags = [f(e) for f in FAMILIES.values() for e in BUDGETS] + [f(e) for f in ABL.values() for e in (0.01, 0.02)] + list(FIXED.values())
    return tags


def best_uniform(table, e, key="mse", subjects=None):
    """Uniform period with the lowest mean error at budget e (an oracle choice made on the test subjects)."""
    c = {}
    for r in (0, 1, 2):
        t = f"uniform_r{r}_e{e:.4f}"
        if t in table:
            v = [table[t][s][key] for s in (subjects or table[t])]
            c[t] = np.mean(v)
    return min(c, key=c.get)


def analyse(subset_folds=None):
    global FOLDS
    if subset_folds is not None:
        FOLDS = subset_folds
    tags = all_tags()
    table = collect(tags)
    S = summarise(table)
    # Pareto fronts and hypervolume per family (cost = realised mean rate loss in %, error = mean MSE)
    fronts, hv = {}, {}
    for name, f in FAMILIES.items():
        pts = [(100 * S[f(e)]["cost"]["mean"], S[f(e)]["mse"]["mean"]) for e in BUDGETS if f(e) in S]
        fronts[name] = pts
        hv[name] = hypervolume(pareto(pts), (4.5, 1.0))
    allpts = [(p, n) for n, pts in fronts.items() for p in pts] + [((100 * S[t]["cost"]["mean"], S[t]["mse"]["mean"]), n) for n, t in FIXED.items() if t in S]
    global_front = pareto([p for p, _ in allpts])
    on_front = {n: sum(1 for p, m in allpts if m == n and p in global_front) for n in list(FAMILIES) + list(FIXED)}
    # paired statistics: DUET vs each baseline at each budget, MSE and r
    comps, ps = [], []
    for e in BUDGETS:
        a = FAMILIES["DUET-ISAC"](e)
        if a not in table:
            continue
        for name in list(FAMILIES)[1:]:
            b = FAMILIES[name](e)
            if b in table:
                for key, lb in (("mse", True), ("r", False)):
                    d = paired(table, a, b, key, lower_better=lb)
                    comps.append(dict(budget=e, base=name, key=key, **d)); ps.append(d["p"])
        b = best_uniform(table, e)
        d = paired(table, a, b, "mse"); comps.append(dict(budget=e, base="Best uniform (oracle)", key="mse", tag=b, **d)); ps.append(d["p"])
    adj = holm(np.array(ps)) if ps else []
    for c, p in zip(comps, adj):
        c["p_holm"] = float(p)
    return dict(summary=S, fronts=fronts, hv=hv, global_front=global_front, on_front=on_front, comps=comps,
                n_subjects=len(next(iter(table.values()))) if table else 0), table


def patterns(e, folds=FOLDS):
    """Selection frequency per selectable subcarrier, its correlation with echo gain, interference and capacity,
    per-window variability of the learned mask, and Jaccard stability across subjects and folds."""
    out = {}
    for name, f in (("DUET-ISAC", FAMILIES["DUET-ISAC"]), ("DUET-static", FAMILIES["DUET-static"]), ("Uniform 50 Hz", FAMILIES["Uniform 50 Hz"])):
        freq, jac_s, jac_f, top_by_fold, corr = [], [], [], [], dict(G=[], J=[], cap=[], within=[])
        jam_sel, jam_base = [], []
        for k in folds:
            z = load_cfg(f(e), k)
            if z is None:
                continue
            meta = np.load(os.path.join(OUT, f"testmeta_f{k}.npz"), allow_pickle=True)
            M = z["mask"].astype(float)                       # (N, 51)
            sel = np.array([i for i in range(52) if i != 25])
            G = meta["gt"][:, sel, 0]; J = meta["gt"][:, sel, 1]; cap = meta["cap"][:, sel]
            freq.append(M.mean(0))
            # within-window association: is a selected subcarrier stronger / less jammed than an unselected one?
            for i in range(len(M)):
                if 0 < M[i].sum() < M.shape[1]:
                    corr["G"].append(G[i][M[i] > 0].mean() / G[i].mean())
                    corr["cap"].append(cap[i][M[i] > 0].mean() / cap[i].mean())
                    jammed = J[i] > 1.5
                    if jammed.any():
                        jam_sel.append(M[i][jammed].mean()); jam_base.append(M[i].mean())
            # how much the mask changes between consecutive windows of a session (gating activity)
            info = meta["info"]
            ch = []
            for s in np.unique(info[:, 0]):
                for ses in (0, 1):
                    idx = np.where((info[:, 0] == s) & (info[:, 1] == ses))[0]
                    idx = idx[np.argsort(info[idx, 2])]
                    for a_, b_ in zip(idx[:-1], idx[1:]):
                        ch.append(jaccard(M[a_] > 0, M[b_] > 0))
            corr["within"].append(np.mean(ch) if ch else np.nan)
            # subject-level selected sets
            subs = {}
            for s in np.unique(info[:, 0]):
                fs = M[info[:, 0] == s].mean(0)
                n = int(round(M[info[:, 0] == s].sum(1).mean()))
                subs[s] = np.argsort(-fs)[:max(n, 1)]
            for u, v in itertools.combinations(subs, 2):
                a_ = np.zeros(51, bool); a_[subs[u]] = True
                b_ = np.zeros(51, bool); b_[subs[v]] = True
                jac_s.append(jaccard(a_, b_))
            fm = M.mean(0); n = int(round(M.sum(1).mean()))
            t = np.zeros(51, bool); t[np.argsort(-fm)[:max(n, 1)]] = True; top_by_fold.append(t)
        for a_, b_ in itertools.combinations(top_by_fold, 2):
            jac_f.append(jaccard(a_, b_))
        out[name] = dict(freq=np.mean(freq, 0).tolist() if freq else [], jacc_subjects=float(np.mean(jac_s)) if jac_s else np.nan,
                         jacc_folds=float(np.mean(jac_f)) if jac_f else np.nan, gain_ratio=float(np.mean(corr["G"])) if corr["G"] else np.nan,
                         cap_ratio=float(np.mean(corr["cap"])) if corr["cap"] else np.nan,
                         jam_rate=float(np.mean(jam_sel)) if jam_sel else np.nan, base_rate=float(np.mean(jam_base)) if jam_base else np.nan,
                         consecutive_jacc=float(np.nanmean(corr["within"])) if corr["within"] else np.nan)
    return out

"""
run_analysis.py — all numbers and figures of the DUET-ISAC article from the finished runs.
Writes results/*.json and the figures in figures/ (or $DUET_FIGS).
"""
import os, json, glob
import numpy as np
import duet_analyse as A

RES = A.RES


def run_meta():
    """Per-run facts: chosen period, allowance requests and token-bucket clipping, dual trajectory, timing."""
    meta = {}
    for p in sorted(glob.glob(os.path.join(A.OUT, "*_f[0-4].npz"))):
        tag = os.path.basename(p)[:-4]
        if tag.startswith(("testmeta", "pre_")):
            continue
        z = np.load(p, allow_pickle=True)
        d = dict(t_train=float(z["t_train"]), hist=json.loads(str(z["hist"])),
                 rate_counts=np.bincount(z["ridx"], minlength=3).tolist(), n_sel=float(z["mask"].sum(1).mean()),
                 cost_mean=float(z["loss"].mean()), cost_max=float(z["loss"].max()))
        if "allow" in z.files:
            d["allow_mean"] = float(z["allow"].mean()); d["allow_sd"] = float(z["allow"].std())
            if "allow_req" in z.files:
                d["allow_req_mean"] = float(z["allow_req"].mean()); d["allow_req_sd"] = float(z["allow_req"].std())
                d["clipped"] = float(np.mean(z["allow"] < z["allow_req"] - 1e-6))
            d["mask_changes"] = float(np.mean(np.any(z["mask"][1:] != z["mask"][:-1], 1)))
        if "theta" in z.files:
            d["theta"] = z["theta"].tolist()
        meta[tag] = d
    return meta


def main():
    R, table = A.analyse(tuple(range(5)))
    R14, _ = A.analyse((1, 2, 3, 4))
    A.FOLDS = tuple(range(5))
    P = {str(e): A.patterns(e, tuple(range(5))) for e in A.BUDGETS}
    meta = run_meta()
    per_subject = {t: {str(s): v for s, v in d.items()} for t, d in table.items()}
    out = dict(all=R, folds1to4=dict(summary=R14["summary"], hv=R14["hv"], comps=R14["comps"]), patterns=P, meta=meta)
    json.dump(out, open(os.path.join(RES, "duet_results.json"), "w"), default=float)
    json.dump(per_subject, open(os.path.join(RES, "duet_subjects.json"), "w"), default=float)
    return R, table, P, meta


if __name__ == "__main__":
    import data, duet_cost, duet_channel, duet_extra, duet_neff, duet_figs as FG
    from scipy import stats
    duet_cost.main(os.path.join(RES, "duet_cost.json"))
    R, table, P, meta = main()
    duet_channel.main([s for s in range(1, 54) if s not in data.EXCLUDE])
    duet_extra.main()
    duet_neff.main()
    D = json.load(open(os.path.join(RES, "duet_results.json")))
    subj = json.load(open(os.path.join(RES, "duet_subjects.json")))
    T = {t: {int(s): v for s, v in d.items()} for t, d in subj.items()}
    FG.fig_pareto(D["all"]); FG.fig_pairs(D["all"], T); FG.fig_patterns2(D["patterns"], D["meta"]); FG.fig_cost(T, D["all"]["summary"]); FG.fig_train(D["meta"])
    CH = json.load(open(os.path.join(RES, "duet_channel.json")))
    mse = {s: v["mse"] for s, v in T["duet_rL_e0.0200"].items()}
    FG.fig_channel(CH, mse)
    rho = stats.spearmanr([CH[str(s)]["snr_median"] for s in mse], [mse[s] for s in mse])
    json.dump(dict(rho=float(rho.statistic), p=float(rho.pvalue)), open(os.path.join(RES, "duet_snr_corr.json"), "w"))
    meta0 = np.load(os.path.join(A.OUT, "testmeta_f0.npz"), allow_pickle=True)
    info, gt = meta0["info"], meta0["gt"]
    subj0 = max(np.unique(info[:, 0]), key=lambda s: np.mean(gt[(info[:, 0] == s) & (info[:, 1] == 0)][:, :, 1] > 1.5))
    FG.fig_example(int(subj0), 0, 0.01)

"""
duet_neff.py — effective number of independent subcarriers (participation ratio under the measured coherence)
for every allocation and budget, and its rank correlation with the MSE. Writes results/duet_neff.json.
"""
import os, json
import numpy as np
from scipy import stats
import duet_analyse as A

SEL = np.array([i for i in range(52) if i != 25])
FAM = {"DUET-ISAC": "duet_rL", "Uniform 100 Hz": "uniform_r0", "Uniform 50 Hz": "uniform_r1", "Uniform 25 Hz": "uniform_r2",
       "Variance-ranked": "variance_r1", "Random": "random_r1"}


def main():
    CH = json.load(open(os.path.join(A.RES, "duet_channel.json")))
    S = json.load(open(os.path.join(A.RES, "duet_results.json")))["all"]["summary"]
    coh = np.array([CH[s]["coh"] for s in CH]).mean(0); coh[0] = 1.0
    Rho = coh[np.minimum(np.abs(SEL[:, None] - SEL[None, :]), 50)]
    neff = lambda w: w.sum() ** 2 / (w @ Rho @ w)
    out = {}
    for e in A.BUDGETS:
        for name, pre in FAM.items():
            tag = f"{pre}_e{e:.4f}"
            vals = [np.mean([neff(m) for m in A.load_cfg(tag, k)["mask"].astype(float) if m.sum() > 0]) for k in A.FOLDS]
            out[f"{name}|{e}"] = dict(neff=float(np.mean(vals)), n=S[tag]["n_sel"]["mean"], mse=S[tag]["mse"]["mean"])
    v = list(out.values())
    a = stats.spearmanr([x["neff"] for x in v], [x["mse"] for x in v]); b = stats.spearmanr([x["n"] for x in v], [x["mse"] for x in v])
    res = dict(neff=out, coh=coh.tolist(), rho_neff=[float(a.statistic), float(a.pvalue)], rho_n=[float(b.statistic), float(b.pvalue)])
    json.dump(res, open(os.path.join(A.RES, "duet_neff.json"), "w"))
    return res

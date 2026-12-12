"""
duet_extra.py — per-fold means and paired tests on the secondary metrics (heart-rate and foot timing error),
from results/duet_subjects.json and the fold splits. Writes results/duet_extra.json.
"""
import os, json
import numpy as np
from scipy import stats
import duet_analyse as A

BUD = (0.005, 0.01, 0.02, 0.04)


def main():
    subj = json.load(open(os.path.join(A.RES, "duet_subjects.json")))
    T = {t: {int(s): v for s, v in d.items()} for t, d in subj.items()}
    folds = {k: json.load(open(os.path.join(A.OUT, f"split_f{k}.json")))["test"] for k in range(5)}
    per_fold = {}
    for k, test in folds.items():
        per_fold[k] = {"n": len(test)}
        for tag in T:
            v = [T[tag][s]["mse"] for s in test if s in T[tag]]
            per_fold[k][tag] = float(np.mean(v)) if v else None
    tests, ps = [], []
    for e in BUD:
        a = f"duet_rL_e{e:.4f}"
        for base in ("variance_r1", "uniform_r2", "uniform_r0", "uniform_r1"):
            b = f"{base}_e{e:.4f}"
            s = sorted(set(T[a]) & set(T[b]))
            for key in ("hr_mae", "foot_mae_ms", "r"):
                x = np.array([T[a][i][key] for i in s]); y = np.array([T[b][i][key] for i in s])
                ok = np.isfinite(x) & np.isfinite(y)
                w = stats.wilcoxon(x[ok], y[ok])
                tests.append(dict(budget=e, base=base, key=key, med=float(np.median(x[ok] - y[ok])), p=float(w.pvalue), n=int(ok.sum())))
                ps.append(w.pvalue)
    adj = A.holm(np.array(ps))
    for c, p in zip(tests, adj):
        c["p_holm"] = float(p)
    out = dict(per_fold=per_fold, tests=tests)
    json.dump(out, open(os.path.join(A.RES, "duet_extra.json"), "w"))
    return out


if __name__ == "__main__":
    main()

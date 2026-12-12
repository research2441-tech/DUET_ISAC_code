"""
duet_channel.py — how cardiac information is spread over subcarriers and how it moves in time, measured on the
sanitised 100-Hz responses of the benchmark (no model involved). Writes results/duet_channel.json.
"""
import os, json
import numpy as np
import scipy.signal as ss
from scipy import stats

WORK = os.environ.get("CS_WORKDIR", ".")
DUET = os.path.join(WORK, ".cache", "duet")
RES = os.path.join(WORK, "results")
FS = 100
REF = 25
SEL = np.array([i for i in range(52) if i != 25])
WIN = 10 * FS
LAGS = (1, 3, 6, 12)                # in 10-s windows: 10 s, 30 s, 60 s, 120 s


def subject_stats(sid):
    D = np.load(os.path.join(DUET, f"duet{sid:02d}.npz"))
    Q = D["Q100"][SEL].astype(np.complex128)
    b, a = ss.butter(3, [0.7 / (FS / 2), 3.5 / (FS / 2)], "band")
    bn, an = ss.butter(3, [5.0 / (FS / 2), 15.0 / (FS / 2)], "band")
    xc = ss.filtfilt(b, a, Q, axis=1)
    xn = ss.filtfilt(bn, an, Q, axis=1)
    nw = Q.shape[1] // WIN
    snr = np.zeros((nw, len(SEL)))
    coh = np.zeros((nw, 51))
    for w in range(nw):
        s = slice(w * WIN, (w + 1) * WIN)
        pc = np.mean(np.abs(xc[:, s]) ** 2, 1); pn = np.mean(np.abs(xn[:, s]) ** 2, 1)
        snr[w] = 10 * np.log10(pc / (pn * 3.5 / 10 + 1e-30) + 1e-30)      # cardiac-band vs noise power per unit bandwidth
        X = xc[:, s] / (np.linalg.norm(xc[:, s], axis=1, keepdims=True) + 1e-30)
        C = np.abs(X @ X.conj().T)
        for d in range(1, 51):
            coh[w, d] = np.mean(np.diag(C, d))
    # rank stability of the per-subcarrier SNR profile between windows separated by a lag
    stab = {}
    for L in LAGS:
        rs = [stats.spearmanr(snr[i], snr[i + L])[0] for i in range(nw - L)]
        stab[L] = float(np.nanmean(rs))
    # how often the best-SNR subcarrier of a window is in the top quarter of the next window
    top = np.argsort(-snr, 1)
    keep = np.mean([top[i, 0] in top[i + 1, :13] for i in range(nw - 1)])
    spread = float(np.mean(np.percentile(snr, 90, axis=1) - np.percentile(snr, 10, axis=1)))
    return dict(coh=coh.mean(0).tolist(), stab=stab, keep_top=float(keep), spread_db=spread,
                snr_median=float(np.median(snr)), snr_profile_mean=snr.mean(0).tolist())


def main(sids):
    out = {int(s): subject_stats(s) for s in sids}
    json.dump(out, open(os.path.join(RES, "duet_channel.json"), "w"))
    return out

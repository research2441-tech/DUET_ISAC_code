"""
duet_sim.py
DUET-ISAC extension of the semi-synthetic Radio-PPG benchmark.

Physiology (real BIDMC PPG, ECG and respiration; chest displacement; PEP; motion) is generated exactly as
in radio_sim.py. The sensing channel adds what makes subcarrier allocation a real decision:
  * the chest echo arrives over a cluster of paths (direct plus wall-bounced) whose phases drift slowly,
    so frequency notches of the cardiac component move across the band over tens of seconds;
  * narrow-band interference bursts raise the noise floor on a few adjacent subcarriers;
  * a separate communication link has frequency-selective, slowly varying fading, which sets the data
    rate that each subcarrier would carry if it were not used for sensing.
All 52 active subcarriers are kept at the 100 Hz CSI rate after reference-free sanitisation against a
fixed reference pilot (subcarrier index REF), so that any subset and sensing period can be emulated.
"""
import numpy as np
import scipy.signal as ss
from radio_sim import (FS_RAW, FS_CSI, FS, C0, FC, DF, ACTIVE, SESSION_S, _bp, _shift,
                       detect_rpeaks, ppg_feet, load_record)  # noqa: F401

K_ALL = len(ACTIVE)          # 52
REF = 25                     # reference pilot (subcarrier k = -1), always measured, never jammed
SELECTABLE = np.array([i for i in range(K_ALL) if i != REF])


def _slow(rng, n, fs, fc, std):
    """Zero-mean slowly varying process (low-pass filtered white noise), given std."""
    x = rng.normal(0, 1, n + 400)
    x = ss.filtfilt(*ss.butter(2, fc / (fs / 2)), x)[200:200 + n]
    return std * x / (np.std(x) + 1e-12)


def _movavg(Q, k):
    c = np.cumsum(np.pad(Q, ((0, 0), (k // 2, k - k // 2)), mode="edge"), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def simulate_duet(ppg, ecg, resp, sid, snr_db=None):
    rng = np.random.default_rng(1000 + sid)
    rng_m = np.random.default_rng(5000 + sid)
    rng_n = np.random.default_rng(9000 + sid)
    rng_e = np.random.default_rng(13000 + sid)     # echo cluster, interference, comm link
    n_raw = len(ppg)
    dur = n_raw / FS_RAW
    # ---------- physiology (identical to radio_sim.simulate_subject) ----------
    rp = detect_rpeaks(ecg) / FS_RAW
    ppg_f = _bp(ppg, 0.5, 8.0, FS_RAW)
    feet, _ = ppg_feet(ppg_f, FS_RAW)
    rr = np.diff(rp)
    rr_mean = np.median(rr) if len(rr) else 0.8
    pep_s = rng.uniform(0.06, 0.12)
    rr_b = np.r_[rr, rr_mean]
    pep = pep_s * (1 + 0.15 * (rr_b / rr_mean - 1)) + rng.normal(0, 0.004, len(rp))
    onset = rp + pep
    t = np.arange(int(dur * FS_CSI)) / FS_CSI
    rs = np.interp(t, np.arange(n_raw) / FS_RAW, _bp(resp, 0.05, 1.0, FS_RAW))
    lo, hi = np.percentile(rs, [5, 95])
    d_resp = rng.uniform(3e-3, 7e-3) * (rs - np.median(rs)) / max(hi - lo, 1e-9)
    th = rng.uniform(0.045, 0.065)
    th2 = th * rng.uniform(1.2, 1.5)
    rec_amp = rng.uniform(0.2, 0.45)

    def bump(u, s):
        u = np.clip(u, 0, None)
        return (u / s) ** 2 * np.exp(-u / s) / (4 * np.exp(-2))

    a_c = rng.uniform(0.15e-3, 0.4e-3)
    d_card = np.zeros_like(t)
    for o in onset:
        i0, i1 = int(o * FS_CSI), min(len(t), int((o + 1.2) * FS_CSI))
        if i0 >= len(t) or i1 <= 0:
            continue
        u = t[max(i0, 0):i1] - o
        amp = a_c * (1 + 0.1 * rng.normal())
        d_card[max(i0, 0):i1] += amp * (bump(u, th) - rec_amp * bump(u - 0.25, th2))
    drift = np.cumsum(rng.normal(0, 1, len(t)))
    drift = ss.filtfilt(*ss.butter(2, 0.03 / (FS_CSI / 2)), drift)
    drift = 0.8e-3 * drift / (np.std(drift) + 1e-12)
    d_mot = np.zeros_like(t)
    rate0 = rng.uniform(0.2, 0.8)
    n_ev = rng_m.poisson(rate0 * dur / 60)
    for _ in range(n_ev):
        c, L = rng_m.uniform(0, dur), rng_m.uniform(1.0, 3.0)
        amp_m = rng_m.uniform(1e-3, 4e-3)
        i0, i1 = int(c * FS_CSI), min(len(t), int((c + L) * FS_CSI))
        if i1 - i0 < 10:
            continue
        burst = _bp(rng_m.normal(0, 1, i1 - i0 + 64), 0.5, 3.0, FS_CSI)[32:32 + i1 - i0]
        d_mot[i0:i1] += amp_m * burst / (np.std(burst) + 1e-12) * np.hanning(i1 - i0)
    d = d_resp + d_card + drift + d_mot
    # ---------- sensing channel ----------
    fk = FC + ACTIVE * DF
    R0 = rng.uniform(0.6, 1.4)
    P = rng.integers(6, 11)
    tau_p = np.r_[3e-9, 2 * R0 / C0 + rng.exponential(25e-9, P - 1)]
    pw = np.exp(-(tau_p - tau_p.min()) / 30e-9)
    a_p = np.sqrt(pw / 2) * (rng.normal(size=P) + 1j * rng.normal(size=P))
    a_p[0] *= 1.5
    H_static = (a_p[None, :] * np.exp(-2j * np.pi * fk[:, None] * tau_p[None, :])).sum(1)
    alpha = rng.uniform(0.2, 0.5) * np.sqrt(np.mean(np.abs(H_static) ** 2))
    # echo cluster: direct chest echo + L wall-bounced echoes with slowly drifting phase
    L = rng_e.integers(2, 4)
    tau_e = np.r_[0.0, rng_e.uniform(20e-9, 90e-9, L)]
    amp_e = np.r_[1.0, rng_e.uniform(0.5, 0.95, L)]
    ph_e = np.stack([np.zeros(len(t))] + [rng_e.uniform(0, 2 * np.pi) + _slow(rng_e, len(t), FS_CSI, 1 / 30, 1.6)
                                          for _ in range(L)])
    G = (amp_e[:, None, None] * np.exp(1j * ph_e[:, None, :])
         * np.exp(-2j * np.pi * fk[None, :, None] * tau_e[:, None, None])).sum(0)            # (K, T)
    G = G / np.sqrt(np.mean(np.abs(G) ** 2))
    H = H_static[:, None] + alpha * G * np.exp(-2j * np.pi * fk[:, None] * (2 * (R0 + d[None, :]) / C0))
    phi = 2 * np.pi * rng.uniform(-2, 2) * t + np.cumsum(rng.normal(0, 0.02, len(t)))
    eps = rng.normal(0, 1e-9, len(t))
    gain = np.exp(ss.filtfilt(*ss.butter(2, 0.1 / (FS_CSI / 2)), rng.normal(0, 0.3, len(t))))
    H = gain[None, :] * np.exp(1j * phi)[None, :] * np.exp(-2j * np.pi * ACTIVE[:, None] * DF * eps[None, :]) * H
    snr = rng.uniform(22, 32) if snr_db is None else snr_db
    sig_p = np.mean(np.abs(H) ** 2)
    sn = np.sqrt(sig_p / 10 ** (snr / 10) / 2)
    noise_scale = np.ones((K_ALL, len(t)))
    n_int = rng_e.poisson(1.0 * dur / 60)
    jam = []
    for _ in range(n_int):
        w = rng_e.integers(3, 9)
        k0 = rng_e.integers(0, K_ALL - w)
        ks = [k for k in range(k0, k0 + w) if k != REF]
        c, Ld = rng_e.uniform(0, dur), rng_e.uniform(5.0, 20.0)
        i0, i1 = int(c * FS_CSI), min(len(t), int((c + Ld) * FS_CSI))
        noise_scale[ks, i0:i1] *= 10 ** (rng_e.uniform(10, 20) / 20)
        jam.append((k0, w, c, Ld))
    H = H + sn * noise_scale * (rng_n.normal(size=H.shape) + 1j * rng_n.normal(size=H.shape))
    # ---------- reference-free sanitisation at 100 Hz, all subcarriers ----------
    ref = H[REF]
    Q = H * np.conj(ref)[None, :] / (np.abs(ref)[None, :] + 1e-12)
    Q = Q - _movavg(Q, int(4 * FS_CSI))
    # ---------- communication link (separate user), 1-Hz block fading ----------
    n1 = int(dur)
    Lc = 10
    rms = rng_e.uniform(30e-9, 80e-9)
    tau_c = np.sort(rng_e.uniform(0, 4 * rms, Lc)); tau_c[0] = 0
    pc = np.exp(-tau_c / rms); pc /= pc.sum()
    taps = np.zeros((n1, Lc), complex)
    taps[0] = np.sqrt(pc / 2) * (rng_e.normal(size=Lc) + 1j * rng_e.normal(size=Lc))
    rho = 0.97
    for i in range(1, n1):
        taps[i] = rho * taps[i - 1] + np.sqrt(1 - rho ** 2) * np.sqrt(pc / 2) * (rng_e.normal(size=Lc) + 1j * rng_e.normal(size=Lc))
    Hc = taps @ np.exp(-2j * np.pi * (ACTIVE * DF)[None, :] * tau_c[:, None])                  # (n1, K)
    snr_c = 10 ** (rng_e.uniform(18, 28) / 10)
    gam = snr_c * np.abs(Hc) ** 2 / np.mean(np.abs(Hc) ** 2)
    cap = np.log2(1 + gam).T.astype(np.float32)                                              # (K, n1)
    # informativeness ground truth (descriptive only): |G| and interference, 1 Hz
    G1 = np.abs(G[:, ::FS_CSI]).astype(np.float32)
    J1 = noise_scale[:, ::FS_CSI].astype(np.float32)
    # ---------- reference PPG with per-session acquisition offset ----------
    n50 = len(t) // 2
    y = ss.resample_poly(ppg_f, 2, 5)[:n50]
    offs = rng.uniform(-1, 1, 2) * 0.04
    half = int(SESSION_S * FS)
    y = np.r_[_shift(y, FS, offs[0])[:half], _shift(y, FS, offs[1])[half:]]
    return dict(Q100=Q.astype(np.complex64), y=y.astype(np.float32), onset=onset.astype(np.float32),
                rpeak=rp.astype(np.float32), feet=feet.astype(np.float32), offsets=offs.astype(np.float32),
                snr=np.float32(snr), cap=cap, G1=G1, J1=J1, tau_e=tau_e.astype(np.float32),
                n_int=np.int32(n_int), n_motion=np.int32(n_ev))

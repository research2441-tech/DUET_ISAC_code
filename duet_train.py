"""
duet_train.py
Subject-disjoint training and evaluation of DUET-ISAC and the static allocation baselines.

For outer fold k: test = fold k; the other four folds form the training pool, four of whose subjects are
held out for model selection. Every fold first trains one mask-agnostic synthesis network on random
allocations (random subsets of subcarriers at random sensing periods). Every allocation method, learned or
static, then starts from that network and is trained for the same number of epochs on its own allocations,
so that all methods receive identical compute and initialisation.
Results are written per configuration; an interrupted run resumes where it stopped.
Usage: python duet_train.py <fold> [<fold> ...]
"""
import os, sys, time, json, copy
import numpy as np
import torch
import torch.nn.functional as F
import data as Dm
import duet_models as DM

WORK = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache")
DUET = os.path.join(WORK, "duet")
OUT = os.path.join(WORK, "druns"); os.makedirs(OUT, exist_ok=True)
CFG = dict(stride=400, batch=64, pre_epochs=22, pre_lr=2e-3, ft_epochs=6, ft_lr=1e-3, wd=1e-4, seed=0,
           tau0=1.0, tau1=0.1, dual_lr=0.5, mu_max=20.0, pol_lr=1e-2, search_epochs=3)
BUDGETS = (0.005, 0.01, 0.02, 0.04)


# ----------------------------------------------------------------------- data (precomputed per fold)
def load_subject(sid):
    D = np.load(os.path.join(DUET, f"duet{sid:02d}.npz"))
    return dict(Q=D["Q100"], y=D["y"], cap=D["cap"], G1=D["G1"], J1=D["J1"])


def pilot_ctx(Q, a100, cap_win):
    """Coarse per-subcarrier statistics from data-frame echoes at 5 Hz inside the window (no sensing overhead):
    log dynamic power, log first-difference power (noise proxy), relative link capacity, and their unnormalised
    ratio (an echo SNR proxy whose window-level average tells the gate how hard the window is)."""
    q5 = Q[:, a100:a100 + 2 * Dm.T_IN:20]
    mag = np.abs(q5)
    f1 = np.log10(np.var(mag - mag.mean(1, keepdims=True), 1) + 1e-12)
    f2 = np.log10(np.mean(np.abs(np.diff(q5, axis=1)) ** 2, 1) + 1e-12)
    snr = np.clip((f1 - f2) / 2.0, -3, 3)                            # scale-free echo SNR proxy (absolute level kept)
    f1 = f1 - np.median(f1); f2 = f2 - np.median(f2)
    return np.stack([f1, f2, cap_win / cap_win.mean(), snr], 1).astype(np.float32)


def build_set(sids, stride):
    X, C, CAP, Y, INFO, GT = [], [], [], [], [], []
    for s in sids:
        D = load_subject(s)
        for ses in (0, 1):
            for st in Dm.window_starts(stride):
                a50 = ses * Dm.SESSION + st - Dm.CTX
                a100 = 2 * a50
                q = D["Q"][:, a100:a100 + 2 * Dm.T_IN]
                sec = slice(a100 // 100, max(a100 // 100 + 1, (a100 + 2 * Dm.T_IN) // 100))
                cap = D["cap"][:, sec].mean(1)
                C.append(pilot_ctx(D["Q"], a100, cap)); CAP.append(cap.astype(np.float32))
                X.append(np.stack([q.real, q.imag]).astype(np.float32))
                y = D["y"][a50:a50 + Dm.T_IN][-Dm.T_OUT:]
                Y.append(((y - y.mean()) / (y.std() + 1e-6)).astype(np.float32))
                INFO.append((s, ses, st))
                GT.append(np.stack([D["G1"][:, sec].mean(1), D["J1"][:, sec].mean(1)], 1).astype(np.float32))
    X = torch.from_numpy(np.stack(X))
    Xr = torch.cat([DM.all_rates(X[i:i + 128]) for i in range(0, len(X), 128)]).half()      # (N, R, 2, K, 496)
    return dict(X=Xr, ctx=torch.from_numpy(np.stack(C)), cap=torch.from_numpy(np.stack(CAP)),
                y=torch.from_numpy(np.stack(Y)), info=np.array(INFO), gt=np.stack(GT))


def batches(S, shuffle, rng, bs=None):
    n = len(S["y"]); bs = bs or CFG["batch"]
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        j = torch.from_numpy(idx[i:i + bs])
        yield S["X"][j].float(), S["ctx"][j], S["cap"][j], S["y"][j], j


def augment(X, gen):
    """Common phase rotation and complex noise (10% of per-subcarrier RMS) at every sensing rate."""
    B = X.shape[0]
    ph = torch.rand(B, generator=gen) * 2 * np.pi
    c, s = torch.cos(ph)[:, None, None, None], torch.sin(ph)[:, None, None, None]
    re, im = X[:, :, 0], X[:, :, 1]
    re, im = c * re - s * im, s * re + c * im
    rms = torch.sqrt((re ** 2 + im ** 2).mean(-1, keepdim=True)) + 1e-9
    re = re + 0.1 * rms / np.sqrt(2) * torch.randn(re.shape, generator=gen)
    im = im + 0.1 * rms / np.sqrt(2) * torch.randn(im.shape, generator=gen)
    return torch.stack([re, im], 2)


def split(k):
    folds = Dm.subject_folds()
    test = folds[k]
    pool = sorted(sum([folds[j] for j in range(5) if j != k], []))
    rng = np.random.default_rng(200 + k)
    val = sorted(rng.choice(pool, 4, replace=False).tolist())
    return dict(train=[s for s in pool if s not in val], val=val, test=test)


def variance_rank(train_sids):
    """Cardiac-band (0.7-3.5 Hz) variance share of each selectable subcarrier on training subjects."""
    import scipy.signal as ss
    sos = ss.butter(3, [0.7, 3.5], "bandpass", fs=100, output="sos")
    acc = np.zeros(DM.K_ALL)
    for s in train_sids:
        Q = load_subject(s)["Q"]
        z = ss.sosfiltfilt(sos, np.concatenate([Q.real, Q.imag]), axis=1)
        v = z.var(1); v = v[:DM.K_ALL] + v[DM.K_ALL:]
        acc += v / v.sum()
    return acc[DM.SEL.numpy()] / len(train_sids)


# ----------------------------------------------------------------------- allocation helpers
def make_policy(cfg, k, var_rank):
    m = cfg["method"]
    if m.startswith("duet"):
        return DM.LearnedAllocator(gated=(m != "duet_static"), learn_rate=(m != "duet_fixrate"),
                                   learn_allow=(m != "duet_flat"), fixed_rate=1)
    ridx = cfg["rate"]
    n = cfg.get("n_keep", DM.n_affordable(cfg["eps"], ridx))
    rng = np.random.default_rng(1000 + k)
    kind = {"uniform": "uniform", "random": "random", "variance": "variance", "fixed16": "uniform", "full": "all"}[m]
    return dict(score=torch.tensor(DM.static_scores(kind, n, rng=rng, var_rank=var_rank), dtype=torch.float32), ridx=ridx)


def allocate(policy, ctx, cap, eps, allow=None):
    """Deployed allocation: (B, K) sensing mask, (B, R) one-hot period and (B,) rate loss of each window.
    A learned policy takes the most probable period and fills eps x allowance in its priority order; the
    allowance is the expected multiplier of the policy unless a token-bucket value is passed in `allow`."""
    B = ctx.shape[0]
    if isinstance(policy, dict):
        ridx = torch.full((B,), policy["ridx"], dtype=torch.long)
        z = DM.feasible_round(policy["score"][None].expand(B, -1), ridx, cap, eps)
        w = F.one_hot(ridx, len(DM.RATES)).float()
        m = DM.full_mask(z)
        return m, w, DM.rate_loss(m, w, cap)
    inc, rt, al = policy.logits(ctx)
    ridx = rt.argmax(1)
    if allow is None:
        allow = expected_allow(al)
    z = DM.feasible_round(inc, ridx, cap, eps * allow, fill=True)
    w = F.one_hot(ridx, len(DM.RATES)).float()
    m = DM.full_mask(z)
    return m, w, DM.rate_loss(m, w, cap)


def expected_allow(al):
    return (F.softmax(al, 1) * torch.tensor(DM.ALLOW)).sum(1)


def token_bucket(a, info, cmax=1.0):
    """Causal per-session budget controller. Each window earns one budget unit and may spend its requested
    allowance only up to the credit available, so the mean allowance of every session is at most one."""
    out = np.array(a, dtype=np.float64)
    for key in sorted(set(map(tuple, info[:, :2].tolist()))):
        idx = np.where((info[:, 0] == key[0]) & (info[:, 1] == key[1]))[0]
        idx = idx[np.argsort(info[idx, 2])]
        c = 0.0
        for i in idx:
            out[i] = min(out[i], c + 1.0)
            c = min(c + 1.0 - out[i], cmax)
    return out


def random_alloc(B, gen):
    """Random allocations for mask-agnostic pretraining: log-uniform number of subcarriers, random period."""
    n = torch.clamp(torch.exp(torch.rand(B, generator=gen) * np.log(len(DM.SEL))).round().long(), 1, len(DM.SEL))
    r = torch.argsort(torch.rand(B, len(DM.SEL), generator=gen), 1)
    z = (r < n[:, None]).float()
    w = F.one_hot(torch.randint(0, len(DM.RATES), (B,), generator=gen), len(DM.RATES)).float()
    return DM.full_mask(z), w


def forward(net, X, m, w):
    x = (X * w[:, :, None, None, None]).sum(1)
    return net(x, m, w)


def search_loss(net, policy, X, ctx, cap, y, eps, tau, gen):
    """Search-phase objective. Priorities are Gumbel-perturbed and every candidate mask is budget-feasible.
    The sensing period enters as an exact expectation over the three periods at the nominal allowance; the
    allowance enters as an exact expectation over its three levels at the currently most probable period
    (five forward passes per batch). Gradients reach the priorities through the relaxation around the cut."""
    B = X.shape[0]
    inc, rt, al = policy.logits(ctx)
    prio = inc + tau * DM.gumbel(inc.shape, gen)
    M, Lr = DM.relaxed_masks(prio, cap, eps, tau)                     # (B, R, A, |SEL|), (B, R, A)
    pr, pa = F.softmax(rt, 1), F.softmax(al, 1)
    a1 = DM.ALLOW.index(1.0)
    Xa = augment(X, gen)

    def loss_at(r_vec, a):
        w = F.one_hot(r_vec, len(DM.RATES)).float()
        Mx = M[torch.arange(B), r_vec, a]
        yh = forward(net, Xa, DM.full_mask(Mx), w)
        return ((yh - y) ** 2).mean(-1)
    Lw = torch.zeros(B, len(DM.RATES))
    for r in range(len(DM.RATES)):
        if policy.learn_rate or r == policy.fixed_rate:
            Lw[:, r] = loss_at(torch.full((B,), r, dtype=torch.long), a1)
    fid = (pr * Lw).sum(1)
    rstar = pr.detach().argmax(1)
    cost_r = (pr * Lr[:, :, a1]).sum(1)
    if policy.learn_allow:
        La = torch.stack([Lw[torch.arange(B), rstar] if a == a1 else loss_at(rstar, a) for a in range(len(DM.ALLOW))], 1)
        fid = fid + (pa * (La - La[:, a1:a1 + 1].detach())).sum(1)
        cost = (pa * Lr[torch.arange(B), rstar]).sum(1)
    else:
        cost = cost_r
    return fid.mean(), (cost.mean() - eps) / eps, cost.detach()


def evaluate(net, policy, S, eps, bucket=False):
    net.eval(); out = dict(yh=[], mask=[], ridx=[], loss=[])
    learned = not isinstance(policy, dict)
    A = None
    if learned:
        with torch.no_grad():
            A = torch.cat([expected_allow(policy.logits(S["ctx"][i:i + 512])[2]) for i in range(0, len(S["y"]), 512)])
        if bucket:
            A_req = A.numpy().copy()
            A = torch.from_numpy(token_bucket(A_req, S["info"])).float()
            out["allow_req"] = [A_req.astype(np.float32)]
        out["allow"] = [A.numpy().astype(np.float32)]
    with torch.no_grad():
        for X, ctx, cap, y, j in batches(S, False, None, 128):
            m, w, rl = allocate(policy, ctx, cap, eps, None if A is None else A[j])
            out["yh"].append(forward(net, X, m, w).numpy().astype(np.float16))
            out["mask"].append(m[:, DM.SEL].numpy().astype(bool)); out["ridx"].append(w.argmax(1).numpy().astype(np.int8))
            out["loss"].append(rl.numpy().astype(np.float32))
    o = {k: np.concatenate(v) for k, v in out.items()}
    o["mse"] = float(np.mean((o["yh"].astype(np.float32) - S["y"].numpy()) ** 2))
    return o


# ----------------------------------------------------------------------- training stages
def pretrain(k, tr, va, log):
    path = os.path.join(OUT, f"pre_f{k}.pt")
    net = DM.SynthNet()
    if os.path.exists(path):
        net.load_state_dict(torch.load(path)); return net
    torch.manual_seed(k); gen = torch.Generator().manual_seed(k); rng = np.random.default_rng(k)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["pre_lr"], weight_decay=CFG["wd"])
    E = CFG["pre_epochs"]; nb = int(np.ceil(len(tr["y"]) / CFG["batch"]))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, CFG["pre_lr"], total_steps=E * nb, pct_start=0.1)
    t0 = time.time(); hist = []
    for ep in range(E):
        net.train(); tl = n = 0
        for X, ctx, cap, y, j in batches(tr, True, rng):
            m, w = random_alloc(len(y), gen)
            L = F.mse_loss(forward(net, augment(X, gen), m, w), y)
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
            tl += float(L.detach()) * len(y); n += len(y)
        full = dict(score=torch.ones(len(DM.SEL)), ridx=0)
        vm = evaluate(net, full, va, 1.0)["mse"]
        hist.append((ep, tl / n, vm)); log(f"pre f{k} ep{ep} train {tl/n:.4f} val(full band) {vm:.4f} {time.time()-t0:.0f}s")
    torch.save(net.state_dict(), path)
    json.dump(dict(hist=hist, t=time.time() - t0), open(os.path.join(OUT, f"pre_f{k}.json"), "w"))
    return net


def run_config(k, cfg, sets, var_rank, pre, log):
    tag = f"{cfg['method']}_r{cfg.get('rate', 'L')}_e{cfg['eps']:.4f}_f{k}"
    path = os.path.join(OUT, tag + ".npz")
    if os.path.exists(path):
        return
    tr, va, te = sets
    torch.manual_seed(100 + k); gen = torch.Generator().manual_seed(100 + k); rng = np.random.default_rng(100 + k)
    net = copy.deepcopy(pre)
    policy = make_policy(cfg, k, var_rank)
    learned = not isinstance(policy, dict)
    groups = [dict(params=list(net.parameters()), lr=CFG["ft_lr"])]
    if learned:
        groups.append(dict(params=list(policy.parameters()), lr=CFG["pol_lr"]))
    opt = torch.optim.AdamW(groups, weight_decay=CFG["wd"])
    E = CFG["ft_epochs"]; nb = int(np.ceil(len(tr["y"]) / CFG["batch"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E * nb)
    mu, best, best_state, hist, eps = 0.0, 1e9, None, [], cfg["eps"]
    t0 = time.time()
    for ep in range(E):
        net.train(); S_ = max(CFG["search_epochs"] - 1, 1)
        tau = CFG["tau0"] * (CFG["tau1"] / CFG["tau0"]) ** (min(ep, S_) / S_)
        tl = tc = n = 0
        search = learned and ep < CFG["search_epochs"]
        if learned and ep == CFG["search_epochs"]:
            policy.requires_grad_(False)                                  # commit: allocation frozen as deployed
        for X, ctx, cap, y, j in batches(tr, True, rng):
            if search:
                fid, viol, rl = search_loss(net, policy, X, ctx, cap, y, eps, tau, gen)
                L = fid + mu * viol
                mu = float(np.clip(mu + CFG["dual_lr"] * float(viol.detach()), 0.0, CFG["mu_max"]))
            else:
                with torch.no_grad():
                    m, w, rl = allocate(policy, ctx, cap, eps)
                fid = F.mse_loss(forward(net, augment(X, gen), m, w), y)
                L = fid
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
            tl += float(fid.detach()) * len(y); tc += float(rl.detach().mean()) * len(y); n += len(y)
        ov = evaluate(net, policy, va, eps)
        hist.append(dict(ep=ep, train=tl / n, cost=tc / n, val=ov["mse"], val_cost=float(ov["loss"].mean()), mu=mu, tau=tau))
        log(f"{tag} ep{ep} train {tl/n:.4f} cost {100*tc/n:.2f}% val {ov['mse']:.4f} vcost {100*ov['loss'].mean():.2f}% mu {mu:.2f} {time.time()-t0:.0f}s")
        if ov["mse"] < best and (not learned or ep >= CFG["search_epochs"]):
            best = ov["mse"]
            best_state = (copy.deepcopy(net.state_dict()), copy.deepcopy(policy.state_dict()) if learned else None)
    net.load_state_dict(best_state[0])
    if learned:
        policy.load_state_dict(best_state[1])
    t_train = time.time() - t0
    ot = evaluate(net, policy, te, eps, bucket=learned)
    extra = {}
    if learned:
        extra = dict(theta=policy.theta.detach().numpy(), psi=policy.psi.detach().numpy())
        with torch.no_grad():
            inc, rt, al = policy.logits(te["ctx"])
        extra["inc_logit"] = inc.detach().numpy().astype(np.float16)
        extra["phi"] = policy.phi.detach().numpy()
        torch.save(policy.state_dict(), os.path.join(OUT, tag + "_policy.pt"))
    torch.save(net.state_dict(), os.path.join(OUT, tag + "_net.pt"))
    np.savez_compressed(path, **ot, **extra, hist=json.dumps(hist), t_train=t_train, cfg=json.dumps(cfg))
    log(f"{tag} done: test mse {ot['mse']:.4f} cost {100*ot['loss'].mean():.2f}% max {100*ot['loss'].max():.2f}% ({t_train/60:.1f} min)")


def configs():
    C = []
    for e in BUDGETS:
        C += [dict(method="duet", eps=e), dict(method="duet_static", eps=e)]
        C += [dict(method="uniform", eps=e, rate=r) for r in (0, 1, 2)]
        C += [dict(method="variance", eps=e, rate=1), dict(method="random", eps=e, rate=1)]
    C += [dict(method=m, eps=e) for e in (0.01, 0.02) for m in ("duet_fixrate", "duet_flat")]
    C += [dict(method="fixed16", eps=1.0, rate=0, n_keep=16), dict(method="full", eps=1.0, rate=0, n_keep=51)]
    return C


def run_fold(k, log=print):
    S = split(k)
    json.dump(S, open(os.path.join(OUT, f"split_f{k}.json"), "w"))
    t0 = time.time()
    tr, va, te = build_set(S["train"], CFG["stride"]), build_set(S["val"], CFG["stride"]), build_set(S["test"], CFG["stride"])
    np.savez_compressed(os.path.join(OUT, f"testmeta_f{k}.npz"), y=te["y"].numpy().astype(np.float16), info=te["info"], gt=te["gt"],
                        cap=te["cap"].numpy(), ctx=te["ctx"].numpy())
    log(f"fold {k}: train {len(tr['y'])} val {len(va['y'])} test {len(te['y'])} windows; built in {time.time()-t0:.0f}s")
    vr = variance_rank(S["train"]); np.save(os.path.join(OUT, f"varrank_f{k}.npy"), vr)
    pre = pretrain(k, tr, va, log)
    for cfg in configs():
        run_config(k, cfg, (tr, va, te), vr, pre, log)
    log(f"fold {k} done")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for a in sys.argv[1:]:
        k = int(a)
        lf = open(os.path.join(OUT, f"log_f{k}.txt"), "a")
        def log(s, lf=lf):
            print(s, flush=True); lf.write(s + "\n"); lf.flush()
        run_fold(k, log)

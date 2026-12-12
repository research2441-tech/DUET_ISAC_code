"""
duet_cost.py — parameter counts, multiply-accumulate counts and single-thread CPU latency of the allocation
policy (gate + rounding) and of the synthesis network, for one 9.92-s window.
"""
import time, json, os
import numpy as np
import torch
import torch.nn as nn
import duet_models as DM


def macs(model, *inputs):
    """Multiply-accumulates of Conv1d/Conv2d/Linear/ConvTranspose layers, counted with forward hooks."""
    total = [0]

    def hook(m, i, o):
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d)):
            k = int(np.prod(m.kernel_size)) * (m.in_channels // m.groups)
            total[0] += k * o.numel()
        elif isinstance(m, nn.Linear):
            total[0] += m.in_features * o.numel()
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.Linear))]
    with torch.no_grad():
        model(*inputs)
    for h in hs:
        h.remove()
    return total[0]


def latency(fn, reps=200, warm=20):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t)), 1e3 * float(np.percentile(t, 95))


def main(out_json):
    torch.set_num_threads(1)
    net = DM.SynthNet().eval()
    pol = DM.LearnedAllocator().eval()
    B = 1
    x = torch.randn(B, 2, DM.K_ALL, 496); ctx = torch.randn(B, DM.K_ALL, 4)
    cap = torch.rand(B, DM.K_ALL) * 5 + 1
    w = torch.zeros(B, len(DM.RATES)); w[:, 1] = 1
    m = torch.ones(B, DM.K_ALL)

    def alloc():
        with torch.no_grad():
            inc, rt, al = pol.logits(ctx)
            r = rt.argmax(1)
            a = (torch.softmax(al, 1) * torch.tensor(DM.ALLOW)).sum(1)
            return DM.feasible_round(inc, r, cap, 0.02 * a, fill=True)

    def synth():
        with torch.no_grad():
            return net(x, m, w)
    res = dict(
        params_synth=sum(p.numel() for p in net.parameters()),
        params_policy=sum(p.numel() for p in pol.parameters()),
        params_gate=sum(p.numel() for p in pol.gate.parameters()),
        macs_synth=macs(net, x, m, w), macs_gate=macs(pol.gate, ctx),
        lat_alloc_ms=latency(alloc), lat_synth_ms=latency(synth, reps=100),
        threads=1, torch=torch.__version__)
    json.dump(res, open(out_json, "w"), indent=1)
    return res


if __name__ == "__main__":
    print(main(os.path.join(os.environ.get("CS_WORKDIR", "."), "results", "duet_cost.json")))

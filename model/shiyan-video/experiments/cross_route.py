"""Mixed sequences and paired AV overfit: route head gradients through the actual sequence graph."""

import torch


def route(net, hidden, full, audio, keep, audit=False):
    assert 0 <= keep <= 1
    params = (net.compress.weight, net.visual.analysis, net.sound.analysis.weight)
    # Only the path through the time trunk is shared. Preserve head-side codec
    # gradients that have already accumulated (including direct supervision).
    names = ("compress", "visual", "sound")
    if hasattr(net, "reader"):
        params += tuple(net.reader.parameters())
        names += tuple("reader." + name for name, _ in net.reader.named_parameters())
    before = [p.grad.clone() if p.grad is not None else 0 for p in params]

    def vjp(g):
        return torch.autograd.grad(
            hidden, params, grad_outputs=g, retain_graph=True, allow_unused=True
        )

    v, a = vjp(full - audio), vjp(audio)
    hidden.backward(full)
    stats = {}
    for i, (name, p) in enumerate(zip(names, params, strict=True)):
        own, foreign = (v[i], a[i]) if i != 2 else (a[i], v[i])
        if own is None:
            assert foreign is None
            continue
        if audit:
            x, y = own.flatten(), foreign.flatten()
            xy = x @ y
            stats[name] = [
                float(t)
                for t in (
                    x.norm(),
                    y.norm(),
                    xy / (x.norm() * y.norm()).clamp_min(1e-30),
                    1 + keep * xy / (x @ x).clamp_min(1e-30),
                    (p.grad - before[i] - own - foreign).norm()
                    / (x.norm() + y.norm()).clamp_min(1e-30),
                )
            ]
        if keep != 1:
            p.grad.copy_(before[i] + own + keep * foreign)
    return stats

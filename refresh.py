"""A mixed predictive distribution from the monotone map of historical levels."""

import math

import numpy as np
import torch
from torch import nn


def fit_clock(raw, meta, *, stream=False):
    # All statistics below use only the training partition. Work in blocks of channels.
    cfg = meta["cfg"]
    l, h, c = cfg["L"], cfg["H"], cfg["C"]
    x = (raw - meta["mean"].numpy()) / meta["std"].numpy()
    # One-sided support is eligible only at tied endpoints of the training sample.
    edges = np.stack((x.min(0), x.max(0)))
    cnt = np.stack([(x == v).sum(0) for v in edges])
    meta["clock_limits"] = torch.tensor(edges[:, :, None], dtype=torch.float32)
    meta["clock_enabled"] = torch.tensor((cnt > 1)[:, :, None], dtype=torch.float32)
    unit = np.abs(np.diff(x, axis=0)).mean(0).clip(min=1.0e-6)
    r = np.r_[0.0, np.exp(-1.0 / (2.0 ** np.arange(-1, math.ceil(math.log2(h)) + 1))), 1.0]
    survival = r[:, None] ** np.arange(h + 1)
    change = survival[:, :h] - survival[:, 1:]
    entries = np.column_stack([change, survival[:, -1]])
    labels = []
    for i in range(0, c, 8):
        slab = np.lib.stride_tricks.sliding_window_view(x[:, i : i + 8], h + 1, axis=0)
        a = slab[..., 0].copy()
        b = a.copy()
        target = [np.ones(a.shape[1])]
        for k in range(1, h + 1):
            a = np.minimum(a, slab[..., k])
            b = np.maximum(b, slab[..., k])
            target.append(np.exp(-(b - a) / unit[None, i : i + a.shape[1]]).mean(0))
        labels.append(np.stack(target, axis=-1))
    target = np.vstack(labels)
    # For a stationary clock use all subinterval survival probabilities from one reference law.
    prob = np.column_stack([target[:, :h] - target[:, 1:], target[:, -1]])
    assert prob.min() > -1.0e-10 and np.max(abs(prob.sum(1) - 1.0)) < 1.0e-8
    prior = np.ones((c, len(r))) / len(r)
    eff = max(1.0, (len(x) - h) / h)
    for _ in range(100):
        share = prior * ((prob / (prior @ entries).clip(min=1.0e-12)) @ entries.T)
        prior = (eff * share + 1.0 / len(r)) / (eff + 1.0)
    ref = prior @ survival
    lag = 2 ** np.arange(0, int(math.floor(math.log2(l - 1))) + 1)

    def ft(a):
        return torch.tensor(a, dtype=torch.float32)

    meta.update(
        clock_prior=ft(prior),
        clock_empirical=ft(target),
        clock_scale=ft(unit[:, None]),
        clock_survival=ft(survival),
        clock_ref=ft(ref[:, 1:]),
    )
    if not stream:
        ids = np.arange(h)[None, :] - np.arange(h)[:, None]
        conv = change[:, ids.clip(min=0)] * (ids >= 0)
        mat = (prior @ conv.reshape(len(r), -1)).reshape(c, h, h)
        inv = np.linalg.inv(mat)
        assert np.max(abs(inv @ mat - np.eye(h))) < 1.0e-9
        meta.update(clock_operator=ft(conv), clock_inverse=ft(inv))
    meta.update(
        clock_history=ft(r[:, None] ** lag),
        clock_lag=torch.tensor(lag, dtype=torch.long),
    )


def attach(model, meta):
    for name, val in meta.items():
        if name.startswith("clock_"):
            model.register_buffer(name, val)
    k = len(meta["clock_lag"])
    r = len(meta["clock_survival"])
    model.duration = nn.Parameter(torch.zeros(2 * k, r))
    model.read_speed = nn.Parameter(torch.zeros(128, r))
    model.vote = nn.Parameter(torch.zeros(2 * k, model.h))
    model.level_count = int(math.ceil(math.sqrt(model.l)))
    model.register_buffer("prefix_matrix", torch.ones(model.level_count, model.level_count).triu(1))
    model.context_strength = nn.Parameter(torch.zeros(128, model.h))
    model.exposure = nn.Parameter(torch.zeros(4, model.h))


def forecast(model, path, x, token, scale, inp):
    old = x[..., -1:]
    rev = x.flip(-1)
    width = (rev.cummax(-1).values - rev.cummin(-1).values).index_select(-1, model.clock_lag)
    recent = (-width / model.clock_scale).exp()
    typical = model.clock_prior @ model.clock_history
    local = recent - typical
    graph = model.fixed / (1.0 + model.fixed.sum(-1, True))
    speed = torch.cat((local, graph @ local), -1)
    logits = model.clock_prior.log() + speed @ model.duration + token @ model.read_speed
    p = logits.softmax(-1)
    survive = p @ model.clock_survival[:, 1:]
    model.survival = survive
    m = old + ((1.0 - survive) / (1.0 - model.clock_ref)) * (path - old)
    b = scale.clamp_min(1.0e-6)
    # Estimate the change in density at a level from its historical occupancy,
    # last occurrence, and the timescale of the current horizon.
    a, n, age = levels(x, model.level_count)
    count = (n - 1.0).clamp_min(0.0) / (model.l - 1.0)
    stat = torch.stack((torch.ones_like(count), count, 1.0 / (age + 1.0), (age == 0).float()), -1)
    strength = token @ model.context_strength
    tilt = (stat @ model.exposure).transpose(-2, -1)
    active = 2.0 * (tilt + strength.unsqueeze(-1)).sigmoid()
    z = (a.unsqueeze(-2) - m.unsqueeze(-1)) / b.unsqueeze(-1)
    w = active * count.unsqueeze(-2) / torch.sqrt(1.0 + z.square())
    motion = (old - inp.flip(-1).index_select(-1, model.clock_lag)) / (
        model.clock_scale * model.clock_lag.float().sqrt()
    )
    u = motion / torch.sqrt(1.0 + motion.square())
    strength = graph.sum(-1, True)
    signed = (torch.cat([u, strength * u], -1) @ model.vote).tanh() * torch.exp(-abs(m - old) / b)
    law = distribution(m, b, a, w, model.prefix_matrix, signed)
    law.update(path=path, old=old, count=n, age=age)
    model.dist = law


def levels(x, k):
    length = x.shape[-1]
    seq, idx = torch.sort(x, stable=True)
    ends = torch.cat(
        (seq[..., 1:] != seq[..., :-1], torch.ones_like(seq[..., :1], dtype=torch.bool)), -1
    )
    col = torch.arange(length, device=x.device)
    runstart = torch.cat((torch.ones_like(ends[..., :1]), ends[..., :-1]), -1)
    start = torch.where(runstart, col, 0).cummax(-1).values
    n = (col + 1 - start) * ends
    key = n * (length + 1) + idx
    sel = key.topk(k, -1).indices.sort(-1).values
    return (
        seq.gather(-1, sel),
        n.gather(-1, sel).float(),
        (length - 1 - idx.gather(-1, sel)).float(),
    )


def primitives(t, v):
    # v is P(positive)-P(negative) around the latent location.
    plus = t >= 0
    r = torch.where(plus, t, -t)
    tail = 0.5 * torch.exp(-r) * torch.where(plus, 1.0 + v, 1.0 - v)
    cdf = torch.where(plus, 1.0 - tail, tail)
    G = torch.where(plus, t - v, 0.0) + tail
    K = torch.where(
        plus, 0.75 - 0.25 * v.square() - tail + 0.5 * tail.square(), tail - 0.5 * tail.square()
    )
    return cdf, G, K


def distribution(m, b, a, w, prefix_matrix, v):
    knots = a.unsqueeze(-2)
    rel = (knots - m.unsqueeze(-1)) / b.unsqueeze(-1)
    total = w.sum(-1)
    before = 2.0 * (w @ prefix_matrix) - total.unsqueeze(-1)
    left = rel + before
    right = left + 2.0 * w
    fl, gl, kl = primitives(left, v.unsqueeze(-1))
    fr, gr, kr = primitives(right, v.unsqueeze(-1))
    diff = gr - gl
    avg = v + diff.sum(-1) - total
    rec = dict(
        v=v,
        m=m,
        b=b,
        a=a,
        w=w,
        left=left,
        right=right,
        fl=fl,
        fr=fr,
        mass=fr - fl,
        total=total,
        stdmean=avg,
        mean=m + b * avg,
        integ=diff,
        spread=0.75 - 0.25 * v.square() - (kr - kl).sum(-1),
    )
    return rec


def forecast_score(law, y):
    m, b, a, w, avg, diff, total = [law[k] for k in ("m", "b", "a", "w", "stdmean", "integ", "total")]
    lo = a.unsqueeze(-2) < y.unsqueeze(-1)
    std = (y - m) / b
    t = std + 2.0 * (lo * w).sum(-1) - total
    G = primitives(t, law["v"])[1] - (lo * diff).sum(-1)
    return b * (avg - std + 2.0 * G - law["spread"])


def observed_mean(model, law, x):
    # A history can rule out a previously plausible bound.
    lo, hi = model.clock_limits.unbind(0)
    down, up = model.clock_enabled.unbind(0)
    down = down * (x.amin(-1, True) >= lo)
    up = up * (x.amax(-1, True) <= hi)
    m, b, v, W = law["m"], law["b"], law["v"], law["total"]
    # W is the cumulative strength of the candidate intervals in scale units.
    # The soft adjustment moves the tails towards their admissible bounds.
    chance = -torch.expm1(-W)
    center = law["mean"]
    # When admissible, all observed levels lie inside the bounds. Outside,
    # T translates each tail towards the center by b*W. Integrate exactly.
    put = primitives((lo - m) / b - W, v)[1]
    call = primitives((m - hi) / b - W, -v)[1]
    return center + b * chance * (down * put - up * call)

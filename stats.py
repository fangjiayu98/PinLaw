"""Training statistics for the continuous law and cross-channel evidence."""

import math
import os
import tempfile
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from torch.nn import functional as F
from observation import identify, matrices, products


def grid(c):
    l, h = c["L"], c["H"]
    if min(l, h) < 8:
        raise ValueError("At least eight history and forecast steps are required")
    # Choose complete blocks when possible. Prime horizons keep the final
    # partial block in the numerical / full-horizon objectives.
    ceiling = min(l, h) // 4
    p = next((j for j in range(ceiling, 1, -1) if h % j == 0), ceiling)
    return p, math.ceil(l / p), math.ceil(h / p), max(1, (p - 1) // 3)


def calendar(c):
    p = c.get("P") or grid(c)[0]
    if not 2 <= p <= c["L"]:
        raise ValueError("Calendar period must be between 2 and history length.")
    return p


def peer_evidence(logs, lag):
    """[batch, series, time]. Same-slot changes of each series vs the other series.
    Return log odds of the fraction of variation linearly shared in the same direction.
    The transformation has no access to the forecast interval or column names.
    """
    if logs.size(-1) <= lag or logs.size(1) == 1:
        return torch.full_like(logs[..., :1], -12.0)
    delta = logs[..., lag:] - logs[..., :-lag]
    delta = delta - delta.mean(-1, True)
    other = (delta.sum(1, True) - delta) / (logs.size(1) - 1)
    explained = (
        F.cosine_similarity(delta, other, dim=-1, eps=1.0e-6).unsqueeze(-1).clamp_min(0)
    ).square()
    return torch.logit(explained, eps=1.0e-5)


def shared_weight(logs, lag, prior):
    # Sorting gives the same lower median without nondeterministic CUDA indices.
    k = (logs.size(1) - 1) // 2
    local = peer_evidence(logs, lag).sort(dim=1).values[:, k : k + 1]
    return (prior + local).sigmoid()


def build(raw, cfg):
    l, h = cfg["L"], cfg["H"]
    p = calendar(cfg)
    scaler = StandardScaler().fit(raw)
    v = torch.tensor(scaler.transform(raw), dtype=torch.float32)
    if len(v) < l + h:
        raise ValueError("Not enough complete training windows")
    ix = torch.arange(len(v) - l - h + 1)
    chunks = max(1, 8388608 // (v.size(1) * l))
    hist = v.unfold(0, l, 1)
    stds = torch.cat([hist[part].std(-1, unbiased=False) for part in ix.split(chunks)])
    tau = stds.median(0).values.clamp_min(0.001)
    cycles = v[: len(v) // p * p].unflatten(0, (-1, p)).transpose(1, 2)
    zz = cycles - cycles.mean(-1, True)
    reg = (0.15 * tau[:, None]).square()
    profile = (zz / torch.sqrt(zz.square().mean(-1, True) + reg)).mean(0)
    if not cfg.get("P"):
        profile.zero_()
    vel = F.normalize(v.diff(dim=0).T, dim=1, eps=0.001)
    fixed = (vel @ vel.T).square() * (1.0 - torch.eye(v.shape[1]))
    meta = dict(
        cfg=cfg,
        training_rows=len(raw),
        tau=tau,
        profile=profile,
        graph=fixed,
        mean=torch.from_numpy(scaler.mean_),
        std=torch.from_numpy(scaler.scale_),
    )
    # Estimate the between-cycle fraction of log size variation in a common
    # training chart. S @ pinv(S+N) is the linear least-squares projection.
    offset = meta["mean"] / meta["std"]
    logs = 0.5 * torch.log(
        (cycles.double() + offset[None, :, None]).square()
        + (0.2 * tau.double()[None, :, None]).square()
    )
    phase = logs.mean(0)
    centered = logs - phase
    slow = centered.mean(-1)
    within = centered - slow.unsqueeze(-1)
    S = slow.T @ slow / len(logs)
    residuals = within.transpose(-1, -2).reshape(-1, within.size(1))
    N = residuals.T @ residuals / len(residuals)
    G = S @ torch.linalg.pinv(S + N, hermitian=True)
    assert torch.isfinite(G).all()
    prior = peer_evidence(logs.transpose(0, 1).flatten(1).unsqueeze(0), p).median().float()
    # Reference weight averaged over complete training windows.
    smooth_log = 0.5 * torch.log((v + offset.float()).square() + (0.2 * tau).square())
    views = smooth_log.unfold(0, l, 1)
    weights = torch.cat([shared_weight(views[i], p, prior) for i in ix.split(256)])
    meta.update(
        offset=offset.float(),
        lp=phase.float(),
        transport=G.float(),
        prior=prior,
        constant_weight=weights.mean(),
        training_rows=len(raw),
    )
    return meta


def fractional(ret, l, h):
    # Median scaling of increment energy at dyadic lengths. Only allow
    # persistent mean-reversion across scales to move the drift forecast.
    r = ret - ret.mean(0)
    cs = np.vstack((np.zeros(r.shape[1]), r.cumsum(0)))
    k = 2 ** np.arange(1, int(math.log2(min(l, h))) + 1)
    power = np.vstack([((cs[d:] - cs[:-d]) ** 2).mean(0) for d in k])
    exponents = np.log(np.maximum(power, 1.0e-15) / np.maximum((r * r).mean(0), 1.0e-15)) / np.log(
        k[:, None]
    )
    a = np.clip(np.median(exponents, axis=0), 1.0e-3, 1.0)
    t = np.arange(l + h - 1)
    # Both solves use only past rows of the lag covariance.
    d = np.abs(t[None, :] - t[: l - 1, None])
    kernels = []
    whiten = []
    logdet = []
    for exponent in a:
        R = (np.abs(d - 1) ** exponent + (d + 1) ** exponent - 2 * d**exponent) * 0.5
        root = np.linalg.cholesky(R[: l - 1, : l - 1])
        whiten.append(np.linalg.inv(root))
        logdet.append(2.0 * np.log(root.diagonal()).sum())
        kernels.append(np.linalg.solve(R[: l - 1, : l - 1], R[: l - 1, l - 1 :]).T.cumsum(0))
    return (
        torch.tensor(np.asarray(kernels), dtype=torch.float32),
        a.tolist(),
        torch.tensor(np.asarray(whiten), dtype=torch.float32),
        torch.tensor(logdet, dtype=torch.float32)[:, None],
    )


def cross_evidence(x, l, h, period):
    # Calibration on successive subintervals of the training partition only.
    # At cutoff j: estimate the predictable increment from the past via
    # regularized conditional expectation, then evaluate on the next part.
    n, c = x.shape
    bank = np.lib.stride_tricks.sliding_window_view(x, l + h, axis=0)
    loc = bank[..., l - 1 : l]
    y = bank[..., l:] - loc
    cut = np.linspace(n // 2, n, 4, dtype=int)
    # Lag contrasts at logarithmic spacings, plus one seasonal difference
    # for every phase seen in the last period. No calendar or column labels.
    idx = np.unique(np.r_[2 ** np.arange(0, int(np.log2(l - 1)) + 1), np.arange(1, min(period + 1, l))])
    lag = bank[..., l - 1 - idx] - loc
    err = np.zeros((c, h))
    base = np.zeros((c, h))
    errors = []
    states = []
    for end, stop in zip(cut[:-1], cut[1:]):
        a = end - l - h + 1
        b = end - l
        d = stop - l - h + 1
        if min(a, d - b) < 1:
            continue
        fold = np.zeros((d - b, c, h))
        for ch in range(c):
            u = np.ascontiguousarray(lag[:a, ch])
            v = y[:a, ch]
            K = u.T @ u
            ridge = np.trace(K) / len(K) * np.sqrt(len(K) / max(1.0, a / h))
            K.flat[:: len(K) + 1] += max(ridge, 1.0e-9)
            beta = np.linalg.solve(K, u.T @ v)
            e = y[b:d, ch]
            fitted = np.ascontiguousarray(lag[b:d, ch]) @ beta
            # Each lead retains its own score. Compare in original standardized units.
            fold[:, ch] = e - fitted
            err[ch] += ((fitted - e) ** 2).sum(0)
            base[ch] += (e**2).sum(0)
        errors.append(fold)
        states.append(y[b:d])
    score = (base - err) / np.maximum(base, 1.0e-10)
    amplitude = np.sqrt((y * y).mean(0)).clip(1.0e-5)
    return score, amplitude, np.concatenate(errors, axis=0), np.concatenate(states, axis=0)


def fingerprints(samples, links):
    n, c, h = samples.shape
    u = samples.reshape(n, -1)
    v = u - u.mean(0, dtype=np.float64).astype(u.dtype)
    v /= np.maximum(np.linalg.norm(v, axis=0), 1.0e-8)
    # Gram matrices plus independent noise from effective trajectories.
    corr = np.zeros_like(links, dtype=float)
    for i, nbr in enumerate(links):
        for start in range(0, len(nbr), 256):
            sl = slice(start, start + 256)
            corr[i, sl] = (v[:, sl] * v[:, nbr[sl]]).sum(0)
    shrink = n / (n + h * np.log(c * h))
    return torch.tensor(shrink * corr, dtype=torch.float32), shrink


@contextmanager
def _endpoints(n, h):
    """Keep only the first and most recent channel in the spatial cycle.

    Map this scratch buffer when it exceeds 64 MiB. The temporary file is
    owned by this call. No per-dataset cache survives normal or failed runs.
    """
    shape = (2, 2, n, h)
    if np.prod(shape) * 4 <= 64 * 1024**2:
        yield np.empty(shape, dtype=np.float32)
        return
    with tempfile.TemporaryFile(dir=os.environ.get("PIN_STATS_TMP") or None) as handle:
        cache = np.memmap(handle, dtype=np.float32, mode="w+", shape=shape)
        try:
            yield cache
        finally:
            cache._mmap.close()


def _edge_products(a, b, shift=0):
    """Per-lead products, keeping the original float32 reduction in time."""
    n, h = a.shape
    out = np.empty(h, dtype=np.float64)
    col = (np.arange(h) - shift) % h
    for start in range(0, h, 256):
        sl = slice(start, start + 256)
        out[sl] = (a[:, sl] * b[:, col[sl]]).sum(0)
    return out


def _accumulate(scores, samples, cache, perm, start, lag):
    n, tile, h = samples.shape
    # Normalize each channel in float32 using a float64 mean.
    for j in range(tile):
        idx = start + j
        channel = perm[idx]
        v = np.array(samples[:, j, :], dtype=np.float32, order="C", copy=True)
        v -= v.mean(0, dtype=np.float64).astype(v.dtype)
        v /= np.maximum(np.linalg.norm(v, axis=0), 1.0e-8)
        for k, shift in enumerate((1, lag, h // 2)):
            scores[k, channel] = _edge_products(v, v, shift)
        if idx == 0:
            cache[0] = v
        else:
            scores[3, channel] = _edge_products(v, cache[1])
        cache[1] = v
        if idx + 1 == len(perm):
            scores[3, perm[0]] = _edge_products(cache[0], v)


def streamed_evidence(x, l, h, period, perm, lag):
    """Use the same three temporal edges and one spatial ring as PinLaw.

    Regression fits are per-channel. Visiting the channels in the order of
    the ring makes the spatial neighbor the preceding column, except for a
    single wraparound. Every regression and each directed edge is used once.
    """
    n, c = x.shape
    cut = np.linspace(n // 2, n, 4, dtype=int)
    rows = sum(
        stop - end - h + 1
        for end, stop in zip(cut[:-1], cut[1:])
        if min(end - l - h + 1, stop - end - h + 1) > 0
    )
    if rows < 1:
        raise ValueError("Insufficient train-only calibration windows for this horizon")
    shrink = rows / (rows + h * np.log(c * h))
    skill = np.empty((c, h), dtype=np.float64)
    amp = np.empty_like(skill)
    corr = np.empty((2, 4, c, h), dtype=np.float64)
    # Limit the size of [training rows, tile, leads] float64 intermediates.
    # Avoid a singleton final tile when there are at least two channels.
    step = min(12, max(2, 2**24 // (n * h)))
    with _endpoints(rows, h) as cache:
        start = 0
        while start < c:
            end = min(c, start + step)
            if end == c - 1:
                end = c
            ids = perm[start:end]
            tile = np.ascontiguousarray(x[:, ids])
            a, b, folds, states = cross_evidence(tile, l, h, period)
            assert folds.shape == states.shape == (rows, len(ids), h)
            skill[ids] = a
            amp[ids] = b
            _accumulate(corr[0], folds, cache[0], perm, start, lag)
            _accumulate(corr[1], states, cache[1], perm, start, lag)
            del folds, states, tile
            start = end
    phase, state = torch.tensor(shrink * corr.reshape(2, 4, -1), dtype=torch.float32).unbind()
    return skill, amp, phase, state, shrink


def prepare(raw, cfg, *, stream=False):
    l, h = cfg["L"], cfg["H"]
    p = build(raw, cfg)
    x = StandardScaler().fit_transform(raw)
    graph = identify(raw, l)
    if stream and not graph and x.shape[1] * h * (l + h) > 2**23:
        # Every channel has the same identity operator. A singleton channel
        # broadcasts in observe's einsum, including when product identities
        # are present. If no equations apply, observe returns raw directly.
        parent = np.arange(x.shape[1])
        offset = np.zeros(x.shape[1])
        M = np.pad(np.eye(h, dtype=np.float32), ((0, 0), (l, 0)))[None]
    else:
        parent, M, offset = matrices(l, h, p["mean"].numpy(), p["std"].numpy(), graph)
    roots = parent == np.arange(x.shape[1])
    dx = np.diff(x, axis=0)
    period = calendar(cfg)
    n = len(dx) // period
    bank = dx[: n * period].reshape(n, period, -1)
    signal = (bank.mean(0) ** 2).mean(0)
    noise = bank.var(0).mean(0) / n
    # Shrink evidence below the complexity cost of searching over L lags.
    energy = float(np.median((signal / np.maximum(noise, 1.0e-12))[roots]))

    score = (energy - 1.0) * math.sqrt(period - 1.0) - math.log(l)
    p.update(max_phase=math.exp(min(score, 0.0)), support_index=score)
    # Linear multiple correlation of the innovations, restricted to roots.
    cross = dx[:, roots]
    cov = np.atleast_2d(np.cov(cross.T))
    cov += np.eye(len(cov)) * max(1.0e-10, cov.trace() / len(cov) * 1.0e-6)
    rho = np.zeros(x.shape[1])
    rho[roots] = np.clip(1 - 1 / (np.diag(cov) * np.diag(np.linalg.inv(cov))), 0, 1)
    seq = np.lib.stride_tricks.sliding_window_view(x, l + h, axis=0)
    last = seq[..., l - 1 : l]
    carry = np.clip(
        np.einsum("tch,tc->ch", seq[..., l:], last[..., 0]) / np.maximum((last**2).sum(0), 1e-10),
        0,
        1,
    )
    strength = np.sqrt(rho)[:, None]
    influence = (1.0 - carry) * strength / (1.0 + strength)
    physical_floor = 0.2 * raw.std(0)
    ret = np.diff(raw, axis=0) * raw[:-1] / np.maximum(raw[:-1] ** 2 + physical_floor**2, 1.0e-20)
    positive = raw.min(0) > 0.0
    ret[:, ~positive] = dx[:, ~positive]
    p.update(positive_chart=torch.tensor(positive[:, None]))
    growth = ret.mean(0)
    p["past_kernel"], p["powers"], p["whiten"], p["logdet"] = fractional(ret, l, h)
    p.update(return_scale=torch.full((raw.shape[1], 1), 0.04))
    # For a local-level model with measurement noise, the negative
    # lag-one covariance estimates the observation noise variance.
    v = (dx * dx).mean(0)
    nr = np.clip(-(dx[1:] * dx[:-1]).mean(0) / np.maximum(v, 1.0e-10), 0, 0.5)

    def ft(a):
        return torch.as_tensor(a, dtype=torch.float32)

    # Fixed degree permutation graphs, so the marginal cancels exactly
    # between the paired and unpaired likelihoods. No labels in pair choices.
    c = x.shape[1]
    links = np.arange(c * h).reshape(c, h)
    lag = grid(cfg)[0]
    # Cycle through channels in order of a train-only covariance eigenvector.
    V = dx / np.maximum(np.linalg.norm(dx, axis=0), 1.0e-8)
    _, basis = np.linalg.eigh(V.T @ V)
    perm = np.argsort(basis[:, -1])
    nbr = np.empty_like(perm)
    nbr[perm] = np.roll(perm, 1)
    neighbors = np.asarray(
        [np.roll(links, j, axis=1).ravel() for j in (1, lag, h // 2)] + [links[nbr].ravel()]
    )
    if stream:
        skill, amp, phase, state, discount = streamed_evidence(x, l, h, period, perm, lag)
    else:
        # Compute chronological error moments in channel tiles.
        tiled = []
        for j in range(0, x.shape[1], 12):
            skill_j, amp_j, fo, st = cross_evidence(x[:, j : j + 12], l, h, period)
            tiled.append((skill_j, amp_j, fo.astype(np.float32), st.astype(np.float32)))
        skill, amp, folds, states = [
            np.concatenate(f, axis=ax) for f, ax in zip(zip(*tiled), (0, 0, 1, 1))
        ]
        del tiled, fo, st
        phase, discount = fingerprints(folds, neighbors)
        del folds
        state, _ = fingerprints(states, neighbors)
        del states
    p.update(
        neighbors=torch.tensor(neighbors, dtype=torch.long),
        phase_corr=phase,
        state_corr=state,
        discount=float(discount),
    )
    independent = len(x) / (2.0 * np.arange(1, h + 1))
    evidence = np.logaddexp(0.0, independent * skill - 1.0)
    odds = evidence**2 / (1.0 + evidence) + 1.0 / l
    p.update(skill=ft(skill), movement=ft(amp), gate0=ft(np.log(odds)))
    p.update(
        energy=energy,
        observation=graph,
        root_mask=ft(roots),
        parents=torch.tensor(parent),
        operator=ft(M),
        offset_obs=ft(offset[:, None]),
        identities=products(raw, graph),
        private=ft(1.0 - strength),
        linear=ft(dx.mean(0)[:, None]),
        drift=ft(growth[:, None]),
        noise=ft(nr[:, None]),
        shrink=ft(influence),
    )
    return p

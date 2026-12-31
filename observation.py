"""Identify and parameterize a causal observation graph in original units."""

import numpy as np


def identify(raw, l):
    n, c = raw.shape
    inx = np.arange(l - 1, n)
    # Search over the entire observed window. Each half of the training table
    # has to support the same equation at near recording precision.
    best = np.full(c, np.inf)
    picked = np.zeros(c, int)
    source = np.arange(c)
    cs = np.vstack((np.zeros(c), np.cumsum(raw, axis=0)))
    # The extrema avoid division by tiny noise for almost constant channels.
    s = np.maximum(raw.std(0), 1.0e-10)
    for d in range(2, l + 1):
        avg = (cs[l:] - cs[l - d : n + 1 - d]) / d
        dist = []
        for sel in (inx < n // 2, inx >= n // 2):
            # Compare the physical units, without fitting slope, intercept or shift.
            base = raw[inx[sel]].mean(0)
            x = raw[inx[sel]] - base
            y = avg[sel] - base
            delta = base[:, None] - base[None, :]
            diff = (x * x).mean(0)[:, None] + (y * y).mean(0)[None, :] - 2 * x.T @ y / len(x)
            diff += 2 * delta * (x.mean(0)[:, None] - y.mean(0)[None, :]) + delta**2
            dist.append(np.sqrt(np.maximum(0, diff)) / s[:, None])
        err = np.maximum(*dist)
        np.fill_diagonal(err, np.inf)
        j = err.argmin(1)
        gap = err.min(1)
        b = (gap < best) & (raw.std(0) > 1.0e-10)
        best[b] = gap[b]
        picked[b] = d
        source[b] = j[b]
    exact = best < 1.0e-4
    graph = []
    # Only direct observations of an unconstrained source. Reject cycles.
    for i in range(c):
        j = int(source[i])
        d = int(picked[i])
        if not (exact[i] and not exact[j]):
            continue
        test = (cs[l:, j] - cs[l - d : n + 1 - d, j]) / d
        rmse = np.sqrt(np.mean((test - raw[l - 1 :, i]) ** 2))
        assert rmse / s[i] < 1.0e-4
        graph.append(
            dict(
                target=i,
                source=j,
                length=d,
                relative_rmse=float(rmse / s[i]),
                max_half_rmse=float(best[i]),
            )
        )
    return graph


def matrices(l, h, mean, std, edges):
    c = len(mean)
    A = np.zeros((c, h, l + h), float)
    idx = np.arange(c)
    bias = np.zeros(c)
    for j in range(c):
        A[j, :, l:] = np.eye(h)
    for e in edges:
        i, j, d = e["target"], e["source"], e["length"]
        idx[i] = j
        bias[i] = (mean[j] - mean[i]) / std[i]
        A[i] = 0.0
        for r in range(h):
            A[i, r, l + r + 1 - d : l + r + 1] = std[j] / (std[i] * d)
    return idx, A, bias


def products(raw, edges):
    # Search on positive free variables. An equation must hold in each
    # chronological half under a common, training-only unit conversion.
    n, c = raw.shape
    used = {e["target"] for e in edges}
    eligible = [
        j for j in range(c) if raw[:, j].min() > 0 and raw[:, j].std() > 1e-10 and j not in used
    ]
    log = np.log(np.maximum(raw, 1e-20))
    found = []
    cov = np.atleast_2d(np.cov(log.T, bias=True))
    diag = np.diag(cov)
    for it, i in enumerate(eligible):
        for j in eligible[it + 1 :]:
            v = log[:, i] + log[:, j]
            # A globally centered combination must have variance below 1e-8
            # whenever its mean-square is below 1e-8 on BOTH halves.
            possible = diag[i] + diag[j] + 2 * cov[i, j] + diag - 2 * (cov[i] + cov[j])
            for k in np.flatnonzero(possible < 1.01e-8):
                k = int(k)
                if k not in eligible:
                    continue
                if k in (i, j):
                    continue
                d = v - log[:, k]
                err = max(np.mean(z * z) ** 0.5 for z in np.array_split(d - d.mean(), 2))
                if err < 1.0e-4:
                    found.append((float(err), i, j, k, float(d.mean())))
    eq = []
    for err, i, j, k, q in sorted(found):
        if any(y in used for y in (i, j, k)):
            continue
        used.update((i, j, k))
        eq.append(dict(a=int(i), b=int(j), total=int(k), log_factor=q, half_log_rmse=err))
    return eq

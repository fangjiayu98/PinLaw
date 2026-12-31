"""Choose a descriptive clock from historical recurrence, never from forecast scores."""

import numpy as np
import torch


def phase_statistics(z, d):
    n, c = z.shape
    assert n == d["train"] and c == d["channels"]
    p = d["period"]
    limit = max(p, min(4 * max(d["L"], d["H"]), n // 12))
    distances = []
    for q in range(p, limit + 1, p):
        delta = z[q:] - z[:-q]
        distances.append((q, float(np.mean(delta**2))))
    q = min(distances, key=lambda e: e[1])[0]
    bank = np.stack(
        [np.stack([z[j::q].mean(0), np.median(z[j::q], axis=0), z[j::q].std(0)]) for j in range(q)]
    )
    loc = 0.5 * (bank[:, 0] + bank[:, 1])
    scale = np.sqrt(0.5 * (bank[:, 2] ** 2 + (bank[:, 2] ** 2).mean(0)) + q / n)
    return (
        torch.tensor(loc, dtype=torch.float32),
        torch.tensor(scale, dtype=torch.float32),
        dict(P=p, Q=q, rows=n, distances=distances),
    )

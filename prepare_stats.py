"""Rebuild PinLaw training statistics from the bundled time series."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import refresh
from protocol import load, spec
from report import DATASETS, HORIZONS
from stats import prepare


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "rebuilt" / "stats"


def season(z, p, l, h):
    """Compute seasonal location, spread and repeatability on the training partition."""
    n = len(z)
    bank = np.stack(
        [np.stack([z[j::p].mean(0), np.median(z[j::p], axis=0), z[j::p].std(0)]) for j in range(p)]
    )
    loc = 0.5 * (bank[:, 0] + bank[:, 1])
    scale = np.sqrt(0.5 * (bank[:, 2] ** 2 + (bank[:, 2] ** 2).mean(0)) + p / n)
    # Replicated seasonal variance beyond the nominal clock. Cross-product
    # of phase means on disjoint cycles debiases noise in the mean estimate.
    a = n // 2
    centered = z - np.stack([z[j::p].mean(0) for j in range(p)])[np.arange(n) % p]
    signal = []
    for q in range(2 * p, min(4 * max(l, h), n // 6) + 1, p):
        r = (a // q) * q
        m = (n - r) // q * q
        u = centered[:r].reshape(-1, q, z.shape[1]).mean(0)
        v = centered[r : r + m].reshape(-1, q, z.shape[1]).mean(0)

        def contrast(b):
            w = b.reshape(-1, p, b.shape[-1])
            return w - w.mean(0, keepdims=True)

        signal.append(float((contrast(u) * contrast(v)).mean() / max(1.0e-8, (centered**2).mean())))
    return (
        torch.tensor(loc, dtype=torch.float32),
        torch.tensor(scale, dtype=torch.float32),
        max([0.0] + signal),
    )


@threadpool_limits.wrap(limits=4)
def prepare_task(dataset, horizon, output_dir):
    """Fit statistics using only the training rows and save them in the task layout."""
    root = Path(__file__).resolve().parent
    output_dir = Path(output_dir).resolve()
    if any(
        output_dir.is_relative_to(root / name) for name in ("stats", "records", "checkpoints", "data")
    ):
        raise ValueError("Choose a separate output directory for the rebuilt statistics.")
    task = f"{dataset}_{horizon}"
    d = spec(task)
    raw, _, _ = load(d)
    if raw.shape != (d["train"], d["channels"]):
        raise ValueError(f"Incorrect training shape for {task}")
    cfg = dict(L=d["L"], H=d["H"], C=d["channels"], P=d["period"], batch=128)
    z = StandardScaler().fit_transform(raw)
    loc, scale, power = season(z, cfg["P"], cfg["L"], cfg["H"])
    # Stream the per-channel regressions for panels with over 2**30 scalar leads.
    stream = raw.size * horizon > 2**30
    meta = prepare(raw, cfg, stream=stream)
    refresh.fit_clock(raw, meta, stream=stream)
    meta.update(typical=loc, spread=scale, period_power=float(power))
    for key, value in meta.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite training statistic {key} for {task}")
    dest = Path(output_dir) / dataset / f"{horizon}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(meta, dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    for dataset in args.datasets:
        for horizon in args.horizons:
            print(f"Preparing {dataset} H={horizon}", flush=True)
            print(prepare_task(dataset, horizon, args.output), flush=True)


if __name__ == "__main__":
    main()

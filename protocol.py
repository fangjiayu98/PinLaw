"""Chronological data slices and calendar features for PinLaw."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from report import HORIZONS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SETTINGS = json.loads((DATA / "settings.json").read_text(encoding="utf-8"))


def spec(name):
    dataset, horizon = name.rsplit("_", 1)
    if dataset not in SETTINGS or int(horizon) not in HORIZONS:
        raise ValueError(f"Unknown task {name}")
    return dict(SETTINGS[dataset], task=name, H=int(horizon))


def load(d, full=False):
    """Return a T x C float64 matrix, calendar dates and channel order."""
    path = DATA / (d["task"].rsplit("_", 1)[0] + ".npz")
    stop = d["rows"] if full else d["train"]
    with np.load(path, allow_pickle=False) as series:
        x = series["values"]
        idx = pd.DatetimeIndex(series["timestamps"][:stop])
        cols = series["channels"].tolist()
    if (
        x.shape != (d["rows"], d["channels"])
        or len(set(cols)) != d["channels"]
        or len(idx) != stop
        or not idx.is_unique
        or not idx.is_monotonic_increasing
        or not np.isfinite(x[:stop]).all()
    ):
        raise ValueError(f"Invalid input data in {path}")
    return x[:stop], idx, cols


def clock(idx, period):
    # Calendar harmonics at the last observed time.
    if period == 24:
        slot = np.asarray(idx.hour)
    elif period in (48, 96, 144, 288):
        slots = {48: 4, 96: 4, 144: 6, 288: 12}[period]
        slot = (np.asarray(idx.hour) * slots + np.asarray(idx.minute) // (60 // slots)) % period
    elif period in (7, 5):
        slot = np.asarray(idx.dayofweek) % period
    else:
        raise ValueError(period)
    angle = 2 * np.pi * slot[:, None] * np.arange(1, 12) / period
    return np.column_stack((np.cos(angle), np.sin(angle))).astype("float32")

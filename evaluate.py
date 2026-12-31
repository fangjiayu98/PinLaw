"""Recompute rolling MSE and MAE directly from the PinLaw checkpoints."""

import argparse
import gc
import math
import os
import sys
import subprocess
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from net import PinLaw
from protocol import ROOT, clock, load, spec
from report import DATASETS, HORIZONS, SEEDS, build_report
from train import configure


def prepare_series(d, device):
    """Keep double-precision targets and use float32 for the model."""
    raw, dates, _ = load(d, full=True)
    z = StandardScaler().fit(raw[: d["train"]]).transform(raw)
    histories = torch.tensor(z, dtype=torch.float32, device=device).unfold(0, d["L"], 1)
    phase = torch.tensor(clock(dates, d["period"]), device=device)
    return z, histories, phase


def restore(stats, weights, device):
    meta = dict(stats)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    meta["typical"] = state["typical"].T
    meta["spread"] = state["spread"].T
    model = PinLaw(meta)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def batches(d, max_batch=None):
    """Group consecutive forecast origins by memory budget."""
    h, c = d["H"], d["channels"]
    origins = np.arange(d["first"], d["rows"] - h + 1)
    size = min(128, max(1, 100000 // (c * h)), max(1, 4200 // c))
    if max_batch is not None:
        size = min(size, max_batch)
    return np.array_split(origins, math.ceil(len(origins) / size))


@torch.inference_mode()
def errors(model, d, series, block):
    z, histories, phase = series
    ii = torch.tensor(block, device=histories.device)
    start = ii - d["L"]
    pred = model(histories.index_select(0, start), start, phase.index_select(0, ii - 1))[0]
    delta = pred.transpose(1, 2).cpu().numpy() - z[block[:, None] + np.arange(d["H"])]
    return np.column_stack((block, np.square(delta).mean((1, 2)), np.abs(delta).mean((1, 2))))


def score(model, d, series, max_batch, output):
    blocks = batches(d, max_batch)
    parts = []
    last = time.monotonic()
    for n, block in enumerate(blocks, start=1):
        parts.append(errors(model, d, series, block))
        if time.monotonic() - last > 20:
            print(f"  {n}/{len(blocks)} batches", flush=True)
            last = time.monotonic()
    table = np.concatenate(parts)
    if not np.isfinite(table).all():
        raise FloatingPointError(f"Non-finite output for {d['task']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output, table, fmt=["%d", "%.17g", "%.17g"], delimiter=",", header="origin,mse,mae", comments=""
    )
    return len(table), float(table[:, 1].mean()), float(table[:, 2].mean())


def evaluate(args):
    out = args.output.resolve()
    for folder in ("records", "data", "stats", "checkpoints"):
        if out.is_relative_to(ROOT / folder):
            raise ValueError("Choose an output directory outside the bundled inputs.")
    device = configure(args.device)
    count = len(args.datasets) * len(args.horizons) * len(args.seeds)
    rows = []
    print(f"Device: {device} | {count} runs | {out}", flush=True)
    for name in args.datasets:
        series = prepare_series(spec(f"{name}_{args.horizons[0]}"), device)
        for h in args.horizons:
            d = spec(f"{name}_{h}")
            stats_path = args.stats / name / f"{h}.pt"
            stats = torch.load(stats_path, map_location="cpu", weights_only=True)
            cfg = stats["cfg"]
            if (cfg["L"], cfg["H"], cfg["C"]) != (d["L"], h, d["channels"]):
                raise ValueError(f"Wrong statistics for {name}, H={h}")
            for seed in args.seeds:
                weights = args.checkpoints / name / str(h) / f"{seed}.pt"
                print(f"[{len(rows) + 1}/{count}] {name} H={h} seed={seed}", flush=True)
                model = restore(stats, weights, device)
                path = out / "rolling" / name / str(h) / f"{seed}.csv"
                windows, mse, mae = score(model, d, series, args.max_batch, path)
                del model
                rows.append(
                    dict(dataset=name, L=d["L"], H=h, seed=seed, windows=windows, mse=mse, mae=mae)
                )
                print(f"  MSE {mse:.8f}  MAE {mae:.8f}", flush=True)
                main_table = build_report(rows, out)
            del stats
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        del series
    for item in main_table:
        print(f"{item['dataset']:<12} MSE {item['mse_3dp']}  MAE {item['mae_3dp']}")
    print(f"Completed {len(rows)} runs.")
    print(f"Results: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--stats", type=Path, default=ROOT / "stats")
    p.add_argument("--output", type=Path, help="Output directory for scores")
    p.add_argument("--retrain", action="store_true", help="Fit the selected models before scoring")
    p.add_argument("--max-batch", type=int, help="Optional upper limit for low-memory devices")
    args = p.parse_args()
    if args.max_batch is not None and args.max_batch < 1:
        p.error("--max-batch must be positive")
    for values in (args.datasets, args.horizons, args.seeds):
        if len(values) != len(set(values)):
            p.error("Repeated choices are not allowed.")
    if args.retrain:
        if args.checkpoints != ROOT / "checkpoints":
            p.error("Use --retrain or --checkpoints separately.")
        run_dir = (args.output or (ROOT / "results" / "retrained")).resolve()
        command = [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "train.py"),
            "--datasets",
            *args.datasets,
            "--horizons",
            *map(str, args.horizons),
            "--seeds",
            *map(str, args.seeds),
            "--device",
            args.device,
            "--stats",
            str(args.stats),
            "--output",
            str(run_dir),
        ]
        subprocess.run(command, check=True)
        args.checkpoints = run_dir / "checkpoints"
        args.output = run_dir / "evaluation"
    elif args.output is None:
        args.output = ROOT / "results" / "reproduced"
    evaluate(args)


if __name__ == "__main__":
    main()

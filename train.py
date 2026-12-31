"""Fit PinLaw from a fresh initialization using the bundled training statistics.

Example: python train.py --datasets ETTh1 --horizons 96 --seeds 2021
"""

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import time

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "3"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from sklearn.preprocessing import StandardScaler

from net import PinLaw
from protocol import ROOT, clock, load, spec
from report import DATASETS, HORIZONS, SEEDS
from seasonal import phase_statistics


DEFAULT_OUTPUT = ROOT / "results" / "retrained"
DEFAULT_STATS = ROOT / "stats"
EPOCHS, BATCH = 32, 128
LOG_COLUMNS = ("epoch", "loss", "mse", "mae", "mixed_crps_norm", "event_weight", "seconds")


def configure(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu or install a CUDA build of PyTorch.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def dispersed_order(n, generator):
    """Sample one window per stratum in each full batch, once per epoch."""
    count, remainder = divmod(n, BATCH)
    if count == 0:
        return torch.randperm(n, generator=generator)
    main = torch.arange(n)
    extra = torch.empty(0, dtype=torch.long)
    if remainder:
        extra = torch.randperm(n, generator=generator)[:remainder]
        keep = torch.ones(n, dtype=torch.bool)
        keep[extra] = False
        main = main[keep]
    keys = torch.rand(BATCH, count, generator=generator)
    batches = main.view(BATCH, count).gather(1, keys.argsort(1)).T
    return torch.cat([batches.flatten(), extra])


def make_schedule(n, channels, horizon, stats, seed):
    """Use the same CPU generator for the epoch permutations and channel queries."""
    generator = torch.Generator().manual_seed(seed)
    orders = torch.stack([dispersed_order(n, generator) for _ in range(EPOCHS)])
    steps = EPOCHS * math.ceil(n / BATCH)
    width = min(channels, 32, max(1, 2304 // horizon))
    if stats["observation"] or stats["identities"]:
        width = channels
    if width < channels:
        keys = torch.rand(steps, channels, generator=generator)
        queries = keys.argsort(-1)[:, :width].contiguous()
    else:
        queries = torch.arange(channels).expand(steps, channels)
    return orders, queries


def prepare(task, stats_path, device):
    d = spec(task)
    raw, index, columns = load(d)
    stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    config = stats["cfg"]
    if (config["L"], config["H"], config["C"], stats["training_rows"]) != (
        d["L"],
        d["H"],
        d["channels"],
        d["train"],
    ) or raw.shape != (d["train"], d["channels"]):
        raise ValueError(f"Incompatible training series or statistics for {task}.")
    z = StandardScaler().fit_transform(raw)
    stats["typical"], stats["spread"], recurrence = phase_statistics(z, d)
    xy = torch.tensor(z, device=device, dtype=torch.float32).unfold(0, d["L"] + d["H"], 1)
    phase = torch.tensor(clock(index, d["period"]), device=device)
    return d, columns, stats, recurrence["Q"], xy, phase


def optimize(model, xy, phase, orders, queries, d, device):
    """Train the full model. CUDA graphs cover full batches only."""
    steps = len(queries)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.04, fused=device == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0001)
    orders, queries = orders.to(device), queries.to(device)
    selected = queries[0].clone() if queries.shape[1] < d["channels"] else None

    def backward(indices):
        x, y = xy.index_select(0, indices).split([d["L"], d["H"]], -1)
        if selected is not None:
            y = y.index_select(1, selected)
        loss, stats = model(x, indices, phase.index_select(0, indices + d["L"] - 1), y, selected)
        loss.backward()
        return stats

    capture = device == "cuda" and len(xy) >= BATCH
    start = time.perf_counter()
    if capture:
        # Warm-up passes update the prevalence buffer. Restore it before step 1.
        prior = model.prevalence.clone()
        ids = torch.arange(BATCH, device=device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                backward(ids)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph, stream=stream):
            captured_stats = backward(ids)
        model.prevalence.copy_(prior)
        gradients = [p.grad for p in model.parameters()]
        if any(g is None for g in gradients):
            raise RuntimeError("Missing gradient in the CUDA training graph.")

    logs, step = [], 0
    for epoch, order in enumerate(orders, 1):
        values = []
        for indices in order.split(BATCH):
            if selected is not None:
                selected.copy_(queries[step])
            if capture and len(indices) == BATCH:
                for parameter, gradient in zip(model.parameters(), gradients):
                    parameter.grad = gradient
                ids.copy_(indices)
                graph.replay()
                batch = captured_stats.clone()
            else:
                optimizer.zero_grad(set_to_none=True)
                batch = backward(indices)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            schedule.step()
            step += 1
            values.append(batch * len(indices))
        totals = (torch.stack(values).sum(0) / len(xy)).tolist()
        if not all(math.isfinite(value) for value in totals):
            raise FloatingPointError(f"Non-finite training metric at epoch {epoch}.")
        logs.append([epoch, *totals, time.perf_counter() - start])
        if epoch == 1 or epoch % 4 == 0:
            print(f"  epoch {epoch:2d}/{EPOCHS}  loss {totals[0]:.6g}  mse {totals[1]:.6g}", flush=True)
    return logs


def train(dataset, horizon, seed, device="auto", output=DEFAULT_OUTPUT, stats_dir=DEFAULT_STATS):
    """Train one run and return its checkpoint path. Existing files are never replaced."""
    if dataset not in DATASETS or horizon not in HORIZONS:
        raise ValueError("Select a dataset and horizon from the bundled benchmark.")
    output = Path(output).expanduser().resolve()
    stats_dir = Path(stats_dir).expanduser().resolve()
    relative = Path(dataset) / str(horizon)
    checkpoint = (output / "checkpoints" / relative / f"{seed}.pt").resolve()
    record = (output / "records" / relative / str(seed)).resolve()
    for path in (checkpoint, record):
        if stats_dir in path.parents or any(
            (ROOT / name).resolve() in path.parents
            for name in ("checkpoints", "stats", "records", "data")
        ):
            raise ValueError("Choose a separate --output directory, e.g. results/retrained.")
    log_path, metadata = record / "train.csv", record / "metadata.json"
    task = f"{dataset}_{horizon}"
    stats_path = stats_dir / dataset / f"{horizon}.pt"
    if checkpoint.is_file() and log_path.is_file() and metadata.is_file():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if (saved["task"], saved["seed"], saved["epochs"]) == (task, seed, EPOCHS):
            print(f"Skip completed {task} seed {seed}", flush=True)
            return checkpoint
    if any(path.exists() for path in (checkpoint, log_path, metadata)):
        raise FileExistsError(
            f"Incomplete or conflicting {task} seed {seed}. Choose a fresh --output directory."
        )

    device = configure(device)
    print(f"Train {task} seed {seed} on {device}", flush=True)
    d, columns, stats, period, xy, phase = prepare(task, stats_path, device)
    torch.manual_seed(seed)
    model = PinLaw(stats)
    model.to(device).train()
    orders, queries = make_schedule(len(xy), d["channels"], horizon, stats, seed)
    info = dict(
        task=task,
        seed=seed,
        cols=columns,
        context_period=period,
        device=device,
        epochs=EPOCHS,
        batch=BATCH,
        train_windows=len(xy),
        steps=len(queries),
        channels_per_step=queries.shape[1],
        optimizer="AdamW",
        lr=0.003,
        weight_decay=0.04,
    )
    logs = optimize(model, xy, phase, orders, queries, d, device)
    model.cpu()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"Non-finite parameters in {task} seed {seed}.")
    record.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("xb") as handle:
        torch.save(model.state_dict(), handle)
    with log_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(LOG_COLUMNS)
        writer.writerows(logs)
    info["seconds"] = logs[-1][-1]
    with metadata.open("x", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    print(f"Saved {checkpoint}", flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(
        description="Train PinLaw from scratch. By default all 112 runs are selected.",
        epilog="Completed runs are skipped. Use a fresh --output directory to repeat a run.",
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Default: results/retrained"
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=DEFAULT_STATS,
        help="Directory of training statistics (default: stats)",
    )
    args = parser.parse_args()
    for dataset in args.datasets:
        for horizon in args.horizons:
            for seed in args.seeds:
                train(dataset, horizon, seed, args.device, args.output, args.stats)
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Aggregate PinLaw run metrics by horizon and by dataset."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Exchange")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2021, 2022, 2023, 2024)
METRICS = ("mse", "mae")
RUN_FIELDS = ("dataset", "L", "H", "seed", "windows", *METRICS)
STAT_FIELDS = ("seeds", "mse_mean", "mse_sd", "mae_mean", "mae_sd", "mse_3dp", "mae_3dp")


def _summary(samples):
    """Compute sample SD across seeds. Round only the display columns."""
    result = {"seeds": len(samples)}
    for metric in METRICS:
        values = [row[metric] for row in samples]
        avg = mean(values)
        result[metric + "_mean"] = avg
        result[metric + "_sd"] = stdev(values) if len(values) > 1 else ""
        result[metric + "_3dp"] = avg.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return result


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_report(rows, output_dir):
    """Write three CSVs. A main-table row requires all 16 runs for its dataset."""
    tasks = defaultdict(dict)
    for row in rows:
        name = row["dataset"]
        h, seed = int(row["H"]), int(row["seed"])
        key = (name, h, seed)
        if name not in DATASETS or h not in HORIZONS or seed not in SEEDS:
            raise ValueError(f"Unexpected run: {key}")
        group = tasks[name, h]
        if seed in group:
            raise ValueError(f"Duplicate run: {key}")
        length, windows = int(row["L"]), int(row["windows"])
        if length != (288 if name == "Weather" else 96) or windows <= 0:
            raise ValueError(f"Invalid lookback or window count: {key}")
        if group and windows != next(iter(group.values()))["windows"]:
            raise ValueError(f"Inconsistent window counts: {key}")
        scores = {m: Decimal(str(row[m])) for m in METRICS}
        if any(not x.is_finite() or x < 0 for x in scores.values()):
            raise ValueError(f"Invalid metric: {key}")
        group[seed] = dict(dataset=name, L=length, H=h, seed=seed, windows=windows, **scores)
    if not tasks:
        raise ValueError("No runs to report")

    runs, horizons, main = [], [], []
    for name in DATASETS:
        for h in HORIZONS:
            group = tasks.get((name, h))
            if not group:
                continue
            samples = [group[s] for s in sorted(group)]
            runs.extend(samples)
            meta = {k: samples[0][k] for k in ("dataset", "L", "H", "windows")}
            horizons.append({**meta, **_summary(samples)})

        if not all(len(tasks.get((name, h), {})) == len(SEEDS) for h in HORIZONS):
            continue
        # Each horizon carries equal weight within a seed, regardless of window count.
        per_seed = [{m: mean(tasks[name, h][s][m] for h in HORIZONS) for m in METRICS} for s in SEEDS]
        main.append(dict(dataset=name, horizons=len(HORIZONS), **_summary(per_seed)))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "runs.csv", RUN_FIELDS, runs)
    _write(out / "horizons.csv", ("dataset", "L", "H", "windows", *STAT_FIELDS), horizons)
    _write(out / "main_table.csv", ("dataset", "horizons", *STAT_FIELDS), main)
    return main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "records" / "runs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "reported")
    args = parser.parse_args()
    if args.input.resolve() == (args.output / "runs.csv").resolve():
        parser.error("Choose a different output directory to preserve the input CSV.")
    try:
        with args.input.open(newline="", encoding="utf-8-sig") as stream:
            table = build_report(csv.DictReader(stream), args.output)
    except (OSError, KeyError, InvalidOperation, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(table)} complete dataset(s) in {args.output / 'main_table.csv'}")
    for row in table:
        print(f"{row['dataset']:<12} MSE {row['mse_3dp']}  MAE {row['mae_3dp']}")


if __name__ == "__main__":
    main()

# PinLaw

**Mixed Predictive Distributions for Multivariate Time Series Forecasting with Repeated Values**

A traffic sensor can report exactly the same value several times while nearby sensors signal a change. How likely is another repeat? PinLaw combines a continuous forecast with a distribution over candidate trajectories. Evidence from other channels changes the probability of each trajectory. A shared mapping called *pinning* assigns probability to exact values observed in the recent history.

This repository provides the code, data, and trained models for the seven benchmarks with forecast horizons of 96, 192, 336, and 720 steps. It includes **112 checkpoints** across seven datasets, four horizons, and four random seeds.

[Download the full package](https://github.com/fangjiayu98/PinLaw/raw/refs/heads/main/PinLaw-Reproduce.zip) · [Main results](records/main_table.csv) · [Results by horizon](records/horizons.csv) · [All runs](records/runs.csv) · [Chinese guide](README.zh-CN.md)

## Quick start

Download [PinLaw-Reproduce.zip](https://github.com/fangjiayu98/PinLaw/raw/refs/heads/main/PinLaw-Reproduce.zip) (1.75 GB), extract it, and open the `PinLaw` directory. Use 64-bit Python 3.11. On Windows, double-click **`reproduce.bat`** to evaluate all checkpoints. On Linux, run **`sh reproduce.sh`**.

To start with a single checkpoint, run the following command from the project directory.

```bash
python reproduce.py --datasets ETTh1 --horizons 96 --seeds 2021 --output results/example
```

Open `results/example/runs.csv`. The [recorded run](records/ETTh1/96/2021/scores.json) covers 2,785 forecast windows and gives **MSE 0.354639** and **MAE 0.377262**.

### Clone with Git LFS

You can also clone this repository with GitHub Desktop or [Git LFS](https://git-lfs.com/).

```bash
git lfs install
git clone https://github.com/fangjiayu98/PinLaw.git
cd PinLaw
git lfs pull
```

The first evaluation in a clone extracts the datasets, training statistics, and checkpoints from `PinLaw-Reproduce.zip`. This step prepares all 147 input files even when you select only one run. If the archive is a small text file, run `git lfs pull` to fetch the full archive.

## Reproduce the results

| Goal | Command | Output |
| --- | --- | --- |
| Rebuild the tables from the recorded scores | `python reproduce.py --report` | `results/reported/main_table.csv` |
| Evaluate all 112 checkpoints | `python reproduce.py` | `results/reproduced/main_table.csv` |
| Evaluate all 16 checkpoints for ETTh2 | `python reproduce.py --datasets ETTh2 --output results/ETTh2` | `results/ETTh2/main_table.csv` |

The report command uses only the Python standard library and [records/runs.csv](records/runs.csv). It runs offline without loading any model. To regenerate the scores from the time series, use the checkpoint evaluation commands.

The options `--datasets`, `--horizons`, and `--seeds` accept space-separated values. Use a separate output directory for each selection because each invocation writes a new set of summary tables.

```bash
python reproduce.py --datasets ETTh1 ETTh2 --horizons 96 720 --seeds 2021 2022 --output results/subset
```

| Evaluation file | Contents |
| --- | --- |
| `runs.csv` | MSE and MAE for each dataset, horizon, and seed |
| `horizons.csv` | Mean, sample standard deviation, and seed count for each horizon |
| `main_table.csv` | One row per dataset with all 16 runs in the current evaluation |
| `rolling/<dataset>/<horizon>/<seed>.csv` | Errors at each forecast origin, available during checkpoint evaluation |

For a partial evaluation, check `runs.csv` and `horizons.csv`. If no dataset has all four horizons and all four seeds, `main_table.csv` contains only its header.

## Benchmark results

Each row averages the four horizons and seeds 2021, 2022, 2023, and 2024. Lower values are better for both metrics.

| Dataset | Lookback | Channels | MSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | 96 | 7 | 0.407 | 0.415 |
| ETTh2 | 96 | 7 | 0.358 | 0.386 |
| ETTm1 | 96 | 7 | 0.357 | 0.376 |
| ETTm2 | 96 | 7 | 0.270 | 0.315 |
| Weather | 288 | 21 | 0.223 | 0.251 |
| Electricity | 96 | 321 | 0.156 | 0.254 |
| Exchange | 96 | 8 | 0.229 | 0.340 |

### Evaluation protocol

[Dataset settings](data/settings.json) specify the lookback, period, and chronological splits for each series. With zero-based indexing, training uses `[0, train)`, validation uses `[train, first)`, and testing uses `[first, rows)`. Each channel is standardized using its training mean and standard deviation.

For horizon `H`, forecast origins advance one row at a time from `first` through `rows - H`, inclusive. The evaluator averages squared and absolute errors over all leads and channels in standardized units, then over forecast origins. A complete evaluation processes 175,096 windows per seed and 700,384 windows in total.

For each seed, the four horizons receive equal weight regardless of the number of windows. The final table reports the mean and sample standard deviation of the four per-seed averages. All calculations use unrounded scores. The display columns use three decimal places.

## Environment

- **Python.** The launcher supports Python 3.11 through 3.13. The original runs used Python 3.11.9, PyTorch 2.7.0 with CUDA 12.6, and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of memory.
- **Dependencies.** The launcher reuses an environment that matches [requirements.txt](requirements.txt). Otherwise it creates `.pinlaw-env` and downloads the pinned packages. Once the packages and input files are available locally, evaluation can run offline.
- **Compute.** Evaluation uses CUDA when available and falls back to the CPU. Pass `--device cpu` to select the CPU or `--max-batch 1` to reduce peak memory during inference.
- **Storage.** The extracted package occupies about 5.73 GB. Allow additional space for the archive, the Python environment, and any generated outputs.

## Train from scratch

```bash
# Train one model for 32 epochs and evaluate the new checkpoint.
python reproduce.py --retrain --datasets ETTh1 --horizons 96 --seeds 2021

# Train and evaluate the complete set of models.
python reproduce.py --retrain
```

Training uses AdamW with weight decay 0.04, batch size 128, gradient norm clipping at 1, and a cosine learning rate schedule from 0.003 to 0.0001. The default run reuses the bundled training statistics. New weights, training logs, and scores go to `checkpoints/`, `records/`, and `evaluation/` under `results/retrained/`. The launcher skips completed training runs. Choose a fresh `--output` directory to repeat a run or change its training statistics. Results can vary slightly across devices and numerical libraries.

### Rebuild training statistics

Run the single-checkpoint example first to prepare the inputs and dependencies. Run `prepare_stats.py` in the environment with the installed packages. If the launcher created a virtual environment, use `.pinlaw-env/Scripts/python.exe` on Windows or `.pinlaw-env/bin/python` on Linux for the first command.

```bash
python prepare_stats.py --datasets ETTh1 --horizons 96
python reproduce.py --retrain --datasets ETTh1 --horizons 96 --seeds 2021 --stats results/rebuilt/stats --output results/rebuilt/run
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [net.py](net.py), [refresh.py](refresh.py), [score.py](score.py), [observation.py](observation.py) | Model, predictive distribution, scoring, and observation rules |
| [protocol.py](protocol.py), [seasonal.py](seasonal.py), [stats.py](stats.py), [prepare_stats.py](prepare_stats.py) | Data windows, calendar features, and training statistics |
| [train.py](train.py), [evaluate.py](evaluate.py), [report.py](report.py) | Training, rolling evaluation, and result aggregation |
| `data/<dataset>.npz` | Raw float64 values, timestamps, and channel order from the [TFB benchmark data](https://drive.google.com/file/d/1vgpOmAygokoUt235piWKUjfwao6KwLv7/view?usp=drive_link) |
| `stats/<dataset>/<horizon>.pt` | Training statistics shared by the four seeds for a task |
| `checkpoints/<dataset>/<horizon>/<seed>.pt` | Final PyTorch weights for one run |
| [records/](records/) | Summary tables and per-run `train.csv`, `rolling.csv`, and `scores.json` files |

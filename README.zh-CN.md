# PinLaw 主表复现

[English](README.md)

[下载完整复现包](https://github.com/fangjiayu98/PinLaw/raw/refs/heads/main/PinLaw-Reproduce.zip) 并解压，或通过 GitHub Desktop 克隆仓库。克隆版首次运行会自动从 `PinLaw-Reproduce.zip` 释放数据、训练统计量和模型权重。使用命令行克隆时，请先安装 Git LFS。

在 Windows 上双击 **`reproduce.bat`**。默认加载 112 个已训练的模型，逐个预测并计算 MSE、MAE。完成后打开 **`results/reproduced/main_table.csv`**。只想查看原始分数时，直接打开 [records/main_table.csv](records/main_table.csv)。

## 运行环境

- 推荐 64 位 Python 3.11。原运行环境为 Python 3.11.9、PyTorch 2.7.0 + CUDA 12.6 和 RTX 4060 Laptop 8 GB。
- 数据、训练统计量和权重已随包提供。解压后的文件约 5.73 GB，另需为 Python 环境及运行结果预留空间。
- 启动器优先复用版本匹配的环境。缺少依赖时会联网创建项目内的 `.pinlaw-env` 并安装 [requirements.txt](requirements.txt) 中的版本。已有完整环境时可以离线运行。
- 默认优先使用 CUDA，无可用 GPU 时自动使用 CPU。可用 `--device cpu` 指定 CPU，或用 `--max-batch 1` 降低推理显存占用。完整评估共 700,384 个预测窗口，Electricity 的计算时间最长。

## 常用命令

在解压后的 `PinLaw` 文件夹中运行。Linux 用户也可执行 `sh reproduce.sh`。

```bash
# 全部 7 个数据集，4 个预测长度，4 个种子
python reproduce.py

# 单次评估完成后，查看 results/example/runs.csv
python reproduce.py --datasets ETTh1 --horizons 96 --seeds 2021 --output results/example

# 单个数据集的主表结果，包含 16 次推理
python reproduce.py --datasets ETTh2 --output results/ETTh2

# 仅从原始实验记录重算汇总表，输出到 results/reported
python reproduce.py --report
```

选项 `--datasets`、`--horizons`、`--seeds` 均可接多个空格分隔的值。每次评估都在指定目录重新生成本次选择的汇总表。分批运行时，给每一批指定不同的 `--output`。

## 主表范围和计算方式

全部数据集预测长度为 96、192、336、720，随机种子为 2021、2022、2023、2024。下表给出四个长度、四个种子的均值，保留三位小数。

| 数据集 | 输入长度 | 通道数 | MSE | MAE |
|---|---:|---:|---:|---:|
| ETTh1 | 96 | 7 | 0.407 | 0.415 |
| ETTh2 | 96 | 7 | 0.358 | 0.386 |
| ETTm1 | 96 | 7 | 0.357 | 0.376 |
| ETTm2 | 96 | 7 | 0.270 | 0.315 |
| Weather | 288 | 21 | 0.223 | 0.251 |
| Electricity | 96 | 321 | 0.156 | 0.254 |
| Exchange | 96 | 8 | 0.229 | 0.340 |

[数据配置](data/settings.json) 给出各序列的行数、时间切分、输入长度和周期。索引从零开始。训练区间为 `[0, train)`，验证区间为 `[train, first)`，测试区间为 `[first, rows)`。每个通道使用训练段均值和标准差进行标准化。测试起点从 `first` 到 `rows − H`，步长为 1。

每个窗口先对全部预测步和通道计算标准化空间中的 MSE、MAE，再对窗口取平均。每个种子先对四个预测长度等权平均，再对四个种子求均值和样本标准差。计算使用未舍入的分数。

| 评估输出 | 内容 |
|---|---|
| `runs.csv` | 每组数据集、长度和种子的 MSE 和 MAE |
| `horizons.csv` | 每个长度的均值、样本标准差和种子数 |
| `main_table.csv` | 四个长度与四个种子均跑齐后生成该数据集的主表行 |
| `rolling/<数据集>/<长度>/<种子>.csv` | 每个预测起点的 MSE 和 MAE |

## 可选的从头训练

```bash
# 重新初始化、训练 32 轮，随后加载新权重评估
python reproduce.py --retrain --datasets ETTh1 --horizons 96 --seeds 2021

# 重训全部 112 组并评估
python reproduce.py --retrain
```

训练采用 AdamW，学习率从 0.003 余弦退火至 0.0001，权重衰减 0.04，批大小 128，梯度范数上限 1。默认复用训练段统计量。新权重、训练记录和评估表分别写入 `results/retrained/` 下的 `checkpoints/`、`records/`、`evaluation/`。再次运行时跳过已完成的训练任务。更换统计量或重新训练时，请指定新的 `--output`。不同设备或数值库可能使重训结果出现浮点差异。

若要从序列重新生成训练统计量，先运行上面的单次评估示例，准备好数据和依赖。随后在安装了依赖的 Python 环境中运行以下命令。若使用启动器建立的环境，Windows 可用 `.pinlaw-env\Scripts\python.exe` 代替第一行的 `python`。

```bash
python prepare_stats.py --datasets ETTh1 --horizons 96
python reproduce.py --retrain --datasets ETTh1 --horizons 96 --seeds 2021 --stats results/rebuilt/stats --output results/rebuilt/run
```

## 文件结构

- `net.py`、`refresh.py`、`score.py`、`observation.py` 实现 PinLaw、分布读出、训练评分及观测规则。
- `protocol.py`、`seasonal.py`、`stats.py`、`prepare_stats.py` 负责数据切片、日历特征及训练统计量。
- `train.py`、`evaluate.py`、`report.py` 分别负责训练、滚动评估及汇总。
- `data/<数据集>.npz` 保存 [TFB 预测数据](https://drive.google.com/file/d/1vgpOmAygokoUt235piWKUjfwao6KwLv7/view?usp=drive_link) 中本次使用的原始数值、时间戳和通道顺序。数值为 float64，未做标准化。
- `stats/<数据集>/<长度>.pt` 包含同一任务四个种子共享的训练统计量。
- `checkpoints/<数据集>/<长度>/<种子>.pt` 保存各次训练结束时的 PyTorch 模型权重。
- `records/` 包含原始主表及分长度汇总、112 条运行索引。各次运行目录内的 `train.csv`、`rolling.csv` 和 `scores.json` 分别记录逐轮训练、逐窗口误差和最终指标。

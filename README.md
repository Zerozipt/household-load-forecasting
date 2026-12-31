# 基于多代预测模型与异构融合的家庭日前用电负荷预测

本仓库为《大数据应用综合实习 II》实践项目代码与实验结果归档。项目围绕**每日零点滚动日前 24 小时家庭用电负荷预测（Day-Ahead Load Forecasting）**任务，基于 UCI 连续四年 207.5 万条分钟级真实电力监测数据，完成了从大数据清洗审计、多代模型横向评测（统计基线 → 随机树消融 → 直方图梯度提升树 → 深度时序网络 → 前沿时序基础模型）到**严格无泄漏验证集异构融合改进**的完整实验闭环。

---

## 1. 仓库目录结构

```text
household-load-forecasting/
├── README.md                        # 项目说明、部署运行与复现文档
├── requirements.txt                 # Python 依赖清单
├── .gitignore                       # 忽略虚拟环境、原始压缩包、模型权重与缓存
├── notebooks/
│   └── load_forecasting.ipynb       # 完整可执行 Notebook（已含全量实测输出与内嵌图表）
└── results/                         # 全量模式 (full) 实测导出表格与图表
    ├── 01_data.png                  # 缺失分布、工作日/周末日负荷曲线与时间切分
    ├── 02_training.png              # LSTM / TCN 训练与验证早停曲线
    ├── 03_compare.png               # 全模型测试集 MAE 排行与 24h 步长误差演化
    ├── 04_cases.png                 # 首日与极端误差日逐小时预测及 80% 区间案例
    ├── 05_hybrid_pareto.png         # 验证集融合权重曲线与测试集 MAE-PeakMAE 帕累托图
    ├── summary.csv                  # 15 类模型测试集核心指标汇总（均值/标准差）
    ├── scores.csv                   # 全部模型在验证集与测试集的明细指标
    ├── audit.csv / gaps.csv         # 207.5 万条原始记录统计与 71 段缺失审计
    ├── dates.csv                    # 909 个严格完整预测日的 train/valid/test 清单
    ├── daytype.csv                  # 工作日/周末及晚高峰 (17:00–21:59) 误差拆解
    ├── prefix.csv / lead.csv        # 前 1/6/12/24 小时递进误差与逐小时步长误差
    ├── interval.csv / bolt.json     # Chronos-Bolt 80% 区间覆盖率、宽度与分位数交叉审计
    ├── hybrid_weights.json          # 验证集寻优冻结的异构融合权重
    ├── hybrid_grid.csv              # 验证集融合权重敏感性扫描明细
    ├── cost.csv / training.csv      # 拟合与推理耗时记录、逐轮训练日志
    ├── plan.json / environment.json # 实验配置、标准化统计量与实测运行环境
    ├── versions.txt / manifest.json # 依赖版本清单与全部产物 SHA-256 校验值
```

> 注：原始数据 `data/raw/power.zip`（20.6 MB）、预训练权重 `data/raw/bolt/`（191 MB）、中间缓存 `cache/` 及逐小时预测大表 `results/predictions.csv`（8.6 MB）已通过 `.gitignore` 排除，运行 Notebook 时均会自动下载/重新生成。

---

## 2. 数据与模型出处

- **数据集**：[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)（Hebrail & Berard, DOI: `10.24432/C58K54`, CC BY 4.0）。
  - 原始规模：2,075,259 条分钟级记录（2006-12-16 17:24 至 2010-11-26 21:02），7 个电气与分项计量字段，含 25,979 分钟缺失（71 个断点，最长连续缺失 7,226 分钟）。
  - 严格完整性处理：按小时重采样并剔除不足 60 条分钟记录的不完整小时，构造 8 天（168h 历史 + 24h 目标）全字段无缺失窗口，共保留 **909 个完整预测日**，按严格时序划分为训练集 571 天（`< 2009-07-01`）、验证集 128 天（`2009-07-01 ~ 2009-12-31`）、测试集 210 天（`>= 2010-01-01`）。
- **时序基础模型**：[amazon/chronos-bolt-small](https://huggingface.co/amazon/chronos-bolt-small)（固定快照 `772f3d25d38aec6d914c8949dab4462e2d46f5d8`，Apache-2.0），通过 [chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) 零样本推理。

---

## 3. 环境部署与运行方式

本项目为离线数据分析与建模实践，支持**本地 CPU/GPU 运行**与 **Google Colab 云端运行**两种方式，无需外部数据库或付费 API。

### 方式一：本地运行（推荐，CPU 全量约 1–2 分钟）

1. **克隆仓库并创建虚拟环境（Python 3.10–3.13）**：
   ```bash
   git clone https://github.com/Zerozipt/household-load-forecasting.git
   cd household-load-forecasting
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **启动 Jupyter 并运行全量实验**：
   ```bash
   jupyter notebook notebooks/load_forecasting.ipynb
   ```
   打开 `notebooks/load_forecasting.ipynb`，点击 **Run All** 即可按序自动下载 UCI 原始数据与 Chronos-Bolt 权重、执行全量清洗/建模/融合并输出全部 CSV 与 PNG 至 `results/`。
3. **命令行无头复现（可选）**：
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/load_forecasting.ipynb
   ```
   如需快速验证管线（仅 80/12/12 天、少树数、2 轮训练），可在运行前设置环境变量 `FORECAST_MODE=smoke` 或将第 1 格 `MODE` 改为 `"smoke"`。

### 方式二：Google Colab 运行

1. 将 `notebooks/load_forecasting.ipynb` 上传至 [Google Colab](https://colab.research.google.com/)。
2. 保持第 1 格 `MODE = "full"`，点击 **全部运行（Run All）**。Notebook 会自动检测 Colab 环境、安装所需依赖、挂载 Google Drive 并将原始数据与缓存保存至 `/content/drive/MyDrive/household-load-forecasting`。

---

## 4. 全量实测核心结果（210 个测试日 / 5,040 小时）

以下数据来自本机（macOS arm64 CPU, Python 3.13.2, PyTorch 2.16.0）完整运行 `MODE="full"` 生成的 `results/summary.csv`：

| 模型家族 | Test MAE (kW) ↓ | Test RMSE (kW) ↓ | Test R² ↑ | Test PeakMAE (kW) ↓ | 相对 Mean7 MAE 改善 |
|---|---:|---:|---:|---:|---:|
| **Hybrid_3Model** *(0.45 LSTM + 0.15 ETcal + 0.40 Bolt)* | **0.4007** | **0.5845** | **0.3965** | 0.7395 | **+8.88%** |
| **Hybrid_LSTM_ET** *(0.75 LSTM + 0.25 ETcal)* | **0.4100** | 0.5941 | 0.3766 | 0.6089 | **+6.78%** |
| LSTM_ens *(3 种子预测均值)* | 0.4134 | 0.6089 | 0.3450 | 0.6376 | +6.01% |
| LSTM *(3 种子单次均值 ± 标准差)* | 0.4164 ± 0.0027 | 0.6127 | 0.3369 | 0.6401 | +5.32% |
| **HGBcalendar** *(L1 直方图梯度提升树)* | 0.4180 | 0.5960 | 0.3726 | 0.5702 | +4.95% |
| TCN *(因果膨胀卷积，3 种子均值)* | 0.4228 ± 0.0010 | 0.6139 | 0.3343 | 0.7047 | +3.87% |
| Bolt *(Chronos-Bolt-Small 零样本)* | 0.4288 | 0.6306 | 0.2975 | 0.8396 | +2.50% |
| ETcalendar *(168h + 日历周期 ExtraTrees)* | 0.4368 | 0.5911 | 0.3827 | **0.5625** | +0.68% |
| Mean7 *(近 7 日同时刻均值基线)* | 0.4398 | 0.6209 | 0.3189 | 0.6603 | 0.00% |
| ETall *(全 7 字段 + 日历 ExtraTrees)* | 0.4405 | 0.5948 | 0.3751 | 0.5769 | -0.16% |
| ET168 *(仅 168h 负荷 ExtraTrees)* | 0.4442 | 0.6009 | 0.3622 | 0.5817 | -1.00% |
| Yesterday *(昨日同期基线)* | 0.5312 | 0.7943 | -0.1145 | 0.6067 | -20.78% |
| LastWeek *(上周同期基线)* | 0.5626 | 0.8204 | -0.1889 | 0.6492 | -27.93% |

**关键结论**：
1. **单模型互补性强**：`LSTM` 日常平均误差最低（MAE `0.4164`），`ETcalendar` 峰值预测最稳（PeakMAE `0.5625`），新增的 L1 直方图梯度提升树 `HGBcalendar` 兼顾了较低的 MAE（`0.4180`）与尖峰误差（`0.5702`）。
2. **异构融合显著突破前沿**：严格在验证集寻优的 `Hybrid_3Model` 将测试集 MAE 降至 **`0.4007 kW`**（相对 `Mean7` 提升 **8.88%**）、RMSE 降至 **`0.5845 kW`**、$R^2$ 提升至 **`0.3965`**，全面刷新单一模型上限；`Hybrid_LSTM_ET` 则在全部五项指标上严格支配 `LSTM` 与 `LSTM_ens`。
3. **概率区间实用性审计**：`Chronos-Bolt-Small` 零样本 80% 分位数区间测试集经验覆盖率为 **78.02%**（接近名义 80%），平均带宽 **1.3316 kW**，在 5,040 测试小时中存在 8 小时轻微分位点交叉（0.16%），无上下界颠倒。

# DATA8003 AutoResearch Agent for Diffusion Sampling on CIFAR-10

## 1) Project Goal / 项目目标

This project focuses on improving diffusion **sampling** under fixed NFE budgets using a fixed pretrained CIFAR-10 model.
本项目聚焦在固定预训练 CIFAR-10 模型下，只优化扩散模型的**采样过程**，并在固定 NFE 预算内提升效果。

The project explicitly **does not** retrain the model.
项目明确**不允许**重训练模型。

## 2) Fixed Constraints / 固定约束

- Dataset: CIFAR-10
- Pretrained model: course checkpoint (EDM baseline CIFAR-10 VP)
- Model architecture and weights: fixed
- Random seeds: fixed
- Budget cases: NFE <= 50 and NFE <= 20

中文约束说明：

- 数据集固定为 CIFAR-10。
- 预训练权重固定，不允许更换网络结构。
- 随机种子固定，保证可复现。
- 预算按 NFE（函数调用次数）计算，而不是循环次数。
- 必须同时报告 NFE<=50 和 NFE<=20 两个场景。

## 3) What Is Implemented / 已实现内容

- A reproducible project skeleton with clear scripts and config files.
- A minimal AutoResearch loop:
  1. read current sampler config
  2. propose a new modification
  3. run generation and evaluation
  4. record result
  5. pick next trial based on previous results
- Experiment logging and result aggregation.

## 4) Folder Structure / 目录结构

```text
.
├─ configs/
│  ├─ default.yaml
│  └─ budgets/
│     ├─ nfe20.yaml
│     └─ nfe50.yaml
├─ scripts/
│  ├─ setup_env.ps1
│  ├─ fetch_assets.ps1
│  ├─ run_baseline.ps1
│  ├─ run_agent_search.ps1
│  └─ summarize_results.ps1
├─ src/
│  └─ autoresearch/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ utils.py
│     ├─ sampler_space.py
│     ├─ agent.py
│     ├─ edm_adapter.py
│     ├─ eval_fid.py
│     └─ runner.py
└─ requirements.txt
```

## 5) Quick Start / 快速开始

### Step A: Create environment / 创建环境

```powershell
./scripts/setup_env.ps1
```

Install PyTorch manually based on your machine after Step A.
在 Step A 之后，请按机器环境手动安装 PyTorch。

Windows + CUDA 12.8 example:
Windows + CUDA 12.8 示例：

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
```

Linux + CUDA 12.8 example:
Linux + CUDA 12.8 示例：

```bash
./.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
```

### Step B: Download EDM and checkpoint / 下载 EDM 与权重

```powershell
./scripts/fetch_assets.ps1
```

The fetch script also applies a bundled EDM compatibility patch automatically.
该脚本还会自动应用项目内置的 EDM 兼容补丁。

### Step C: Run baseline / 运行基线

```powershell
./scripts/run_baseline.ps1 -Budget nfe50
./scripts/run_baseline.ps1 -Budget nfe20
```

Control evaluation device mode (auto/gpu/cpu):
可控制评估设备模式（auto/gpu/cpu）：

```powershell
./scripts/run_baseline.ps1 -Budget nfe20 -EvalDevice auto
```

### Step D: Run AutoResearch loop / 运行自动探索

```powershell
./scripts/run_agent_search.ps1 -Budget nfe50 -Trials 20
./scripts/run_agent_search.ps1 -Budget nfe20 -Trials 20
```

Quick pilot run with smaller sample count:
小规模快速试验示例：

```powershell
./scripts/run_agent_search.ps1 -Budget nfe50 -Trials 5 -NumImages 256 -BatchSize 32 -EvalDevice auto
```

### Step E: Summarize results / 汇总结果

```powershell
./scripts/summarize_results.ps1
```

## 6) Notes / 说明

- This repository keeps all search logic in one place to make the process easy to analyze.
- The current code includes a baseline-compatible runner and a lightweight search policy.
- You can expand search heuristics later without changing the experiment protocol.

## 7) Cloud Repro Guide / 云端复现指南

### 7.1 Clone by git / 用 git 克隆

```bash
git clone <your-repo-url>
cd DATA8003-AutoResearch-Agent-for-Improving-Diffusion-Sampling-on-CIFAR-10
```

### 7.2 Create environment / 创建环境

Linux recommended commands:
Linux 推荐命令：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
```

Check GPU availability:
检查 GPU 可见性：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

### 7.3 Download assets / 下载资源

On Linux, run equivalent commands manually:
在 Linux 上请手动执行等价命令：

```bash
mkdir -p external artifacts/checkpoints artifacts/stats
git clone https://github.com/NVlabs/edm.git external/edm
wget -O artifacts/checkpoints/baseline-cifar10-32x32-uncond-vp.pkl https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/baseline/baseline-cifar10-32x32-uncond-vp.pkl
wget -O artifacts/stats/cifar10_ref_stats.npz https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz

# Apply compatibility patch
# 应用兼容补丁
python scripts/patch_edm.py --edm-path external/edm
```

### 7.4 Run baseline/search / 运行基线与搜索

```bash
python -m src.autoresearch.runner baseline --budget nfe50 --num-images 5000 --batch-size 64 --eval-device auto
python -m src.autoresearch.runner baseline --budget nfe20 --num-images 5000 --batch-size 64 --eval-device auto

python -m src.autoresearch.runner search --budget nfe50 --trials 20 --num-images 5000 --batch-size 64 --eval-device auto
python -m src.autoresearch.runner search --budget nfe20 --trials 20 --num-images 5000 --batch-size 64 --eval-device auto

python -m src.autoresearch.runner summarize
```

### 7.5 About eval-device / 关于评估设备策略

- `auto`: try GPU first and fallback to CPU if metric process fails.
- `gpu`: force GPU for metric.
- `cpu`: force CPU for metric.

中文：
- `auto`：评估先尝试 GPU，失败自动回退 CPU。
- `gpu`：评估强制 GPU。
- `cpu`：评估强制 CPU。

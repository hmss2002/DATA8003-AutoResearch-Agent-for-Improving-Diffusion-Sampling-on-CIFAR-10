# DATA8003 AutoResearch Agent for Improving Diffusion Sampling on CIFAR-10

This repository contains the sampling-only search pipeline used for the DATA8003 CIFAR-10 diffusion sampling task. The pretrained EDM CIFAR-10 model, model architecture, weights, and random seeds are fixed; the project only changes sampler parameters under two NFE budgets.

## Constraints

- Dataset: CIFAR-10, 32x32 images.
- Model: fixed pretrained EDM CIFAR-10 checkpoint.
- No retraining and no architecture changes.
- Budgets: NFE <= 50 and NFE <= 20.
- NFE accounting: Euler uses `num_steps`; Heun uses `2 * num_steps - 1`.
- Evaluation metric: FID against CIFAR-10 reference statistics.

## Final Results

| Budget | Baseline FID | Best FID | Improvement | Best sampler |
| --- | ---: | ---: | ---: | --- |
| NFE <= 20 | 13.71720 | 9.01919 | 4.69801 | Heun, 10 steps, EDM discretization, linear schedule, no scaling, deterministic |
| NFE <= 50 | 7.64972 | 7.42649 | 0.22323 | Heun, 24 steps, EDM discretization, linear schedule, no scaling, stochastic noise scale 0.1 |

The best sampler files are stored in `results/`:

- `best_nfe20_config.json` and `best_nfe20_sampler.json`
- `best_nfe50_config.json` and `best_nfe50_sampler.json`
- `report_ready_summary.csv` for the final report table

## Repository Layout

```text
configs/                 Budget and runtime configuration
results/                 Curated result summaries and best samplers
scripts/                 PowerShell helpers and EDM compatibility patch
src/autoresearch/        Search policy, sampler space, runner, and EDM adapter
logs/trials.csv          CSV experiment log
logs/trials.jsonl        JSONL experiment log
requirements.txt         Python dependencies except PyTorch/CUDA
```

Large generated assets are intentionally not committed: downloaded checkpoints, the external EDM repository, and generated image outputs are ignored by Git.

## Setup

Create a Python environment and install the project dependencies:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

Install PyTorch separately for the target CUDA/CPU environment. For CUDA 12.8, one option is:

```bash
./.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
```

Fetch EDM, the checkpoint, and CIFAR-10 FID reference statistics. On Windows, run:

```powershell
./scripts/fetch_assets.ps1
```

On Linux/HPC, use equivalent commands:

```bash
mkdir -p external artifacts/checkpoints artifacts/stats
git clone https://github.com/NVlabs/edm.git external/edm
wget -O artifacts/checkpoints/baseline-cifar10-32x32-uncond-vp.pkl https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/baseline/baseline-cifar10-32x32-uncond-vp.pkl
wget -O artifacts/stats/cifar10_ref_stats.npz https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz
./.venv/bin/python scripts/patch_edm.py --edm-path external/edm
```

## Running Experiments

Run a baseline:

```bash
./.venv/bin/python -m src.autoresearch.runner baseline --budget nfe50 --num-images 5000 --batch-size 100 --eval-device auto
./.venv/bin/python -m src.autoresearch.runner baseline --budget nfe20 --num-images 5000 --batch-size 100 --eval-device auto
```

Run the sampler search:

```bash
./.venv/bin/python -m src.autoresearch.runner search --budget nfe50 --trials 20 --num-images 5000 --batch-size 100 --eval-device auto
./.venv/bin/python -m src.autoresearch.runner search --budget nfe20 --trials 20 --num-images 5000 --batch-size 100 --eval-device auto
```

Summarize logged results:

```bash
./.venv/bin/python -m src.autoresearch.runner summarize
```

The summary command writes both `results/summary.csv` and `results/report_ready_summary.csv`.

## Search Policy

The search policy uses a fixed high-upside candidate portfolio first, then mutates the best observed sampler. The final search concentrates on the combinations that were empirically strongest:

- `heun + edm + linear + none` for both budgets.
- Deterministic Heun-10 for NFE <= 20.
- Stochastic Heun-24 with noise scale 0.1 for NFE <= 50.

Schedules/scalings based on VP or VE were retained in early exploration logs but are not used in the final focused portfolio because they produced unstable or high-FID results in this setup.

## Notes for Report Writing

Use `results/report_ready_summary.csv` for the final numbers. Early failed or unstable trials in `logs/trials.csv` are part of the search history and should be treated as rejected candidates, not final baselines.

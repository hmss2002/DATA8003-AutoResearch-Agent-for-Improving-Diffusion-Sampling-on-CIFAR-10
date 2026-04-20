param(
    [ValidateSet("nfe50", "nfe20")]
    [string]$Budget = "nfe50",
    [int]$NumImages = 5000,
    [int]$BatchSize = 100,
    [ValidateSet("auto", "gpu", "cpu")]
    [string]$EvalDevice = "auto"
)

# 中文：这个脚本调用 Python 入口执行基线采样与评估。
# English: This script calls the Python entrypoint to run baseline sampling and evaluation.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# 中文：直接调用虚拟环境里的 Python，避免依赖当前 shell 激活状态。
# English: Call venv Python directly to avoid depending on shell activation state.
.\.venv\Scripts\python.exe -m src.autoresearch.runner baseline --budget $Budget --num-images $NumImages --batch-size $BatchSize --eval-device $EvalDevice

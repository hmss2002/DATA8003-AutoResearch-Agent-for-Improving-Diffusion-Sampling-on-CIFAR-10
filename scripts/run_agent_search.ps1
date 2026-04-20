param(
    [ValidateSet("nfe50", "nfe20")]
    [string]$Budget = "nfe50",
    [int]$Trials = 20,
    [int]$NumImages = 5000,
    [int]$BatchSize = 100,
    [ValidateSet("auto", "gpu", "cpu")]
    [string]$EvalDevice = "auto"
)

# 中文：这个脚本用于运行 AutoResearch 循环，自动尝试多个采样策略。
# English: This script runs the AutoResearch loop to automatically try multiple sampling strategies.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# 中文：直接调用虚拟环境里的 Python，避免依赖当前 shell 激活状态。
# English: Call venv Python directly to avoid depending on shell activation state.
.\.venv\Scripts\python.exe -m src.autoresearch.runner search --budget $Budget --trials $Trials --num-images $NumImages --batch-size $BatchSize --eval-device $EvalDevice

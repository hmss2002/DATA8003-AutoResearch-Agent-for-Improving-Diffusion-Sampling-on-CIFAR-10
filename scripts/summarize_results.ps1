# 中文：这个脚本读取实验日志并输出汇总排名。
# English: This script reads experiment logs and prints a summary leaderboard.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

& .\.venv\Scripts\Activate.ps1

python -m src.autoresearch.runner summarize

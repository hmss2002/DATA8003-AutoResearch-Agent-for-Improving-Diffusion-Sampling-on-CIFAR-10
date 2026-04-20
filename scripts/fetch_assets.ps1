param(
    [string]$EdmRepoUrl = "https://github.com/NVlabs/edm.git",
    [string]$CheckpointUrl = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/baseline/baseline-cifar10-32x32-uncond-vp.pkl",
    [string]$FidRefUrl = "https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz"
)

# 中文：这个脚本负责拉取 EDM 代码并下载 CIFAR-10 的推荐基线权重。
# English: This script pulls the EDM code and downloads the recommended CIFAR-10 baseline checkpoint.

$ErrorActionPreference = "Stop"

# 中文：进入项目根目录，保证相对路径统一。
# English: Enter the project root so all relative paths are consistent.
Set-Location (Join-Path $PSScriptRoot "..")

# 中文：创建外部依赖目录和权重目录。
# English: Create directories for external dependencies and checkpoints.
New-Item -ItemType Directory -Force -Path external | Out-Null
New-Item -ItemType Directory -Force -Path artifacts\checkpoints | Out-Null
New-Item -ItemType Directory -Force -Path artifacts\stats | Out-Null

# 中文：如果 EDM 仓库不存在就克隆，存在则跳过避免重复下载。
# English: Clone the EDM repository only when missing; skip if it already exists.
if (-not (Test-Path "external\edm")) {
    git clone $EdmRepoUrl external\edm
} else {
    Write-Host "[Skip] external/edm already exists."
}

# 中文：应用项目内置的 EDM 兼容补丁（GPU评估失败时回退CPU等）。
# English: Apply bundled EDM compatibility patch (e.g., GPU metric fallback to CPU).
$patchScript = "scripts\patch_edm.py"
if (Test-Path $patchScript) {
    python $patchScript --edm-path external\edm
} else {
    Write-Host "[Warn] Patch script not found: $patchScript"
}

# 中文：下载预训练权重到统一路径。
# English: Download pretrained checkpoint to a fixed local path.
$ckptPath = "artifacts\checkpoints\baseline-cifar10-32x32-uncond-vp.pkl"
if (-not (Test-Path $ckptPath)) {
    Invoke-WebRequest -Uri $CheckpointUrl -OutFile $ckptPath
} else {
    Write-Host "[Skip] checkpoint already exists."
}

# 中文：下载 CIFAR-10 FID 参考统计量。
# English: Download CIFAR-10 FID reference statistics.
$fidRefPath = "artifacts\stats\cifar10_ref_stats.npz"
if (-not (Test-Path $fidRefPath)) {
    Invoke-WebRequest -Uri $FidRefUrl -OutFile $fidRefPath
} else {
    Write-Host "[Skip] FID reference stats already exists."
}

Write-Host "[OK] Assets are ready."

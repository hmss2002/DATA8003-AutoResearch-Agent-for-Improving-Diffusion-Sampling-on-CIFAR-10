param(
    [string]$PythonVersion = "3.10"
)

# 中文：这个脚本用于在当前项目目录创建独立虚拟环境，避免污染全局 Python。
# English: This script creates an isolated virtual environment for this project to avoid polluting global Python.

$ErrorActionPreference = "Stop"

# 中文：切换到脚本所在目录的上一级，也就是项目根目录。
# English: Move to the parent directory of this script, which is the project root.
Set-Location (Join-Path $PSScriptRoot "..")

# 中文：优先使用 PATH 里的 python 创建虚拟环境，这通常最稳定。
# English: Prefer creating venv with python from PATH, which is usually most stable.
$venvCreated = $false

# 中文：如果虚拟环境已存在，则跳过创建步骤避免重复覆盖与权限冲突。
# English: Skip creation when venv already exists to avoid overwrite and permission conflicts.
if (Test-Path ".venv\Scripts\python.exe") {
    $venvCreated = $true
    Write-Host "[Info] Existing virtual environment detected."
}

if (-not $venvCreated) {
    try {
        python -m venv .venv
        $venvCreated = $true
        Write-Host "[Info] Virtual environment created with python from PATH."
    }
    catch {
        Write-Host "[Warn] python from PATH is unavailable."
    }
}

# 中文：如果 PATH 里的 python 不可用，回退到 py 启动器的 3.11。
# English: If python from PATH is unavailable, fallback to py launcher 3.11.
if (-not $venvCreated) {
    py -3.11 -m venv .venv
    $venvCreated = $true
    Write-Host "[Info] Virtual environment created with py -3.11."
}

# 中文：激活虚拟环境，后续 pip 操作都进入这个环境。
# English: Activate the virtual environment so all following pip commands install into it.
& .\.venv\Scripts\Activate.ps1

# 中文：升级 pip 以减少依赖安装兼容性问题。
# English: Upgrade pip first to reduce compatibility issues during installation.
python -m pip install --upgrade pip

# 中文：安装项目依赖清单中的包。
# English: Install packages listed in the project requirements file.
pip install -r requirements.txt

Write-Host "[OK] Environment setup completed."

"""
中文：这个模块提供通用工具函数，包括目录创建、时间戳、随机种子和日志写入。
English: This module provides common helpers for directories, timestamps, random seeds, and logging.
"""

from __future__ import annotations

# 中文：导入 JSON 模块用于结构化日志存储。
# English: Import json for structured log persistence.
import json

# 中文：导入随机库用于可复现实验。
# English: Import random for reproducible sampling behavior.
import random

# 中文：导入日期时间模块，用于结果目录命名。
# English: Import datetime utilities for timestamped output folders.
from datetime import datetime

# 中文：导入路径模块处理文件系统操作。
# English: Import pathlib for filesystem path operations.
from pathlib import Path

# 中文：导入 numpy 以固定其随机性。
# English: Import numpy to control its random generator seed.
import numpy as np


def ensure_dir(path: Path) -> Path:
    """
    中文：确保目录存在，不存在就创建。
    English: Ensure a directory exists; create it if missing.
    """
    # 中文：递归创建目录并允许目录已存在。
    # English: Create directory tree and allow existing path.
    path.mkdir(parents=True, exist_ok=True)
    # 中文：返回该路径，便于链式调用。
    # English: Return the same path for convenient chaining.
    return path


def now_tag() -> str:
    """
    中文：生成用于文件名与目录名的时间标签。
    English: Generate a timestamp tag for filenames and directories.
    """
    # 中文：格式化为“年-月-日_时-分-秒”。
    # English: Format as "YYYY-MM-DD_HH-MM-SS".
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def set_seed(seed: int) -> None:
    """
    中文：设置 Python 与 NumPy 随机种子。
    English: Set random seeds for Python and NumPy.
    """
    # 中文：固定 Python 内置随机数。
    # English: Fix Python's built-in random generator.
    random.seed(seed)
    # 中文：固定 NumPy 随机数。
    # English: Fix NumPy random generator.
    np.random.seed(seed)


def append_jsonl(file_path: Path, record: dict) -> None:
    """
    中文：向 JSONL 文件追加一条记录，便于逐轮实验写日志。
    English: Append one record to a JSONL file for trial-by-trial logging.
    """
    # 中文：确保父目录存在，防止打开文件时报错。
    # English: Ensure parent directory exists before opening the file.
    ensure_dir(file_path.parent)
    # 中文：以追加模式写入一行 JSON 字符串。
    # English: Open file in append mode and write one JSON line.
    with file_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

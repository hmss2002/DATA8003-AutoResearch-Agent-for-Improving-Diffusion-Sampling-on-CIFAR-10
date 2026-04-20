"""
中文：这个模块负责读取配置文件，并把默认配置和预算配置合并成一个可用字典。
English: This module loads configuration files and merges default config with budget config.
"""

from __future__ import annotations

# 中文：导入标准路径库用于跨平台路径处理。
# English: Import pathlib for cross-platform path handling.
from pathlib import Path

# 中文：导入深拷贝，避免合并配置时修改原始对象。
# English: Import deepcopy to avoid mutating original objects during merge.
from copy import deepcopy

# 中文：导入 YAML 解析器，读取配置文件。
# English: Import YAML parser to load configuration files.
import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """
    中文：递归合并字典，override 中的值覆盖 base。
    English: Recursively merge dictionaries where override values take precedence.
    """
    # 中文：复制 base，保证函数是无副作用的。
    # English: Copy base to keep this function side-effect free.
    merged = deepcopy(base)
    # 中文：逐个键处理覆盖逻辑。
    # English: Process each key from override and apply merge rules.
    for key, value in override.items():
        # 中文：如果两边都是字典，就递归合并。
        # English: If both values are dicts, merge recursively.
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            # 中文：否则直接覆盖。
            # English: Otherwise replace directly.
            merged[key] = deepcopy(value)
    # 中文：返回合并结果。
    # English: Return the merged dictionary.
    return merged


def load_yaml(path: Path) -> dict:
    """
    中文：从 YAML 文件读取配置并返回字典。
    English: Load a YAML file and return a dictionary.
    """
    # 中文：使用 UTF-8 打开文件以兼容中英文内容。
    # English: Open file in UTF-8 to support both Chinese and English text.
    with path.open("r", encoding="utf-8") as file:
        # 中文：safe_load 可避免执行不安全 YAML 标签。
        # English: safe_load avoids unsafe YAML tag execution.
        data = yaml.safe_load(file)
    # 中文：如果配置为空，返回空字典，避免后续 None 错误。
    # English: Return empty dict when file is empty to avoid None errors later.
    return data or {}


def load_config(project_root: Path, budget_name: str) -> dict:
    """
    中文：加载默认配置并叠加预算配置。
    English: Load default config and overlay budget-specific config.
    """
    # 中文：定位默认配置路径。
    # English: Locate the default configuration file.
    default_path = project_root / "configs" / "default.yaml"
    # 中文：定位预算配置路径。
    # English: Locate the selected budget configuration file.
    budget_path = project_root / "configs" / "budgets" / f"{budget_name}.yaml"

    # 中文：读取默认配置内容。
    # English: Load default configuration content.
    default_cfg = load_yaml(default_path)
    # 中文：读取预算配置内容。
    # English: Load budget configuration content.
    budget_cfg = load_yaml(budget_path)

    # 中文：合并配置，预算项优先。
    # English: Merge configs with budget values taking precedence.
    merged_cfg = _deep_merge(default_cfg, budget_cfg)
    # 中文：记录项目根目录，便于后续路径拼接。
    # English: Save project root in config for downstream path resolution.
    merged_cfg["_project_root"] = str(project_root)
    # 中文：返回最终配置。
    # English: Return final merged configuration.
    return merged_cfg

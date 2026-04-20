"""
中文：这个模块提供 FID 结果聚合与改进量计算。
English: This module provides FID aggregation and improvement calculation helpers.
"""

from __future__ import annotations

# 中文：导入 pandas 用于表格分析。
# English: Import pandas for tabular analysis.
import pandas as pd


def load_trials(csv_path: str) -> pd.DataFrame:
    """
    中文：读取试验 CSV 日志为 DataFrame。
    English: Load trial CSV log into a DataFrame.
    """
    # 中文：读取 CSV 文件。
    # English: Read CSV file.
    frame = pd.read_csv(csv_path)
    # 中文：只保留成功且 FID 有效的记录。
    # English: Keep only successful records with valid FID.
    frame = frame[(frame["status"] == "ok") & (frame["fid"].notna())]
    # 中文：返回过滤后的数据。
    # English: Return filtered table.
    return frame


def summarize_budget(frame: pd.DataFrame, budget_name: str) -> dict:
    """
    中文：汇总某预算下 baseline 与 best-search 的结果。
    English: Summarize baseline and best-search metrics for one budget.
    """
    # 中文：筛选目标预算的数据。
    # English: Filter rows for target budget.
    sub = frame[frame["budget"] == budget_name]
    # 中文：提取 baseline 记录。
    # English: Extract baseline rows.
    baseline = sub[sub["mode"] == "baseline"]
    # 中文：提取 search 记录。
    # English: Extract search rows.
    search = sub[sub["mode"] == "search"]

    # 中文：取 baseline 的最小 FID（通常只有一条）。
    # English: Get minimum baseline FID (usually one row).
    baseline_fid = baseline["fid"].min() if not baseline.empty else None
    # 中文：取 search 的最小 FID。
    # English: Get minimum search FID.
    best_fid = search["fid"].min() if not search.empty else None

    # 中文：若两者都存在则计算改进量，否则置空。
    # English: Compute improvement only when both values exist.
    if baseline_fid is not None and best_fid is not None:
        improvement = baseline_fid - best_fid
    else:
        improvement = None

    # 中文：返回结构化汇总。
    # English: Return structured summary dictionary.
    return {
        "budget": budget_name,
        "baseline_fid": baseline_fid,
        "best_fid": best_fid,
        "improvement": improvement,
    }

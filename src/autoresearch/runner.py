"""
中文：这个模块是命令行主入口，负责 baseline、search 和 summarize 三种流程。
English: This module is the CLI entrypoint for baseline, search, and summarize workflows.
"""

from __future__ import annotations

import random

# 中文：导入参数解析模块处理命令行输入。
# English: Import argparse to parse command-line arguments.
import argparse

# 中文：导入 CSV 模块用于写表格日志。
# English: Import csv for writing tabular experiment logs.
import csv

# 中文：导入 JSON 模块用于结构化文本输出。
# English: Import json for structured outputs.
import json

# 中文：导入路径工具。
# English: Import path utilities.
from pathlib import Path

# 中文：导入 Pandas 用于结果汇总显示。
# English: Import pandas for result summarization.
import pandas as pd

# 中文：导入本项目配置加载函数。
# English: Import project configuration loader.
from .config import load_config

# 中文：导入代理类。
# English: Import AutoResearch agent class.
from .agent import SimpleAutoResearchAgent

# 中文：导入采样配置类和预算估算函数。
# English: Import sampler configuration class and budget estimator.
from .sampler_space import SamplerConfig, estimate_nfe, random_candidate

# 中文：导入 EDM 试验执行函数。
# English: Import EDM trial execution function.
from .edm_adapter import run_trial

# 中文：导入 FID 汇总工具。
# English: Import FID summary helper.
from .eval_fid import summarize_budget

# 中文：导入通用工具。
# English: Import common utilities.
from .utils import ensure_dir, now_tag, append_jsonl, set_seed


def _project_root() -> Path:
    """
    中文：计算项目根目录，当前文件在 src/autoresearch 下，向上两级到根。
    English: Compute project root; this file is under src/autoresearch, so go up two levels.
    """
    return Path(__file__).resolve().parents[2]


def _trials_csv_path(project_root: Path) -> Path:
    """
    中文：返回统一试验日志 CSV 路径。
    English: Return unified trial CSV log path.
    """
    return project_root / "logs" / "trials.csv"


def _ensure_trials_csv(csv_path: Path) -> None:
    """
    中文：确保试验 CSV 存在并且包含表头。
    English: Ensure trial CSV exists and has headers.
    """
    # 中文：创建父目录。
    # English: Create parent directory.
    ensure_dir(csv_path.parent)
    # 中文：如果文件已存在则直接返回。
    # English: Return early if file already exists.
    if csv_path.exists():
        return
    # 中文：首次创建文件并写入列名。
    # English: Create file first time and write column headers.
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "mode",
                "budget",
                "trial_id",
                "status",
                "fid",
                "note",
                "nfe_estimate",
                "sampler",
            ],
        )
        writer.writeheader()


def _append_trial_csv(csv_path: Path, row: dict) -> None:
    """
    中文：向试验 CSV 追加一条记录。
    English: Append one trial record into CSV.
    """
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "mode",
                "budget",
                "trial_id",
                "status",
                "fid",
                "note",
                "nfe_estimate",
                "sampler",
            ],
        )
        writer.writerow(row)


def _baseline_sampler(cfg: dict) -> SamplerConfig:
    """
    中文：根据预算配置构造基线采样器参数。
    English: Build baseline sampler parameters from budget config.
    """
    # 中文：读取预算上限。
    # English: Read maximum NFE budget.
    max_nfe = int(cfg["budget"]["max_nfe"])
    # 中文：读取预算中的基线求解器。
    # English: Read baseline solver from budget section.
    solver = cfg["baseline"]["solver"]
    # 中文：根据求解器设置步数，保证估计 NFE 不超预算。
    # English: Set steps to keep estimated NFE within budget.
    if solver == "heun":
        num_steps = max_nfe // 2
    elif solver == "multistep":
        num_steps = int(max_nfe / 1.5)
    else:
        num_steps = max_nfe

    # 中文：组装基线配置。
    # English: Build baseline sampler config.
    return SamplerConfig(
        solver=solver,
        num_steps=max(1, num_steps),
        discretization=cfg["baseline"]["discretization"],
        schedule=cfg["baseline"]["schedule"],
        scaling=cfg["baseline"]["scaling"],
        stochastic=bool(cfg["baseline"]["stochastic"]),
        noise_scale=0.0,
    )


def run_baseline(
    budget: str,
    num_images_override: int | None = None,
    batch_size_override: int | None = None,
    eval_device_override: str | None = None,
) -> None:
    """
    中文：执行一次基线采样评估并记录结果。
    English: Execute one baseline run and log the result.
    """
    # 中文：定位项目根目录。
    # English: Resolve project root.
    root = _project_root()
    # 中文：加载预算配置。
    # English: Load budget-specific configuration.
    cfg = load_config(root, budget)
    # 中文：根据配置固定随机种子。
    # English: Set random seed from config.
    set_seed(int(cfg["runtime"]["base_seed"]))

    # 中文：如果传入了覆盖参数，则用覆盖值替代配置文件中的默认值。
    # English: Override default config values when explicit CLI overrides are provided.
    if num_images_override is not None:
        cfg["sampling"]["num_images"] = int(num_images_override)
    if batch_size_override is not None:
        cfg["sampling"]["batch_size"] = int(batch_size_override)
    if eval_device_override is not None:
        cfg["evaluation"]["eval_device"] = eval_device_override
    # 中文：准备统一日志文件路径。
    # English: Prepare unified CSV log path.
    csv_path = _trials_csv_path(root)
    _ensure_trials_csv(csv_path)

    # 中文：创建基线采样器配置。
    # English: Build baseline sampler configuration.
    sampler = _baseline_sampler(cfg)

    # 中文：创建输出目录，带时间戳避免覆盖。
    # English: Create timestamped output directory to avoid overwrite.
    output_dir = ensure_dir(root / cfg["paths"]["output_root"] / budget / "baseline" / now_tag())

    # 中文：调用 EDM 适配层执行试验。
    # English: Run one trial through EDM adapter.
    status, fid, note = run_trial(
        project_root=root,
        edm_repo=root / cfg["paths"]["edm_repo"],
        checkpoint=root / cfg["paths"]["checkpoint"],
        output_dir=output_dir,
        sampler=sampler,
        num_images=int(cfg["sampling"]["num_images"]),
        batch_size=int(cfg["sampling"]["batch_size"]),
        seed=int(cfg["runtime"]["base_seed"]),
        device=cfg["runtime"]["device"],
        fid_ref_stats=(root / cfg["evaluation"]["fid_ref_stats"]),
        eval_device=cfg["evaluation"].get("eval_device", "auto"),
    )

    # 中文：组装日志记录。
    # English: Compose log record.
    row = {
        "timestamp": now_tag(),
        "mode": "baseline",
        "budget": budget,
        "trial_id": 0,
        "status": status,
        "fid": fid,
        "note": note,
        "nfe_estimate": estimate_nfe(sampler),
        "sampler": json.dumps(sampler.to_dict(), ensure_ascii=False),
    }

    # 中文：写入 CSV 和 JSONL 两种日志，兼顾表格分析与细节追踪。
    # English: Write both CSV and JSONL logs for table analysis and detailed tracking.
    _append_trial_csv(csv_path, row)
    append_jsonl(root / "logs" / "trials.jsonl", row)

    # 中文：在终端输出本次结果。
    # English: Print run result to terminal.
    print(f"[baseline] budget={budget}, status={status}, fid={fid}, note={note}")


def run_search(
    budget: str,
    trials: int,
    num_images_override: int | None = None,
    batch_size_override: int | None = None,
    eval_device_override: str | None = None,
) -> None:
    """
    中文：执行 AutoResearch 搜索流程并记录每轮结果。
    English: Execute AutoResearch search and log every trial result.
    """
    # 中文：定位项目根目录并加载配置。
    # English: Resolve project root and load config.
    root = _project_root()
    cfg = load_config(root, budget)

    # 中文：固定基础随机种子，保证流程可复现。
    # English: Set base random seed for reproducibility.
    set_seed(int(cfg["runtime"]["base_seed"]))

    # 中文：根据命令行参数覆盖图像数量与批大小，便于快速调试。
    # English: Override image count and batch size from CLI for quick debugging.
    if num_images_override is not None:
        cfg["sampling"]["num_images"] = int(num_images_override)
    if batch_size_override is not None:
        cfg["sampling"]["batch_size"] = int(batch_size_override)
    if eval_device_override is not None:
        cfg["evaluation"]["eval_device"] = eval_device_override

    full_num_images = int(cfg["sampling"]["num_images"])
    if num_images_override is None:
        quick_default = min(1200, full_num_images)
        search_num_images = min(full_num_images, int(cfg["search"].get("quick_num_images", quick_default)))
    else:
        search_num_images = full_num_images
    fixed_seed = int(cfg["runtime"]["base_seed"])

    # 中文：准备日志路径。
    # English: Prepare log paths.
    csv_path = _trials_csv_path(root)
    _ensure_trials_csv(csv_path)

    # 中文：读取预算上限并初始化代理。
    # English: Read budget limit and initialize agent.
    max_nfe = int(cfg["budget"]["max_nfe"])
    if max_nfe >= 50:
        min_nfe = 32
    elif max_nfe >= 20:
        min_nfe = 16
    else:
        min_nfe = 1

    agent = SimpleAutoResearchAgent(max_nfe=max_nfe, warmup_trials=6)
    seen_signatures: set[str] = set()
    keep_top_k = max(0, int(cfg["search"].get("keep_top_k", 3)))
    quick_success_rows: list[dict] = []

    # 中文：以 baseline 配置作为 warmup 的出发点，减少前期纯随机抖动。
    # English: Use baseline config as warmup anchor to reduce early pure-random volatility.
    baseline_anchor = _baseline_sampler(cfg)


    def _normalize_sampler(candidate: SamplerConfig) -> SamplerConfig:
        normalized = SamplerConfig(**candidate.to_dict())
        if not normalized.stochastic:
            normalized.noise_scale = 0.0
        return normalized

    def _sampler_signature(candidate: SamplerConfig) -> str:
        normalized = _normalize_sampler(candidate)
        return json.dumps(normalized.to_dict(), sort_keys=True, ensure_ascii=False)

    def _baseline_warmup_candidate() -> SamplerConfig:
        # 中文：从 baseline 复制一份，然后做小幅局部扰动。
        # English: Copy baseline and apply small local perturbations.
        candidate = SamplerConfig(**baseline_anchor.to_dict())

        # 中文：第 1 次 warmup 直接评估 baseline 本身，后续再做轻微变异。
        # English: Evaluate exact baseline on first warmup call; mutate lightly afterwards.
        if len(agent.history) == 0:
            return _normalize_sampler(candidate)

        dim = random.choice(["steps", "solver", "disc", "schedule", "scaling", "stochastic", "noise"])
        if dim == "steps":
            candidate.num_steps = max(1, baseline_anchor.num_steps + random.choice([-4, -2, 2, 4]))
        elif dim == "solver":
            candidate.solver = random.choice(["euler", "heun"])
        elif dim == "disc":
            candidate.discretization = random.choice(["vp", "ve", "iddpm", "edm"])
        elif dim == "schedule":
            candidate.schedule = random.choice(["vp", "ve", "linear"])
        elif dim == "scaling":
            candidate.scaling = random.choice(["vp", "none"])
        elif dim == "stochastic":
            candidate.stochastic = not baseline_anchor.stochastic
        elif dim == "noise":
            candidate.noise_scale = random.choice([0.0, 0.01, 0.02, 0.05])
            if candidate.noise_scale > 0.0:
                candidate.stochastic = True

        candidate = _normalize_sampler(candidate)
        nfe = estimate_nfe(candidate)
        if nfe > max_nfe or nfe < min_nfe:
            return _normalize_sampler(baseline_anchor)
        return candidate

    # 中文：循环执行多轮试验。
    # English: Iterate through multiple trial rounds.
    for trial_id in range(1, trials + 1):
        # 中文：warmup 阶段改为 baseline 起步；之后再交给 agent 常规提案。
        # English: During warmup, start from baseline; then use normal agent proposals.
        if trial_id <= agent.warmup_trials:
            sampler = _baseline_warmup_candidate()
        else:
            sampler = _normalize_sampler(agent.propose())

        for _ in range(80):
            sampler = _normalize_sampler(sampler)
            sampler_signature = _sampler_signature(sampler)
            sampler_nfe = estimate_nfe(sampler)
            if sampler_signature not in seen_signatures and sampler_nfe >= min_nfe:
                break
            if trial_id <= agent.warmup_trials:
                sampler = _baseline_warmup_candidate()
            elif random.random() < 0.5:
                sampler = _normalize_sampler(random_candidate(max_nfe))
            else:
                sampler = _normalize_sampler(agent.propose())
        sampler = _normalize_sampler(sampler)
        seen_signatures.add(_sampler_signature(sampler))
        # 中文：创建每轮独立输出目录。
        # English: Create isolated output directory for each trial.
        output_dir = ensure_dir(root / cfg["paths"]["output_root"] / budget / "search" / f"trial_{trial_id:03d}")

        # 中文：执行试验并拿到评估结果。
        # English: Run trial and get evaluation result.
        status, fid, note = run_trial(
            project_root=root,
            edm_repo=root / cfg["paths"]["edm_repo"],
            checkpoint=root / cfg["paths"]["checkpoint"],
            output_dir=output_dir,
            sampler=sampler,
            num_images=search_num_images,
            batch_size=int(cfg["sampling"]["batch_size"]),
            seed=fixed_seed,
            device=cfg["runtime"]["device"],
            fid_ref_stats=(root / cfg["evaluation"]["fid_ref_stats"]),
            eval_device=cfg["evaluation"].get("eval_device", "auto"),
        )

        # 中文：封装本轮记录。
        # English: Package current trial record.
        row = {
            "timestamp": now_tag(),
            "mode": "search",
            "budget": budget,
            "trial_id": trial_id,
            "status": status,
            "fid": fid,
            "note": f"{note};images={search_num_images}",
            "nfe_estimate": estimate_nfe(sampler),
            "sampler": json.dumps(sampler.to_dict(), ensure_ascii=False),
        }

        if status == "ok" and fid is not None:
            quick_success_rows.append(
                {
                    "trial_id": trial_id,
                    "fid": float(fid),
                    "sampler": _normalize_sampler(sampler).to_dict(),
                }
            )

        # 中文：写入日志。
        # English: Persist logs.
        _append_trial_csv(csv_path, row)
        append_jsonl(root / "logs" / "trials.jsonl", row)

        # 中文：把结果回传给代理，驱动下一轮提案。
        # English: Feed result back to agent for next proposal decision.
        agent.update(
            {
                "status": status,
                "fid": fid,
                "sampler": _normalize_sampler(sampler).to_dict(),
                "trial_id": trial_id,
            }
        )

        # 中文：打印每轮结果进度。
        # English: Print per-trial progress.
        print(f"[search] budget={budget}, trial={trial_id}, status={status}, fid={fid}, nfe={estimate_nfe(sampler)}, images={search_num_images}")


    if search_num_images < full_num_images and keep_top_k > 0 and quick_success_rows:
        ranked_quick_rows = sorted(quick_success_rows, key=lambda item: item["fid"])[:keep_top_k]
        print(
            f"[search-refine] budget={budget}, top_k={len(ranked_quick_rows)}, "
            f"quick_images={search_num_images}, full_images={full_num_images}"
        )

        for rank_id, quick_row in enumerate(ranked_quick_rows, start=1):
            refine_sampler = _normalize_sampler(SamplerConfig(**quick_row["sampler"]))
            source_trial_id = int(quick_row["trial_id"])
            source_quick_fid = float(quick_row["fid"])
            refine_output_dir = ensure_dir(
                root / cfg["paths"]["output_root"] / budget / "search_refine" / f"trial_{source_trial_id:03d}_rank_{rank_id:02d}"
            )

            refine_status, refine_fid, refine_note = run_trial(
                project_root=root,
                edm_repo=root / cfg["paths"]["edm_repo"],
                checkpoint=root / cfg["paths"]["checkpoint"],
                output_dir=refine_output_dir,
                sampler=refine_sampler,
                num_images=full_num_images,
                batch_size=int(cfg["sampling"]["batch_size"]),
                seed=fixed_seed,
                device=cfg["runtime"]["device"],
                fid_ref_stats=(root / cfg["evaluation"]["fid_ref_stats"]),
                eval_device=cfg["evaluation"].get("eval_device", "auto"),
            )

            refine_row = {
                "timestamp": now_tag(),
                "mode": "search_refine",
                "budget": budget,
                "trial_id": source_trial_id,
                "status": refine_status,
                "fid": refine_fid,
                "note": (
                    f"{refine_note};from_trial={source_trial_id};"
                    f"quick_fid={source_quick_fid};images={full_num_images}"
                ),
                "nfe_estimate": estimate_nfe(refine_sampler),
                "sampler": json.dumps(refine_sampler.to_dict(), ensure_ascii=False),
            }

            _append_trial_csv(csv_path, refine_row)
            append_jsonl(root / "logs" / "trials.jsonl", refine_row)
            print(
                f"[search-refine] budget={budget}, source_trial={source_trial_id}, "
                f"rank={rank_id}, status={refine_status}, fid={refine_fid}, images={full_num_images}"
            )

def summarize() -> None:
    """
    中文：读取日志并汇总两个预算下 baseline 与最优搜索结果。
    English: Read logs and summarize baseline vs best search for both budgets.
    """
    # 中文：定位项目根目录。
    # English: Resolve project root path.
    root = _project_root()

    # 中文：定位 CSV 日志。
    # English: Locate CSV trial log.
    csv_path = _trials_csv_path(root)

    # 中文：如果日志不存在，直接提示并返回。
    # English: Print hint and return when no log exists.
    if not csv_path.exists():
        print("No trial logs found. Please run baseline/search first.")
        return

    # 中文：读取全部日志。
    # English: Load full trial table.
    frame = pd.read_csv(csv_path)

    # 中文：计算两个预算的汇总结果。
    # English: Compute summaries for both budgets.
    summaries = [
        summarize_budget(frame, "nfe50"),
        summarize_budget(frame, "nfe20"),
    ]

    # 中文：转换为表格并输出。
    # English: Convert to DataFrame and print.
    summary_frame = pd.DataFrame(summaries)
    print(summary_frame.to_string(index=False))

    # 中文：保存汇总结果文件，便于报告引用。
    # English: Save summary file for reporting.
    ensure_dir(root / "results")
    summary_frame.to_csv(root / "results" / "summary.csv", index=False)


def main() -> None:
    """
    中文：命令行入口函数。
    English: Command-line entry function.
    """
    # 中文：初始化参数解析器。
    # English: Initialize argument parser.
    parser = argparse.ArgumentParser(description="AutoResearch sampling runner")
    # 中文：定义一级子命令。
    # English: Define top-level subcommands.
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 中文：baseline 子命令参数。
    # English: Parameters for baseline subcommand.
    baseline_parser = subparsers.add_parser("baseline")
    baseline_parser.add_argument("--budget", choices=["nfe50", "nfe20"], required=True)
    baseline_parser.add_argument("--num-images", type=int, default=None)
    baseline_parser.add_argument("--batch-size", type=int, default=None)
    baseline_parser.add_argument("--eval-device", choices=["auto", "gpu", "cpu"], default=None)

    # 中文：search 子命令参数。
    # English: Parameters for search subcommand.
    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--budget", choices=["nfe50", "nfe20"], required=True)
    search_parser.add_argument("--trials", type=int, default=20)
    search_parser.add_argument("--num-images", type=int, default=None)
    search_parser.add_argument("--batch-size", type=int, default=None)
    search_parser.add_argument("--eval-device", choices=["auto", "gpu", "cpu"], default=None)

    # 中文：summarize 子命令无需额外参数。
    # English: Summarize subcommand requires no extra arguments.
    subparsers.add_parser("summarize")

    # 中文：解析参数。
    # English: Parse CLI arguments.
    args = parser.parse_args()

    # 中文：根据命令分发到对应流程。
    # English: Dispatch to the corresponding workflow by command.
    if args.command == "baseline":
        run_baseline(args.budget, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "search":
        run_search(args.budget, args.trials, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "summarize":
        summarize()


# 中文：当模块以脚本方式运行时执行 main。
# English: Execute main when module is run as a script.
if __name__ == "__main__":
    main()

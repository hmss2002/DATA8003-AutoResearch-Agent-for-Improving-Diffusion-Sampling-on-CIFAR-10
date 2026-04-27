"""This module is the CLI entrypoint for baseline, search, and summarize workflows."""

from __future__ import annotations

import random

import argparse

import csv

import json

from pathlib import Path

import pandas as pd

from .config import load_config

from .agent import SimpleAutoResearchAgent

from .sampler_space import SamplerConfig, estimate_nfe, random_candidate

from .edm_adapter import run_trial

from .eval_fid import summarize_budget

from .utils import ensure_dir, now_tag, append_jsonl, set_seed

def _project_root() -> Path:
    """Compute project root; this file is under src/autoresearch, so go up two levels."""
    return Path(__file__).resolve().parents[2]

def _trials_csv_path(project_root: Path) -> Path:
    """Return unified trial CSV log path."""
    return project_root / "logs" / "trials.csv"

def _ensure_trials_csv(csv_path: Path) -> None:
    """Ensure trial CSV exists and has headers."""
    ensure_dir(csv_path.parent)
    if csv_path.exists():
        return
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
    """Append one trial record into CSV."""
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
    """Build baseline sampler parameters from budget config."""
    max_nfe = int(cfg["budget"]["max_nfe"])
    solver = cfg["baseline"]["solver"]
    if solver == "heun":
        num_steps = max_nfe // 2
    elif solver == "multistep":
        num_steps = int(max_nfe / 1.5)
    else:
        num_steps = max_nfe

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
    """Execute one baseline run and log the result."""
    root = _project_root()
    cfg = load_config(root, budget)
    set_seed(int(cfg["runtime"]["base_seed"]))

    if num_images_override is not None:
        cfg["sampling"]["num_images"] = int(num_images_override)
    if batch_size_override is not None:
        cfg["sampling"]["batch_size"] = int(batch_size_override)
    if eval_device_override is not None:
        cfg["evaluation"]["eval_device"] = eval_device_override
    csv_path = _trials_csv_path(root)
    _ensure_trials_csv(csv_path)

    sampler = _baseline_sampler(cfg)

    output_dir = ensure_dir(root / cfg["paths"]["output_root"] / budget / "baseline" / now_tag())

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

    _append_trial_csv(csv_path, row)
    append_jsonl(root / "logs" / "trials.jsonl", row)

    print(f"[baseline] budget={budget}, status={status}, fid={fid}, note={note}")

def run_search(
    budget: str,
    trials: int,
    num_images_override: int | None = None,
    batch_size_override: int | None = None,
    eval_device_override: str | None = None,
) -> None:
    """Execute AutoResearch search and log every trial result."""
    root = _project_root()
    cfg = load_config(root, budget)

    set_seed(int(cfg["runtime"]["base_seed"]))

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

    csv_path = _trials_csv_path(root)
    _ensure_trials_csv(csv_path)

    max_nfe = int(cfg["budget"]["max_nfe"])
    if max_nfe >= 50:
        min_nfe = 40
    elif max_nfe >= 20:
        min_nfe = 16
    else:
        min_nfe = 1

    significant_margin_default = 0.05 if max_nfe >= 50 else 0.1
    significant_margin = float(cfg["search"].get("significant_margin", significant_margin_default))

    agent = SimpleAutoResearchAgent(
        max_nfe=max_nfe,
        warmup_trials=4 if max_nfe >= 50 else 6,
        significant_margin=significant_margin,
    )
    seen_signatures: set[str] = set()
    keep_top_k = max(0, int(cfg["search"].get("keep_top_k", 3)))
    quick_success_rows: list[dict] = []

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
        return _normalize_sampler(SamplerConfig(**baseline_anchor.to_dict()))

    for trial_id in range(1, trials + 1):
        if trial_id == 1:
            sampler = _baseline_warmup_candidate()
        else:
            sampler = _normalize_sampler(agent.propose())

        for _ in range(80):
            sampler = _normalize_sampler(sampler)
            sampler_signature = _sampler_signature(sampler)
            sampler_nfe = estimate_nfe(sampler)
            if sampler_signature not in seen_signatures and sampler_nfe >= min_nfe:
                break
            if trial_id == 1:
                sampler = _baseline_warmup_candidate()
            elif max_nfe >= 50:
                sampler = _normalize_sampler(agent.propose())
            elif random.random() < 0.5:
                sampler = _normalize_sampler(random_candidate(max_nfe))
            else:
                sampler = _normalize_sampler(agent.propose())
        sampler = _normalize_sampler(sampler)
        seen_signatures.add(_sampler_signature(sampler))
        output_dir = ensure_dir(root / cfg["paths"]["output_root"] / budget / "search" / f"trial_{trial_id:03d}")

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

        if status == "ok" and fid is not None and max_nfe >= 50 and float(fid) > 20.0:
            retry_output_dir = ensure_dir(
                root / cfg["paths"]["output_root"] / budget / "search_retry" / f"trial_{trial_id:03d}"
            )
            retry_status, retry_fid, retry_note = run_trial(
                project_root=root,
                edm_repo=root / cfg["paths"]["edm_repo"],
                checkpoint=root / cfg["paths"]["checkpoint"],
                output_dir=retry_output_dir,
                sampler=sampler,
                num_images=search_num_images,
                batch_size=int(cfg["sampling"]["batch_size"]),
                seed=fixed_seed,
                device=cfg["runtime"]["device"],
                fid_ref_stats=(root / cfg["evaluation"]["fid_ref_stats"]),
                eval_device=cfg["evaluation"].get("eval_device", "auto"),
            )
            if retry_status == "ok" and retry_fid is not None:
                first_fid = float(fid)
                fid = float(retry_fid)
                status = "ok"
                note = f"{note} | retry_for_outlier:first={first_fid:.4f},second={fid:.4f}"
            else:
                note = f"{note} | retry_for_outlier_failed:{retry_note}"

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

        _append_trial_csv(csv_path, row)
        append_jsonl(root / "logs" / "trials.jsonl", row)

        agent.update(
            {
                "status": status,
                "fid": fid,
                "sampler": _normalize_sampler(sampler).to_dict(),
                "trial_id": trial_id,
                "is_baseline_anchor": trial_id == 1,
            }
        )

        print(f"[search] budget={budget}, trial={trial_id}, status={status}, fid={fid}, nfe={estimate_nfe(sampler)}, images={search_num_images}", flush=True)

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
    """Read logs and summarize baseline vs best search for both budgets."""
    root = _project_root()

    csv_path = _trials_csv_path(root)

    if not csv_path.exists():
        print("No trial logs found. Please run baseline/search first.")
        return

    frame = pd.read_csv(csv_path)

    summaries = [
        summarize_budget(frame, "nfe20"),
        summarize_budget(frame, "nfe50"),
    ]

    summary_frame = pd.DataFrame(summaries)
    print(summary_frame.to_string(index=False))

    ensure_dir(root / "results")
    summary_frame.to_csv(root / "results" / "summary.csv", index=False)
    summary_frame.to_csv(root / "results" / "report_ready_summary.csv", index=False)

def main() -> None:
    """Command-line entry function."""
    parser = argparse.ArgumentParser(description="AutoResearch sampling runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline_parser = subparsers.add_parser("baseline")
    baseline_parser.add_argument("--budget", choices=["nfe50", "nfe20"], required=True)
    baseline_parser.add_argument("--num-images", type=int, default=None)
    baseline_parser.add_argument("--batch-size", type=int, default=None)
    baseline_parser.add_argument("--eval-device", choices=["auto", "gpu", "cpu"], default=None)

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--budget", choices=["nfe50", "nfe20"], required=True)
    search_parser.add_argument("--trials", type=int, default=20)
    search_parser.add_argument("--num-images", type=int, default=None)
    search_parser.add_argument("--batch-size", type=int, default=None)
    search_parser.add_argument("--eval-device", choices=["auto", "gpu", "cpu"], default=None)

    subparsers.add_parser("summarize")

    args = parser.parse_args()

    if args.command == "baseline":
        run_baseline(args.budget, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "search":
        run_search(args.budget, args.trials, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "summarize":
        summarize()

if __name__ == "__main__":
    main()

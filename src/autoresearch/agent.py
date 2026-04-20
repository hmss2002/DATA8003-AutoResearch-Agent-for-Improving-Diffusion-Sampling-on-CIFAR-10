"""
中文：这个模块实现一个简单可解释的 AutoResearch 代理。
English: This module implements a simple and interpretable AutoResearch agent.
"""

from __future__ import annotations

# 中文：导入类型工具，提升可读性和类型提示质量。
# English: Import typing helpers for readability and stronger type hints.
from typing import List, Dict, Optional

# 中文：导入随机模块用于轻量探索策略。
# English: Import random for lightweight exploration policy.
import random

# 中文：从搜索空间模块导入配置对象与生成函数。
# English: Import configuration object and generation helper from search space module.
from .sampler_space import SamplerConfig, random_candidate, estimate_nfe


class SimpleAutoResearchAgent:
    """
    中文：一个最小闭环代理，支持“随机探索 + 基于最优解的小扰动”。
    English: A minimal closed-loop agent with random exploration plus local mutation around the best trial.
    """

    def __init__(self, max_nfe: int, warmup_trials: int = 5) -> None:
        # 中文：记录预算上限，所有提案都必须满足该约束。
        # English: Save budget limit; all proposals must satisfy this constraint.
        self.max_nfe = max_nfe
        # 中文：记录预热轮数，预热阶段使用纯随机策略。
        # English: Save warmup trial count; warmup uses pure random strategy.
        self.warmup_trials = warmup_trials
        # 中文：保存历史结果，每条包含配置与分数。
        # English: Keep trial history where each record includes config and score.
        self.history: List[Dict] = []

    def update(self, trial_record: Dict) -> None:
        """
        中文：把最新实验结果加入历史。
        English: Append latest trial result into history.
        """
        # 中文：追加日志记录到内存历史。
        # English: Append record to in-memory history.
        self.history.append(trial_record)

    def _best_config(self) -> Optional[SamplerConfig]:
        """
        中文：返回历史中 FID 最优的配置。
        English: Return the best configuration in history by minimum FID.
        """
        # 中文：过滤出成功并且有 FID 的记录。
        # English: Filter records that succeeded and contain FID values.
        valid = [item for item in self.history if item.get("status") == "ok" and item.get("fid") is not None]
        # 中文：如果没有有效记录，则返回空。
        # English: Return None when no valid records exist.
        if not valid:
            return None
        # 中文：选择 FID 最小的一条记录。
        # English: Select the record with the lowest FID.
        best_item = min(valid, key=lambda item: item["fid"])
        # 中文：把字典还原为 SamplerConfig 对象。
        # English: Reconstruct SamplerConfig from dictionary.
        return SamplerConfig(**best_item["sampler"])

    def _mutate(self, config: SamplerConfig) -> SamplerConfig:
        """
        中文：对最优配置做小扰动，用于局部搜索。
        English: Apply small perturbations to the best config for local search.
        """
        # 中文：复制原配置字段。
        # English: Copy current configuration fields.
        new_solver = config.solver
        new_num_steps = config.num_steps
        new_discretization = config.discretization
        new_schedule = config.schedule
        new_scaling = config.scaling
        new_stochastic = config.stochastic
        new_noise_scale = config.noise_scale

        # 中文：随机决定扰动维度之一。
        # English: Randomly choose one dimension to mutate.
        which = random.choice(["steps", "steps", "steps", "disc", "schedule", "scaling", "stochastic", "noise", "solver"])

        # 中文：扰动步数并限制最小值。
        # English: Mutate step count while keeping a safe minimum.
        if which == "steps":
            new_num_steps = max(6, config.num_steps + random.choice([-2, -1, 1, 2, 4]))
        elif which == "disc":
            new_discretization = random.choice(["edm", "edm", "iddpm", "vp", "ve"])
        # 中文：扰动调度类型。
        # English: Mutate schedule type.
        elif which == "schedule":
            new_schedule = random.choice(["linear", "linear", "vp", "ve"])
        # 中文：扰动缩放类型。
        # English: Mutate scaling type.
        elif which == "scaling":
            new_scaling = random.choice(["none", "none", "vp"])
        # 中文：切换随机注入开关。
        # English: Toggle stochastic flag.
        elif which == "stochastic":
            new_stochastic = not config.stochastic
        # 中文：扰动噪声强度。
        # English: Mutate noise scale.
        elif which == "noise":
            new_noise_scale = random.choice([0.0, 0.01, 0.02, 0.05])
        # 中文：扰动求解器类型。
        # English: Mutate solver type.
        elif which == "solver":
            new_solver = random.choice(["euler", "heun"])

        if not new_stochastic:
            new_noise_scale = 0.0

        # 中文：组装新配置对象。
        # English: Build the mutated configuration object.
        candidate = SamplerConfig(
            solver=new_solver,
            num_steps=new_num_steps,
            discretization=new_discretization,
            schedule=new_schedule,
            scaling=new_scaling,
            stochastic=new_stochastic,
            noise_scale=new_noise_scale,
        )

        # 中文：若预算超标则回退为随机合法候选。
        # English: If budget is violated, fallback to a random valid candidate.
        if estimate_nfe(candidate) > self.max_nfe:
            return random_candidate(self.max_nfe)
        # 中文：否则返回变异候选。
        # English: Otherwise return the mutated candidate.
        return candidate

    def propose(self) -> SamplerConfig:
        """
        中文：生成下一轮候选配置。
        English: Propose the next trial configuration.
        """
        # 中文：预热阶段采用随机搜索，提高覆盖度。
        # English: Use random exploration during warmup for broad coverage.
        if len(self.history) < self.warmup_trials:
            return random_candidate(self.max_nfe)

        # 中文：获取历史最优配置。
        # English: Get best configuration from history.
        best = self._best_config()

        # 中文：如果还没有有效最优，继续随机探索。
        # English: Continue random exploration when no valid best exists yet.
        if best is None:
            return random_candidate(self.max_nfe)

        # 中文：保留少量随机探索，避免陷入局部最优。
        # English: Keep small random exploration to avoid local optimum traps.
        if random.random() < 0.2:
            return random_candidate(self.max_nfe)

        # 中文：围绕当前最优做局部扰动。
        # English: Perform local mutation around current best.
        return self._mutate(best)

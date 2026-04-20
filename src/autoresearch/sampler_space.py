"""
中文：这个模块定义采样器搜索空间与预算约束。
English: This module defines sampler search space and budget constraints.
"""

from __future__ import annotations

# 中文：导入 dataclass 用于声明结构化配置对象。
# English: Import dataclass for structured configuration objects.
from dataclasses import dataclass, asdict

# 中文：导入随机模块用于随机提案。
# English: Import random utilities for stochastic proposal generation.
import random


@dataclass
class SamplerConfig:
    """
    中文：采样器配置对象，所有字段都只涉及采样过程，不涉及训练。
    English: Sampler configuration object; fields only affect sampling, not training.
    """

    # 中文：求解器类型，可选 euler/heun/multistep。
    # English: Solver type, one of euler/heun/multistep.
    solver: str
    # 中文：总步数，用于决定时间离散粒度。
    # English: Number of time steps controlling discretization granularity.
    num_steps: int
    # 中文：时间离散化方式，对应 EDM 的 --disc 参数。
    # English: Time discretization method corresponding to EDM --disc.
    discretization: str
    # 中文：噪声调度方式，对应 EDM 的 --schedule 参数。
    # English: Noise schedule method corresponding to EDM --schedule.
    schedule: str
    # 中文：信号缩放方式，对应 EDM 的 --scaling 参数。
    # English: Signal scaling method corresponding to EDM --scaling.
    scaling: str
    # 中文：是否启用随机注入。
    # English: Whether to enable stochastic noise injection.
    stochastic: bool
    # 中文：随机注入强度（仅在 stochastic=True 时有效）。
    # English: Noise injection strength (active only when stochastic=True).
    noise_scale: float

    def to_dict(self) -> dict:
        """
        中文：把 dataclass 转成字典，方便日志落盘。
        English: Convert dataclass to dict for logging.
        """
        return asdict(self)


def estimate_nfe(config: SamplerConfig) -> int:
    """
    中文：根据求解器粗略估计 NFE，用于预算约束过滤。
    English: Estimate NFE from solver type for budget filtering.
    """
    # 中文：Euler 每步一次网络调用。
    # English: Euler uses one model call per step.
    if config.solver == "euler":
        return config.num_steps
    # 中文：Heun 的 NFE 通常近似 2N-1（最后一步不做二阶校正）。
    # English: Heun NFE is typically about 2N-1 (last step has no 2nd-order correction).
    if config.solver == "heun":
        return max(1, config.num_steps * 2 - 1)
    # 中文：未知求解器按极大值处理，避免越界候选被误放行。
    # English: Unknown solver gets a large penalty to avoid accidental budget violation.
    return 10**9


def random_candidate(max_nfe: int) -> SamplerConfig:
    """
    中文：生成一个满足 NFE 预算的随机候选。
    English: Generate a random candidate that satisfies the NFE budget.
    """
    # 中文：预设可选求解器。
    # English: Define available solver choices.
    solvers = ["euler", "heun"]
    # 中文：预设可选离散化。
    # English: Define available discretization choices.
    discretizations = ["edm", "edm", "edm", "iddpm", "vp", "ve"]
    # 中文：预设可选噪声调度。
    # English: Define available noise schedule choices.
    schedules = ["linear", "linear", "linear", "vp", "ve"]
    # 中文：预设可选缩放。
    # English: Define available scaling choices.
    scalings = ["none", "none", "none", "vp"]

    # 中文：使用循环直到采样出合法候选。
    # English: Sample repeatedly until a valid candidate is found.
    while True:
        # 中文：随机选择求解器。
        # English: Randomly choose a solver.
        solver = random.choice(solvers)
        # 中文：随机选择步数，范围可按预算调整。
        # English: Randomly choose step count, with a range suitable for budgets.
        if solver == "heun":
            max_steps = max(8, (max_nfe + 1) // 2)
        else:
            max_steps = max(8, max_nfe)
        num_steps = random.randint(8, max_steps)
        # 中文：随机选择离散化策略。
        # English: Randomly choose discretization strategy.
        discretization = random.choice(discretizations)
        # 中文：随机选择调度策略。
        # English: Randomly choose schedule strategy.
        schedule = random.choice(schedules)
        # 中文：随机选择缩放策略。
        # English: Randomly choose scaling strategy.
        scaling = random.choice(scalings)
        # 中文：随机决定是否启用随机注入。
        # English: Randomly toggle stochastic updates.
        stochastic = random.choice([False, False, True])
        # 中文：随机采样噪声强度。
        # English: Randomly sample noise scale.
        noise_scale = random.choice([0.0, 0.01, 0.02, 0.05])
        if not stochastic:
            noise_scale = 0.0

        # 中文：创建候选配置对象。
        # English: Build candidate configuration object.
        candidate = SamplerConfig(
            solver=solver,
            num_steps=num_steps,
            discretization=discretization,
            schedule=schedule,
            scaling=scaling,
            stochastic=stochastic,
            noise_scale=noise_scale,
        )

        # 中文：如果满足预算则返回。
        # English: Return candidate if it satisfies budget.
        if estimate_nfe(candidate) <= max_nfe:
            return candidate

"""
中文：这个模块负责调用外部 EDM 代码完成采样与评估。
English: This module calls external EDM code to run sampling and evaluation.
"""

from __future__ import annotations

# 中文：导入正则模块用于从输出中提取 FID。
# English: Import regex module to extract FID values from command output.
import importlib
import pickle
import re
import sys
import os
import socket

# 中文：导入子进程模块执行外部命令。
# English: Import subprocess to run external commands.
import subprocess

# 中文：导入路径模块处理文件路径。
# English: Import pathlib for path handling.
from pathlib import Path

# 中文：导入类型提示。
# English: Import type hints.
from typing import Any, Dict, Tuple, Optional

# 中文：导入采样配置和 NFE 估计函数。
# English: Import sampler config and NFE estimation.
from .sampler_space import SamplerConfig, estimate_nfe

# 中文：导入目录创建工具。
# English: Import directory helper.
from .utils import ensure_dir

_GEN_MODULE_CACHE: Dict[str, Any] = {}
_NET_CACHE: Dict[tuple[str, str], Any] = {}


def _pick_free_port() -> int:
    """
    中文：向系统申请一个空闲端口，避免分布式初始化端口冲突。
    English: Request a free local port from OS to avoid distributed init conflicts.
    """
    # 中文：创建临时 TCP socket 让系统分配可用端口。
    # English: Create a temporary TCP socket and let OS assign an available port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        # 中文：读取系统分配的端口号。
        # English: Read allocated port number from socket info.
        return int(sock.getsockname()[1])


def _run_command(command: list[str], cwd: Path, env: Optional[dict] = None) -> tuple[int, str, str]:
    """
    中文：在指定目录执行命令并返回退出码、标准输出、标准错误。
    English: Execute a command in a specific working directory and return code/stdout/stderr.
    """
    # 中文：启动子进程并捕获文本输出。
    # English: Run subprocess and capture text outputs.
    # 中文：在继承当前环境的基础上叠加传入环境变量。
    # English: Merge provided env vars on top of the current process environment.
    merged_env = os.environ.copy()
    if env is not None:
        merged_env.update(env)

    # 中文：强制设置为单进程分布式环境，避免继承到外部 launcher 的变量。
    # English: Force single-process distributed env to avoid inherited launcher variables.
    merged_env["MASTER_ADDR"] = "127.0.0.1"
    merged_env["MASTER_PORT"] = str(_pick_free_port())
    merged_env["RANK"] = "0"
    merged_env["LOCAL_RANK"] = "0"
    merged_env["WORLD_SIZE"] = "1"

    result = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, env=merged_env)
    # 中文：返回标准化结果。
    # English: Return normalized process result tuple.
    return result.returncode, result.stdout, result.stderr


def _extract_fid(text: str) -> Optional[float]:
    """
    中文：从命令输出文本中提取 FID 数值。
    English: Extract FID value from command output text.
    """
    # 中文：匹配常见的 FID 打印格式。
    # English: Match common FID output formats.
    patterns = [
        r"fid[^0-9]*([0-9]+\.[0-9]+)",
        r"FID[^0-9]*([0-9]+\.[0-9]+)",
    ]
    # 中文：依次尝试每个正则表达式。
    # English: Try each regex pattern one by one.
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            # 中文：命中后返回浮点数。
            # English: Convert matched string to float and return.
            return float(match.group(1))

    # 中文：EDM fid.py 常直接打印纯数字，这里回退为提取最后一个浮点数。
    # English: EDM fid.py often prints a plain numeric line; fallback to the last float in text.
    numeric_matches = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    if numeric_matches:
        return float(numeric_matches[-1])
    # 中文：未找到则返回空。
    # English: Return None when no FID is found.
    return None


def _resolve_torch_device(device: str):
    torch = importlib.import_module("torch")
    if "cuda" in (device or "").lower() and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_edm_generate_module(edm_repo: Path):
    key = str(edm_repo.resolve())
    if key in _GEN_MODULE_CACHE:
        return _GEN_MODULE_CACHE[key]
    if key not in sys.path:
        sys.path.insert(0, key)
    module = importlib.import_module("generate")
    _GEN_MODULE_CACHE[key] = module
    return module


def _get_cached_network(edm_repo: Path, checkpoint: Path, device_obj):
    key = (str(checkpoint.resolve()), str(device_obj))
    if key in _NET_CACHE:
        return _NET_CACHE[key]
    repo_key = str(edm_repo.resolve())
    if repo_key not in sys.path:
        sys.path.insert(0, repo_key)
    dnnlib = importlib.import_module("dnnlib")
    with dnnlib.util.open_url(str(checkpoint), verbose=False) as handle:
        net = pickle.load(handle)["ema"].to(device_obj)
    _NET_CACHE[key] = net
    return net


def _generate_images_inprocess(
    edm_repo: Path,
    checkpoint: Path,
    output_dir: Path,
    sampler: SamplerConfig,
    num_images: int,
    batch_size: int,
    seed: int,
    device: str,
) -> None:
    torch = importlib.import_module("torch")
    np = importlib.import_module("numpy")
    pil_image = importlib.import_module("PIL.Image")

    module = _get_edm_generate_module(edm_repo)
    torch_device = _resolve_torch_device(device)
    net = _get_cached_network(edm_repo, checkpoint, torch_device)
    net.eval()
    if torch_device.type == "cuda":
        torch.backends.cudnn.benchmark = True


    ensure_dir(output_dir)
    all_seeds = list(range(int(seed), int(seed) + int(num_images)))

    sampler_kwargs: Dict[str, Any] = {
        "solver": sampler.solver,
        "num_steps": int(sampler.num_steps),
        "discretization": sampler.discretization,
        "schedule": sampler.schedule,
        "scaling": sampler.scaling,
        "S_churn": float(sampler.noise_scale) if sampler.stochastic else 0.0,
    }

    for start_idx in range(0, len(all_seeds), int(batch_size)):
        batch_seeds = all_seeds[start_idx : start_idx + int(batch_size)]
        if not batch_seeds:
            continue

        rnd = module.StackedRandomGenerator(torch_device, batch_seeds)
        latents = rnd.randn(
            [len(batch_seeds), net.img_channels, net.img_resolution, net.img_resolution],
            device=torch_device,
        )

        class_labels = None
        if getattr(net, "label_dim", 0):
            class_labels = torch.eye(net.label_dim, device=torch_device)[
                rnd.randint(net.label_dim, size=[len(batch_seeds)], device=torch_device)
            ]

        with torch.inference_mode():
            images = module.ablation_sampler(net, latents, class_labels, randn_like=rnd.randn_like, **sampler_kwargs)
        images_np = (
            (images * 127.5 + 128)
            .clip(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

        for one_seed, image_np in zip(batch_seeds, images_np):
            image_path = output_dir / f"{int(one_seed):06d}.png"
            if image_np.shape[2] == 1:
                pil_image.fromarray(image_np[:, :, 0], "L").save(str(image_path))
            else:
                pil_image.fromarray(np.asarray(image_np), "RGB").save(str(image_path))


def run_trial(
    project_root: Path,
    edm_repo: Path,
    checkpoint: Path,
    output_dir: Path,
    sampler: SamplerConfig,
    num_images: int,
    batch_size: int,
    seed: int,
    device: str,
    fid_ref_stats: Optional[Path] = None,
    eval_device: str = "auto",
) -> Tuple[str, Optional[float], str]:
    """
    中文：执行一次采样+评估试验，返回状态、FID 和备注信息。
    English: Run one sampling+evaluation trial and return status, FID, and notes.
    """
    # 中文：如果 EDM 仓库不存在，直接返回失败状态并提示先下载。
    # English: Fail early when EDM repo is missing and remind to download assets.
    if not edm_repo.exists():
        return "failed", None, "EDM repo not found. Run scripts/fetch_assets.ps1 first."

    # 中文：如果权重不存在，直接返回失败状态并提示先下载。
    # English: Fail early when checkpoint is missing and remind to fetch checkpoint.
    if not checkpoint.exists():
        return "failed", None, "Checkpoint not found. Run scripts/fetch_assets.ps1 first."

    # 中文：创建该轮输出目录。
    # English: Create output directory for this trial.
    ensure_dir(output_dir)

    # 中文：估计 NFE 仅用于日志说明，不直接控制 EDM 内部实现。
    # English: Estimate NFE for logging; actual EDM behavior is controlled by command args.
    nfe_estimate = estimate_nfe(sampler)

    # 中文：构建 EDM 采样命令，参数使用通用形式并保留可读性。
    try:
        _generate_images_inprocess(
            edm_repo=edm_repo,
            checkpoint=checkpoint,
            output_dir=output_dir,
            sampler=sampler,
            num_images=num_images,
            batch_size=batch_size,
            seed=seed,
            device=device,
        )
    except Exception as inproc_error:
        generate_command = [
            sys.executable,
            "generate.py",
            f"--outdir={str(output_dir)}",
            f"--network={str(checkpoint)}",
            f"--seeds={seed}-{seed + num_images - 1}",
            f"--batch={batch_size}",
            f"--solver={sampler.solver}",
            f"--steps={sampler.num_steps}",
            f"--disc={sampler.discretization}",
            f"--schedule={sampler.schedule}",
            f"--scaling={sampler.scaling}",
        ]

        if sampler.stochastic:
            generate_command.append(f"--S_churn={sampler.noise_scale}")

        gen_code, _gen_stdout, gen_stderr = _run_command(generate_command, cwd=edm_repo)
        if gen_code != 0:
            message = (
                f"Sampling failed. nfe_estimate={nfe_estimate}. "
                f"inproc_err={str(inproc_error)[:300]} stderr={gen_stderr[:500]}"
            )
            return "failed", None, message

    # 中文：构建评估命令，优先读取刚生成的样本目录。
    # English: Build evaluation command against newly generated samples.
    # 中文：如果没有传入本地参考统计路径，则使用官方 CIFAR-10 参考统计 URL。
    # English: Use official CIFAR-10 reference stats URL when no local reference path is provided.
    if fid_ref_stats is None:
        ref_value = "https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz"
    else:
        ref_value = str(fid_ref_stats)

    # 中文：EDM 官方 FID 命令为 fid.py calc。
    # English: Official EDM FID command is fid.py calc.
    metrics_command = [
        sys.executable,
        "fid.py",
        "calc",
        f"--images={str(output_dir)}",
        f"--ref={ref_value}",
        f"--num={num_images}",
        f"--batch={batch_size}",
    ]

    # 中文：定义评估执行函数，mode 可选 gpu 或 cpu。
    # English: Define metric execution helper where mode is either gpu or cpu.
    def _run_metric_once(mode: str) -> tuple[int, str, str]:
        # 中文：复制当前环境变量，避免污染主进程环境。
        # English: Copy environment variables to avoid mutating parent process env.
        metric_env = os.environ.copy()
        # 中文：CPU 模式显式设置 EDM_FORCE_CPU=1，GPU 模式移除该变量。
        # English: Force CPU by setting EDM_FORCE_CPU=1, and clear it in GPU mode.
        if mode == "cpu":
            metric_env["EDM_FORCE_CPU"] = "1"
        else:
            metric_env.pop("EDM_FORCE_CPU", None)
        # 中文：运行一次 FID 评估命令。
        # English: Run one FID metric command.
        return _run_command(metrics_command, cwd=edm_repo, env=metric_env)

    # 中文：根据 eval_device 选择评估策略。
    # English: Choose metric strategy according to eval_device.
    metric_mode_used = None
    if eval_device == "gpu":
        met_code, met_stdout, met_stderr = _run_metric_once("gpu")
        metric_mode_used = "gpu"
    elif eval_device == "cpu":
        met_code, met_stdout, met_stderr = _run_metric_once("cpu")
        metric_mode_used = "cpu"
    else:
        # 中文：auto 模式下先尝试 GPU，失败后自动回退到 CPU。
        # English: In auto mode, try GPU first and fallback to CPU on failure.
        first_code, first_stdout, first_stderr = _run_metric_once("gpu")
        if first_code == 0:
            met_code, met_stdout, met_stderr = first_code, first_stdout, first_stderr
            metric_mode_used = "gpu"
        else:
            second_code, second_stdout, second_stderr = _run_metric_once("cpu")
            met_code, met_stdout, met_stderr = second_code, second_stdout, second_stderr
            metric_mode_used = "cpu_fallback"
            # 中文：如果回退后仍失败，保留两次错误信息帮助排查。
            # English: If fallback also fails, keep both error snippets for diagnosis.
            if second_code != 0:
                merged_err = (
                    f"gpu_err={first_stderr[:300]} | cpu_err={second_stderr[:300]}"
                )
                return "failed", None, f"Metric failed. nfe_estimate={nfe_estimate}. stderr={merged_err}"

    # 中文：如果评估失败，返回失败并提示查看日志。
    # English: Return failure with diagnostics when metric command fails.
    if met_code != 0:
        message = f"Metric failed. nfe_estimate={nfe_estimate}. stderr={met_stderr[:500]}"
        return "failed", None, message

    # 中文：从评估输出中提取 FID。
    # English: Extract FID value from evaluation stdout.
    fid_value = _extract_fid(met_stdout)

    # 中文：如果没提取到 FID，就标记失败避免错误结论。
    # English: Mark as failed if FID parsing fails to avoid incorrect conclusions.
    if fid_value is None:
        message = "Metric completed but FID was not parsed from output."
        return "failed", None, message

    # 中文：返回成功结果并附简短说明。
    # English: Return success with a concise note.
    message = f"ok: nfe_estimate={nfe_estimate}, fid={fid_value:.4f}, seed={seed}, eval_mode={metric_mode_used}"
    return "ok", fid_value, message

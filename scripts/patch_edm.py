"""
中文：这个脚本用于给外部 EDM 仓库打兼容补丁，支持评估阶段 GPU 失败时自动回退 CPU。
English: This script patches external EDM repo for compatibility and GPU-to-CPU fallback in metric stage.
"""

from __future__ import annotations

from pathlib import Path
import argparse


def replace_once(text: str, old: str, new: str, tag: str) -> tuple[str, bool]:
    """
    中文：执行一次字符串替换；如果目标内容不存在则保持原文。
    English: Perform one replacement; keep original text if pattern is absent.
    """
    if new in text:
        return text, False
    if old not in text:
        raise RuntimeError(f"Patch target not found: {tag}")
    return text.replace(old, new, 1), True


def patch_distributed(edm_root: Path) -> bool:
    """
    中文：补丁 distributed.py，使 CPU 模式不再强制设置 CUDA 设备。
    English: Patch distributed.py so CPU mode does not force CUDA device.
    """
    path = edm_root / "torch_utils" / "distributed.py"
    text = path.read_text(encoding="utf-8")

    old = (
        "    backend = 'gloo' if os.name == 'nt' else 'nccl'\n"
        "    torch.distributed.init_process_group(backend=backend, init_method='env://')\n"
        "    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))\n\n"
        "    sync_device = torch.device('cuda') if get_world_size() > 1 else None\n"
        "    training_stats.init_multiprocessing(rank=get_rank(), sync_device=sync_device)\n"
    )
    new = (
        "    # 中文：如果环境变量强制 CPU，或者 CUDA 不可用，则回退到 CPU 后端。\n"
        "    # English: Fallback to CPU backend when CPU is forced or CUDA is unavailable.\n"
        "    force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'\n"
        "    use_cuda = torch.cuda.is_available() and (not force_cpu)\n\n"
        "    # 中文：Windows 推荐 gloo；Linux 在 CUDA 可用时优先 nccl。\n"
        "    # English: Prefer gloo on Windows; use nccl on Linux when CUDA is available.\n"
        "    if use_cuda and os.name != 'nt':\n"
        "        backend = 'nccl'\n"
        "    else:\n"
        "        backend = 'gloo'\n\n"
        "    torch.distributed.init_process_group(backend=backend, init_method='env://')\n\n"
        "    # 中文：只有在 CUDA 可用时才设置 GPU 设备，避免 CPU 环境报错。\n"
        "    # English: Set CUDA device only when CUDA is available to avoid CPU-only failures.\n"
        "    if use_cuda:\n"
        "        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))\n\n"
        "    # 中文：多进程统计同步设备在 CUDA 可用时才使用 cuda。\n"
        "    # English: Use CUDA as sync device only when CUDA is available in multi-process mode.\n"
        "    sync_device = torch.device('cuda') if (get_world_size() > 1 and use_cuda) else None\n"
        "    training_stats.init_multiprocessing(rank=get_rank(), sync_device=sync_device)\n"
    )

    patched_text, changed = replace_once(text, old, new, "distributed.py core block")
    if changed:
        path.write_text(patched_text, encoding="utf-8")
    return changed


def patch_generate(edm_root: Path) -> bool:
    """
    中文：补丁 generate.py，允许在无 CUDA 场景下自动切换 CPU。
    English: Patch generate.py to support automatic CPU fallback when CUDA is unavailable.
    """
    path = edm_root / "generate.py"
    text = path.read_text(encoding="utf-8")

    changed_any = False

    old_sig = "def main(network_pkl, outdir, subdirs, seeds, class_idx, max_batch_size, device=torch.device('cuda'), **sampler_kwargs):"
    new_sig = "def main(network_pkl, outdir, subdirs, seeds, class_idx, max_batch_size, device=None, **sampler_kwargs):"
    text, changed = replace_once(text, old_sig, new_sig, "generate.py signature")
    changed_any = changed_any or changed

    old_init = "    dist.init()\n"
    new_init = (
        "    # 中文：若未显式指定设备，则自动根据 CUDA 可用性选择设备。\n"
        "    # English: If device is not explicitly provided, choose by CUDA availability.\n"
        "    if device is None:\n"
        "        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n\n"
        "    # 中文：在 CPU 设备下设置环境变量，通知分布式工具不要强制 CUDA。\n"
        "    # English: On CPU mode, set env flag so distributed helper does not force CUDA.\n"
        "    if device.type == 'cpu':\n"
        "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
        "    dist.init()\n"
    )
    text, changed = replace_once(text, old_init, new_init, "generate.py dist.init block")
    changed_any = changed_any or changed

    if changed_any:
        path.write_text(text, encoding="utf-8")
    return changed_any


def patch_fid(edm_root: Path) -> bool:
    """
    中文：补丁 fid.py，使 FID 评估在 CPU 模式下可运行。
    English: Patch fid.py so FID evaluation can run in CPU mode.
    """
    path = edm_root / "fid.py"
    text = path.read_text(encoding="utf-8")
    changed_any = False

    old_sig = "    num_workers=3, prefetch_factor=2, device=torch.device('cuda'),\n"
    new_sig = "    num_workers=3, prefetch_factor=2, device=None,\n"
    text, changed = replace_once(text, old_sig, new_sig, "fid.py function signature")
    changed_any = changed_any or changed

    old_open = "def calculate_inception_stats(\n"
    add_block = (
        "def calculate_inception_stats(\n"
    )
    if "force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'" not in text:
        marker = "    # Rank 0 goes first.\n"
        insert = (
            "    # 中文：如果未指定设备，则根据 CUDA 可用性自动选择。\n"
            "    # English: Auto-select device by CUDA availability when no device is provided.\n"
            "    if device is None:\n"
            "        force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'\n"
            "        if torch.cuda.is_available() and (not force_cpu):\n"
            "            device = torch.device('cuda')\n"
            "        else:\n"
            "            device = torch.device('cpu')\n\n"
        )
        if marker not in text:
            raise RuntimeError("Patch target not found: fid.py device auto-select block")
        text = text.replace(marker, insert + marker, 1)
        changed_any = True

    if "os.environ['EDM_FORCE_CPU'] = '1'" not in text:
        old_calc = (
            "def calc(image_path, ref_path, num_expected, seed, batch):\n"
            "    \"\"\"Calculate FID for a given set of images.\"\"\"\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        new_calc = (
            "def calc(image_path, ref_path, num_expected, seed, batch):\n"
            "    \"\"\"Calculate FID for a given set of images.\"\"\"\n"
            "    # 中文：CPU 环境下设置标记，避免后续流程误用 CUDA。\n"
            "    # English: Set CPU flag when CUDA is unavailable to prevent accidental CUDA usage.\n"
            "    if not torch.cuda.is_available():\n"
            "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        text, changed = replace_once(text, old_calc, new_calc, "fid.py calc CPU flag")
        changed_any = changed_any or changed

        old_ref = (
            "def ref(dataset_path, dest_path, batch):\n"
            "    \"\"\"Calculate dataset reference statistics needed by 'calc'.\"\"\"\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        new_ref = (
            "def ref(dataset_path, dest_path, batch):\n"
            "    \"\"\"Calculate dataset reference statistics needed by 'calc'.\"\"\"\n"
            "    # 中文：CPU 环境下设置标记，避免后续流程误用 CUDA。\n"
            "    # English: Set CPU flag when CUDA is unavailable to prevent accidental CUDA usage.\n"
            "    if not torch.cuda.is_available():\n"
            "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        text, changed = replace_once(text, old_ref, new_ref, "fid.py ref CPU flag")
        changed_any = changed_any or changed

    if changed_any:
        path.write_text(text, encoding="utf-8")
    return changed_any


def main() -> None:
    """
    中文：主入口，执行全部 EDM 兼容补丁。
    English: Main entrypoint that applies all EDM compatibility patches.
    """
    parser = argparse.ArgumentParser(description="Patch external EDM for compatibility")
    parser.add_argument("--edm-path", type=str, required=True, help="Path to external EDM repo")
    args = parser.parse_args()

    edm_root = Path(args.edm_path).resolve()
    if not edm_root.exists():
        raise FileNotFoundError(f"EDM path not found: {edm_root}")

    changed = False
    changed = patch_distributed(edm_root) or changed
    changed = patch_generate(edm_root) or changed
    changed = patch_fid(edm_root) or changed

    if changed:
        print("[OK] EDM compatibility patch applied.")
    else:
        print("[Skip] EDM compatibility patch already applied.")


if __name__ == "__main__":
    main()

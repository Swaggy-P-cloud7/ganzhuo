"""公共工具函数。"""
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def get_project_root() -> Path:
    """返回项目根目录（src/ 的上一级目录）。"""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: Any) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证训练可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """自动选择可用设备：CUDA -> MPS -> CPU。"""
    if device not in ("auto", "cuda", "cpu", "mps"):
        raise ValueError(f"未知 device: {device!r}（可选 auto/cuda/mps/cpu）")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    return torch.device(device)


def save_json(obj: Any, path: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Any) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def denormalize(tensor: torch.Tensor, mean: tuple, std: tuple) -> torch.Tensor:
    """反归一化（还原到 [0,1]），用于可视化。tensor 形状 (3, H, W)。"""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor.clamp_(0, 1)


def save_checkpoint(path: Any, model: torch.nn.Module, optimizer: Any = None,
                    scheduler: Any = None, epoch: int = 0, best_acc: float = 0.0,
                    classes: list = None, **extra: Any) -> None:
    """保存模型权重与训练状态。"""
    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
        "best_acc": best_acc,
        "model_state_dict": model.state_dict(),
        "classes": classes,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    checkpoint.update(extra)
    torch.save(checkpoint, str(path))


def load_checkpoint(path: Any, model: torch.nn.Module, device: torch.device = None,
                    optimizer: Any = None, scheduler: Any = None) -> Dict[str, Any]:
    """加载权重（用于推理或恢复训练）。"""
    checkpoint = torch.load(str(path), map_location=device or "cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint

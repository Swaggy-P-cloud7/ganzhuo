"""数据集与数据加载器。"""
from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

# ImageNet 统计量：预训练权重要求，也是常规归一化选择
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """训练集数据增强：随机裁剪/翻转/旋转/颜色抖动，增强泛化能力。

    使用 BICUBIC 插值并适度放宽裁剪范围（scale 0.75~1.0），保留更多花朵细节。
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    """验证/测试集：按短边等比缩放 + 中心裁剪 + 归一化（不做随机增强）。

    BICUBIC 插值 + 等比缩放保留更多清晰度；中心裁剪避免拉伸变形。
    """
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_datasets(data_dir: Path, image_size: int = 224) -> Tuple[Dataset, Dataset, Dataset]:
    """读取已划分好的 train/val/test 三个子目录（ImageFolder 格式）。"""
    data_dir = Path(data_dir)
    train_set = datasets.ImageFolder(data_dir / "train",
                                     transform=get_train_transform(image_size))
    val_set = datasets.ImageFolder(data_dir / "val",
                                   transform=get_eval_transform(image_size))
    test_set = datasets.ImageFolder(data_dir / "test",
                                    transform=get_eval_transform(image_size))
    return train_set, val_set, test_set


def build_loaders(data_dir: Path, image_size: int = 224, batch_size: int = 32,
                  num_workers: int = 4, pin_memory: bool = False):
    """构建三个 DataLoader。"""
    train_set, val_set, test_set = build_datasets(data_dir, image_size)

    common = dict(num_workers=num_workers, pin_memory=pin_memory)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader

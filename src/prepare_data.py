"""下载并划分花卉数据集为 train / val / test。

用法：
    1) 自动下载（需要 kagglehub，可联网，首次会下载约 200MB）：
        python src/prepare_data.py --download

    2) 手动下载后指定源目录（每个子目录是一个类别）：
        python src/prepare_data.py --source 你的解压目录/flowers

划分策略：按类别分层抽样（stratified split），默认 train:val:test = 75:15:10。
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import List

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(dir_path: Path) -> List[Path]:
    """列出目录下所有图片文件（按文件名排序，保证可复现）。"""
    if not dir_path.is_dir():
        return []
    return sorted(p for p in dir_path.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS)


def find_class_root(base: Path) -> Path:
    """在 base 及其子目录中定位"类别根目录"。

    判定规则：某个目录的直接子目录都包含图片文件，则该目录就是类别根目录
    （其直接子目录即各类别文件夹）。兼容 kagglehub 下载后的嵌套结构。
    """
    base = Path(base)
    dirs = [base] + [p for p in base.rglob("*") if p.is_dir()]
    for cand in dirs:
        subdirs = [p for p in cand.iterdir() if p.is_dir()]
        if subdirs and all(list_images(sd) for sd in subdirs):
            return cand
    raise FileNotFoundError(
        f"在 {base} 中未找到类别目录。请确认每个类别的图片都放在以类别命名的子目录下。")


def stratified_split(files: List[Path], val_ratio: float, test_ratio: float,
                     seed: int):
    """按类别分层抽样，返回 (train, val, test) 三个列表。

    保证三个集合都不为空（每个类别至少需要 3 张图片）。
    """
    n = len(files)
    if n < 3:
        raise ValueError(f"类别图片过少（仅 {n} 张），无法划分为 train/val/test，请检查数据。")

    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    n_test = min(n_test, n - 2)          # 给 val / train 至少各留 1 张
    n_val = min(n_val, n - 1 - n_test)   # 给 train 至少留 1 张

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    test = [files[i] for i in idx[:n_test]]
    val = [files[i] for i in idx[n_test:n_test + n_val]]
    train = [files[i] for i in idx[n_test + n_val:]]
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并划分花卉数据集")
    parser.add_argument("--download", action="store_true",
                        help="使用 kagglehub 自动下载 alxmamaev/flowers-recognition")
    parser.add_argument("--source", type=str, default=None,
                        help="类别目录所在路径（每个子目录是一个类别）")
    parser.add_argument("--output", type=str, default="data/flowers",
                        help="输出目录，默认为 data/flowers")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--move", action="store_true",
                        help="用移动代替复制（更快，但会清空源目录中的文件）")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    output = (root / args.output).resolve()

    # 1) 定位源目录
    if args.download:
        # 把 kagglehub 缓存放到项目内部，避免家目录 .cache 无写权限导致 PermissionError
        os.environ.setdefault(
            "KAGGLEHUB_CACHE",
            str(root / "data" / ".kagglehub-cache"),
        )
        import kagglehub
        cache_path = kagglehub.dataset_download("alxmamaev/flowers-recognition")
        print(f"[1/3] 数据集已下载/缓存到: {cache_path}")
        source = find_class_root(Path(cache_path))
    elif args.source:
        source = find_class_root(Path(args.source).resolve())
    else:
        parser.error("请指定 --download 或 --source（详见 --help）")

    print(f"[1/3] 类别根目录: {source}")

    # 2) 逐类划分并复制
    classes = sorted([p for p in source.iterdir() if p.is_dir() and list_images(p)])
    if not classes:
        raise FileNotFoundError(f"{source} 下没有包含图片的类别目录")
    print(f"[2/3] 发现 {len(classes)} 个类别，开始划分（copy2 可能需数分钟）...")

    copy_fn = shutil.move if args.move else shutil.copy2
    total = 0
    summary = []
    for cls in classes:
        files = list_images(cls)
        train, val, test = stratified_split(files, args.val_ratio, args.test_ratio, args.seed)
        counts = {}
        for split, flist in [("train", train), ("val", val), ("test", test)]:
            dst_dir = output / split / cls.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in flist:
                copy_fn(str(f), str(dst_dir / f.name))
            counts[split] = len(flist)
        total += len(files)
        summary.append((cls.name, len(files), counts["train"], counts["val"], counts["test"]))
        print(f"    {cls.name}: 共 {len(files)} 张 "
              f"(train={counts['train']}, val={counts['val']}, test={counts['test']})")

    # 3) 汇总
    print(f"[3/3] 划分完成，共 {total} 张图片，输出到 {output}")
    print("=" * 70)
    print(f"{'类别':<46}{'总数':>6}{'train':>8}{'val':>8}{'test':>8}")
    for name, n, tr, va, te in summary:
        print(f"{name:<46}{n:>6}{tr:>8}{va:>8}{te:>8}")


if __name__ == "__main__":
    main()

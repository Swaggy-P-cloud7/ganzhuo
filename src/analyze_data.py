"""数据分析：用 NumPy / Pandas / Matplotlib 对数据集做统计与可视化。

对应考核要求中的"数据处理与分析（Python、NumPy、Pandas、Matplotlib）"。

输出（reports/figures/）：
    - class_distribution.png   每个类别的图片数量分布（train/val/test 堆叠）
    - sample_grid.png          每类抽样一张示例图片的拼图
    - image_size_dist.png      图片宽/高分布直方图
    - channel_stats.png        抽样图片的 RGB 三通道均值与标准差
    以及 reports/data_summary.csv  每个类别在各划分中的数量统计表

用法：
    python src/analyze_data.py --data-dir data/flowers --max-per-class 30
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无图形界面环境也能保存图片
import matplotlib.pyplot as plt

# 让图表正常显示中文（Windows 自带中文字体），并修正负号
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def short_label(name: str, max_len: int = 22) -> str:
    """把 'Apple___Apple_scab' 之类的类别名换成更易读的短名。"""
    s = name.replace("___", ": ").replace("_", " ")
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def scan_dataset(data_dir: Path) -> pd.DataFrame:
    """遍历 train/val/test，返回包含 split/class/path 的 DataFrame。"""
    rows = []
    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in cls_dir.iterdir():
                if f.suffix.lower() in IMG_EXTS:
                    rows.append({"split": split, "class": cls_dir.name, "path": str(f)})
    return pd.DataFrame(rows, columns=["split", "class", "path"])


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """各类别图片数量分布（按 split 堆叠的横向条形图）。"""
    pivot = (df.groupby(["class", "split"]).size()
             .unstack(fill_value=0)
             .sort_values(by="train", ascending=True))

    fig, ax = plt.subplots(figsize=(10, 14))
    y = np.arange(len(pivot))
    bar_height = 0.35
    for i, split in enumerate(("train", "val", "test")):
        values = pivot.get(split, pd.Series(0, index=pivot.index)).values
        ax.barh(y + (i - 1) * bar_height, values, height=bar_height, label=split)

    ax.set_yticks(y)
    ax.set_yticklabels([short_label(c) for c in pivot.index], fontsize=7)
    ax.set_xlabel("图片数量")
    ax.set_title("各类别图片数量分布（train / val / test）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  已保存类别分布图: {out_path}")


def plot_sample_grid(df: pd.DataFrame, out_path: Path, data_dir: Path) -> None:
    """每类抽样一张图片做拼图，直观展示叶片外观差异。"""
    classes = sorted(df["class"].unique())
    n = len(classes)
    cols = 6
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    axes = np.asarray(axes).reshape(-1)

    for i, cls in enumerate(classes):
        path = df.loc[df["class"] == cls, "path"].iloc[0]
        ax = axes[i]
        try:
            img = Image.open(path).convert("RGB")
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, "读取失败", ha="center", va="center", fontsize=8)
        ax.set_title(short_label(cls, 18), fontsize=6.5)
        ax.axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"每类抽样示例（共 {n} 类）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  已保存示例拼图: {out_path}")


def plot_image_size_dist(df: pd.DataFrame, out_path: Path, max_per_class: int) -> None:
    """抽样统计图片宽/高分布。"""
    widths, heights = [], []
    rng = np.random.default_rng(42)
    for cls, grp in df.groupby("class"):
        sample = grp.sample(n=min(len(grp), max_per_class), random_state=rng.integers(0, 1 << 30))
        for path in sample["path"]:
            try:
                with Image.open(path) as im:
                    w, h = im.size
                widths.append(w)
                heights.append(h)
            except Exception:
                pass

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(widths, bins=30, color="steelblue", edgecolor="white")
    axes[0].set_title(f"图片宽度分布（抽样 {len(widths)} 张）")
    axes[0].set_xlabel("宽度 (px)")
    axes[0].set_ylabel("数量")

    axes[1].hist(heights, bins=30, color="darkorange", edgecolor="white")
    axes[1].set_title(f"图片高度分布（抽样 {len(heights)} 张）")
    axes[1].set_xlabel("高度 (px)")
    axes[1].set_ylabel("数量")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    if widths:
        print(f"  图片尺寸: 宽 {min(widths)}~{max(widths)}px, 高 {min(heights)}~{max(heights)}px")
    print(f"  已保存尺寸分布图: {out_path}")


def plot_channel_stats(df: pd.DataFrame, out_path: Path, max_per_class: int) -> None:
    """抽样计算 RGB 三通道的均值与标准差（NumPy），并可视化。"""
    means, stds = [], []
    rng = np.random.default_rng(7)
    for cls, grp in df.groupby("class"):
        sample = grp.sample(n=min(len(grp), max_per_class), random_state=rng.integers(0, 1 << 30))
        for path in sample["path"]:
            try:
                arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                means.append(arr.mean(axis=(0, 1)))   # (3,)
                stds.append(arr.std(axis=(0, 1)))     # (3,)
            except Exception:
                pass

    means = np.array(means)
    stds = np.array(stds)
    if len(means) == 0:
        print("  （无可用图片，跳过通道统计）")
        return

    channel_names = ["R", "G", "B"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(x, means.mean(axis=0), yerr=means.std(axis=0), capsize=5,
                color=["#d62728", "#2ca02c", "#1f77b4"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(channel_names)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("RGB 三通道像素均值")
    axes[0].set_ylabel("均值（0~1）")

    axes[1].bar(x, stds.mean(axis=0), yerr=stds.std(axis=0), capsize=5,
                color=["#d62728", "#2ca02c", "#1f77b4"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(channel_names)
    axes[1].set_title("RGB 三通道像素标准差")
    axes[1].set_ylabel("标准差（0~1）")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  通道均值: {np.round(means.mean(axis=0), 4)}")
    print(f"  通道标准差: {np.round(stds.mean(axis=0), 4)}")
    print(f"  已保存通道统计图: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="花卉数据集统计分析")
    parser.add_argument("--data-dir", type=str, default="data/flowers",
                        help="划分后的数据集目录（含 train/val/test）")
    parser.add_argument("--out-dir", type=str, default="reports/figures",
                        help="图片输出目录")
    parser.add_argument("--max-per-class", type=int, default=30,
                        help="每类抽样上限（用于尺寸/通道统计）")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = (root / args.data_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"扫描数据集: {data_dir}")
    df = scan_dataset(data_dir)
    if df.empty:
        raise SystemExit("未扫描到数据，请先运行 prepare_data.py 准备数据集。")

    print(f"共 {len(df)} 张图片，{df['class'].nunique()} 个类别，"
          f"train={len(df[df.split == 'train'])}, "
          f"val={len(df[df.split == 'val'])}, "
          f"test={len(df[df.split == 'test'])}")

    # 各类别数量统计表（Pandas）
    summary = (df.groupby(["class", "split"]).size()
               .unstack(fill_value=0)
               .sort_index())
    summary["total"] = summary.sum(axis=1)
    summary_csv = root / "reports" / "data_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_csv, encoding="utf-8-sig")
    print(f"  已保存数量统计表: {summary_csv}")

    print("\n开始绘图...")
    plot_class_distribution(df, out_dir / "class_distribution.png")
    plot_sample_grid(df, out_dir / "sample_grid.png", data_dir)
    plot_image_size_dist(df, out_dir / "image_size_dist.png", args.max_per_class)
    plot_channel_stats(df, out_dir / "channel_stats.png", args.max_per_class)

    print("\n数据分析完成。图像已输出到:", out_dir)


if __name__ == "__main__":
    main()

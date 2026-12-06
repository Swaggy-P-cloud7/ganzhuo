"""用训练好的模型对新图片做分类预测。

用法：
    单张图片：
        python src/predict.py --image 图片路径 [--checkpoint outputs/checkpoints/best.pth]
    整个文件夹：
        python src/predict.py --dir 文件夹路径 --topk 3

输出：
    - 控制台打印 Top-K 类别与置信度
    - 单张图片：可视化结果保存到 outputs/figures/predict_xxx.png
    - 文件夹：汇总结果保存到 outputs/logs/predictions.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 让图表正常显示中文（Windows 自带中文字体），并修正负号
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
from PIL import Image

from dataset import get_eval_transform
from model.resnet import build_model
from utils import ensure_dir, get_device, get_project_root, load_json

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_model(checkpoint_path, model_name, image_size, device):
    """根据 checkpoint 与配置加载模型，返回 (model, classes)。"""
    raw = torch.load(str(checkpoint_path), map_location="cpu")

    classes = raw.get("classes")
    if classes is None:
        # 回退：从同目录 classes.json 读取
        cfg = load_json(Path(checkpoint_path).parent / "classes.json")
        classes = cfg.get("classes")
        model_name = model_name or cfg.get("model", "resnet18")
        image_size = image_size or cfg.get("image_size", 224)

    if classes is None:
        raise RuntimeError("checkpoint 中缺少类别信息（classes），无法确定输出维度。")

    num_classes = len(classes)
    model = build_model(model_name, num_classes=num_classes)
    model.load_state_dict(raw["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, classes


def predict_image(model, image_path, transform, device, topk=5):
    """对单张图片预测，返回 (topk 索引数组, topk 概率数组)。"""
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    topk_probs, topk_idx = probs.topk(min(topk, probs.numel()))
    return topk_idx.cpu().numpy(), topk_probs.cpu().numpy()


def visualize(image_path, class_names, top_idx, top_probs, out_dir):
    """把原图 + 预测结果画出来并保存。"""
    img = Image.open(image_path).convert("RGB")
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.imshow(img)
    ax.axis("off")

    lines = ["预测结果:"]
    for i, (idx, p) in enumerate(zip(top_idx, top_probs)):
        marker = " ->" if i == 0 else "   "
        lines.append(f"{marker} {p * 100:5.1f}%  {class_names[idx]}")
    text = "\n".join(lines)
    ax.set_title(text, fontsize=10, loc="left", pad=10)
    fig.tight_layout()

    out_path = out_dir / f"predict_{Path(image_path).stem}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="花卉分类推理")
    parser.add_argument("--image", type=str, default=None, help="单张图片路径")
    parser.add_argument("--dir", type=str, default=None, help="图片文件夹路径")
    parser.add_argument("--checkpoint", type=str,
                        default="outputs/checkpoints/best.pth")
    parser.add_argument("--model", type=str, default=None,
                        help="模型结构 resnet18/resnet34/resnet50（缺省时从 classes.json 读取）")
    parser.add_argument("--image-size", type=int, default=None,
                        help="输入尺寸（缺省时从 classes.json 读取）")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    root = get_project_root()
    checkpoint = (root / args.checkpoint).resolve()
    if not checkpoint.exists():
        raise SystemExit(f"未找到 checkpoint: {checkpoint}")

    # 读取配置（image_size / model 优先用命令行，其次 classes.json）
    cfg_path = checkpoint.parent / "classes.json"
    cfg = load_json(cfg_path) if cfg_path.exists() else {}
    model_name = args.model or cfg.get("model", "resnet18")
    image_size = args.image_size or cfg.get("image_size", 224)

    device = get_device(args.device)
    print(f"使用设备: {device}")
    model, classes = load_model(checkpoint, model_name, image_size, device)
    print(f"模型: {model_name} | 类别数: {len(classes)} | 输入尺寸: {image_size}")

    transform = get_eval_transform(image_size)
    out_root = ensure_dir(root / "outputs")

    if args.image:
        image_path = Path(args.image).resolve()
        top_idx, top_probs = predict_image(model, image_path, transform, device,
                                           topk=args.topk)
        print(f"\n图片: {image_path}")
        for i, (idx, p) in enumerate(zip(top_idx, top_probs)):
            print(f"  Top{i + 1}: {p * 100:6.2f}%  {classes[idx]}")
        fig_path = visualize(image_path, classes, top_idx, top_probs,
                             out_root / "figures")
        print(f"可视化结果: {fig_path}")

    elif args.dir:
        folder = Path(args.dir).resolve()
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise SystemExit(f"{folder} 下没有图片文件")
        print(f"\n共 {len(files)} 张图片，开始预测...")

        results = []
        for f in files:
            top_idx, top_probs = predict_image(model, f, transform, device,
                                               topk=args.topk)
            top1 = classes[int(top_idx[0])]
            conf = float(top_probs[0])
            results.append((f.name, top1, conf))
            print(f"  {f.name:<40} -> {top1:<40} {conf * 100:6.2f}%")

        csv_path = out_root / "logs" / "predictions.csv"
        ensure_dir(csv_path.parent)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            import csv
            writer = csv.writer(fh)
            writer.writerow(["image", "predicted_class", "confidence"])
            for row in results:
                writer.writerow(row)
        print(f"\n预测结果已保存: {csv_path}")
    else:
        parser.error("请指定 --image 或 --dir")


if __name__ == "__main__":
    main()

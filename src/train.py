"""训练手写 ResNet 进行花卉分类。

用法：
    python src/train.py --data-dir data/flowers --model resnet18 --epochs 30

输出（outputs/）：
    - checkpoints/best.pth        验证集准确率最高的模型
    - checkpoints/last.pth        最后一个 epoch 的模型（可用于断点续训）
    - checkpoints/classes.json    类别索引 -> 类别名称
    - logs/history.csv            每个 epoch 的 train/val 的 loss 与 acc
    - figures/training_curves.png 训练与验证曲线
    - figures/confusion_matrix.png 测试集混淆矩阵
    - logs/test_report.txt        测试集分类报告
"""

import argparse
import csv
import sys
import time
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
import torch.nn as nn

from dataset import build_loaders
from model.resnet import build_model
from utils import (ensure_dir, get_device, get_project_root, load_checkpoint,
                   save_checkpoint, save_json, set_seed)

try:
    from tqdm import tqdm
except ImportError:  # 没有 tqdm 时退化为普通循环
    def tqdm(iterable, **kwargs):
        return iterable


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """训练一个 epoch，返回 (平均 loss, 准确率)。"""
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:  # GPU 混合精度
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在验证/测试集上评估，返回 (loss, acc, 预测数组, 标签数组)。"""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    acc = correct / total
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return running_loss / total, acc, preds, labels


def plot_curves(history, out_path):
    """绘制训练/验证的 loss 与准确率曲线。"""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss 曲线")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy 曲线")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def short_label(name, max_len=24):
    s = name.replace("___", ": ").replace("_", " ")
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def final_test_report(model, test_loader, criterion, device, class_names, out_root):
    """测试集评估：准确率 + 混淆矩阵 + 分类报告。"""
    _, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"\n===== 测试集评估 =====\n测试集准确率: {test_acc * 100:.2f}%")

    try:
        from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                                     classification_report, confusion_matrix)

        report = classification_report(labels, preds, target_names=class_names,
                                       digits=3, zero_division=0)
        report_path = out_root / "logs" / "test_report.txt"
        ensure_dir(report_path.parent)
        report_path.write_text(
            f"测试集准确率: {test_acc * 100:.2f}%\n\n{report}", encoding="utf-8")
        print(report)
        print(f"  分类报告已保存: {report_path}")

        cm = confusion_matrix(labels, preds)
        fig, ax = plt.subplots(figsize=(16, 14))
        disp = ConfusionMatrixDisplay(cm, display_labels=[short_label(c) for c in class_names])
        disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=90)
        ax.set_title("测试集混淆矩阵")
        fig.tight_layout()
        cm_path = out_root / "figures" / "confusion_matrix.png"
        ensure_dir(cm_path.parent)
        fig.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  混淆矩阵已保存: {cm_path}")
    except ImportError:
        print("  未安装 scikit-learn，跳过混淆矩阵与分类报告（不影响准确率结果）。")


def main():
    parser = argparse.ArgumentParser(description="训练手写 ResNet 花卉分类器")
    parser.add_argument("--data-dir", type=str, default="data/flowers")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率；留空时：迁移学习用 0.001，从零训练用 0.01")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--pretrained", action="store_true",
                        help="加载 ImageNet 预训练权重（迁移学习，可选）")
    parser.add_argument("--resume", type=str, default=None,
                        help="从指定 checkpoint 恢复训练（如 outputs/checkpoints/last.pth）")
    parser.add_argument("--init-weights", type=str, default=None,
                        help="从指定 checkpoint 加载模型权重后开始新一轮训练（继续训练/微调）")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"使用设备: {device}")

    root = get_project_root()
    data_dir = (root / args.data_dir).resolve()
    out_root = ensure_dir(root / args.out_dir)

    # 数据加载
    pin_memory = (device.type == "cuda")
    train_loader, val_loader, test_loader = build_loaders(
        data_dir, image_size=args.image_size, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=pin_memory)

    num_classes = len(train_loader.dataset.classes)
    class_names = train_loader.dataset.classes
    print(f"类别数: {num_classes}")
    print(f"样本数: train={len(train_loader.dataset)}, "
          f"val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    # 模型 / 损失 / 优化器 / 调度器
    model = build_model(args.model, num_classes=num_classes, pretrained=args.pretrained)
    model = model.to(device)

    # 可选：从已有 checkpoint 加载权重，开始新一轮训练（常用于继续训练/微调）
    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"从 {args.init_weights} 加载权重，开始新一轮训练（继续训练/微调）")

    # 学习率：迁移学习用较小学习率，避免破坏预训练特征；从零训练用常规学习率
    lr = args.lr if args.lr is not None else (0.001 if args.pretrained else 0.01)
    print(f"学习率: {lr}（{'迁移学习/微调' if args.pretrained else '从零训练'}）")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 混合精度（仅 CUDA）
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    start_epoch, best_acc = 0, 0.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, device, optimizer, scheduler)
        start_epoch = ckpt.get("epoch", 0)
        best_acc = ckpt.get("best_acc", 0.0)
        print(f"从 {args.resume} 恢复训练，start_epoch={start_epoch}, best_acc={best_acc:.4f}")

    # 保存类别映射
    classes_json = out_root / "checkpoints" / "classes.json"
    save_json({"classes": class_names, "model": args.model, "image_size": args.image_size},
              classes_json)

    history = []
    history_csv = out_root / "logs" / "history.csv"
    ensure_dir(history_csv.parent)
    csv_file = open(history_csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    print("\n开始训练...")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device, scaler)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        csv_writer.writerow([epoch + 1, train_loss, train_acc, val_loss, val_acc])
        csv_file.flush()

        print(f"Epoch {epoch + 1}/{args.epochs} | "
              f"train_loss {train_loss:.4f} | train_acc {train_acc * 100:.2f}% | "
              f"val_loss {val_loss:.4f} | val_acc {val_acc * 100:.2f}% | "
              f"lr {lr:.5f} | {elapsed:.1f}s")

        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc

        save_checkpoint(out_root / "checkpoints" / "last.pth", model, optimizer,
                        scheduler, epoch=epoch + 1, best_acc=best_acc,
                        classes=class_names)
        if is_best:
            save_checkpoint(out_root / "checkpoints" / "best.pth", model, optimizer,
                            scheduler, epoch=epoch + 1, best_acc=best_acc,
                            classes=class_names)
            print(f"  --> 保存新的最优模型（val_acc={best_acc * 100:.2f}%）")

    csv_file.close()
    print(f"\n训练完成，最优验证集准确率: {best_acc * 100:.2f}%")

    # 训练曲线
    curves_path = out_root / "figures" / "training_curves.png"
    ensure_dir(curves_path.parent)
    plot_curves(history, curves_path)
    print(f"训练曲线已保存: {curves_path}")

    # 测试集最终评估
    best_path = out_root / "checkpoints" / "best.pth"
    if best_path.exists():
        model = build_model(args.model, num_classes=num_classes)
        load_checkpoint(best_path, model, device)
        model = model.to(device)
        final_test_report(model, test_loader, criterion, device, class_names, out_root)


if __name__ == "__main__":
    main()

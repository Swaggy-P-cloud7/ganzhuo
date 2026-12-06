# 花卉分类（Flower Classification）

基于 **PyTorch 手写 ResNet** 的花卉图片分类项目，使用 **Flowers Recognition** 数据集（5 个类别，约 4300 张图片）。

本项目对应「后端 AI 方向 · 第一阶段」考核任务中的**自主选题完整项目**，覆盖：

- **数据处理与分析**：Python + NumPy + Pandas + Matplotlib（类别统计、尺寸统计、通道统计、示例拼图）
- **手写 ResNet**：从零实现残差块、跳跃连接与维度匹配、组装 ResNet-18/34/50 网络
- **训练与推理**：完整训练流程（损失/优化器/学习率调度/混合精度）、指标评估（混淆矩阵、分类报告）、单图/批量预测

> 数据集共 **5 类花卉**：daisy（雏菊）、dandelion（蒲公英）、rose（玫瑰）、sunflower（向日葵）、tulip（郁金香），本质是**多分类问题**（5 类）。

---

## 目录结构

```
flower-classification/
├── README.md                  # 本文件
├── requirements.txt           # pip 依赖
├── environment.yml            # conda 依赖
├── .gitignore
├── data/
│   ├── README.md              # 数据集下载说明
│   ├── raw/                   # 原始数据（不入库）
│   └── flowers/               # 划分后的 train/val/test（不入库）
├── docs/
│   ├── 说明文档.md             # 验收要求的说明文档（含个人感悟）
│   └── 操作指南.md             # 一步一步操作指南
├── src/
│   ├── prepare_data.py        # 下载并划分数据集
│   ├── analyze_data.py        # NumPy/Pandas/Matplotlib 数据分析
│   ├── dataset.py             # 数据增强与 DataLoader
│   ├── train.py               # 训练脚本
│   ├── predict.py             # 推理脚本
│   ├── utils.py               # 公共工具
│   └── model/
│       └── resnet.py          # 手写 ResNet（残差块/跳跃连接/维度匹配）
├── reports/
│   └── figures/               # 数据分析图（不入库）
└── outputs/                   # 权重、曲线、日志、预测结果（不入库）
```

---

## 环境配置

推荐 Python 3.10+。先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装与你机器匹配的 torch / torchvision：

```bash
# CPU 版
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 或 CUDA 版（示例为 CUDA 11.8，请按官网选择）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

再安装其余依赖：

```bash
pip install -r requirements.txt
```

> 本项目已自带 `.venv` 虚拟环境（torch 2.14.1+cpu 等依赖已装好），可直接使用：
> `.venv\Scripts\python.exe` 代替下面的 `python`。

---

## 快速开始

### 1. 准备数据集

```bash
# 方式一：自动下载（需要 kagglehub，首次约 200MB）
python src/prepare_data.py --download

# 方式二：手动下载后指定目录（详见 data/README.md）
python src/prepare_data.py --source 你的解压目录/flowers
```

脚本会按 `train : val : test = 75 : 15 : 10` 做**按类别分层抽样**，输出到 `data/flowers/`。

### 2. 数据分析

```bash
python src/analyze_data.py --data-dir data/flowers
```

生成 `reports/figures/` 下的类别分布图、示例拼图、尺寸分布图、通道统计图，以及 `reports/data_summary.csv`。

### 3. 训练

```bash
# 默认 ResNet-18，30 epoch，224x224
python src/train.py --data-dir data/flowers --model resnet18 --epochs 30

# 无 GPU / 机器较慢时，可缩小输入与批大小、减少 epoch
python src/train.py --data-dir data/flowers --model resnet18 --epochs 10 --image-size 128 --batch-size 16

# 使用更大的网络
python src/train.py --data-dir data/flowers --model resnet34 --epochs 30

# 迁移学习（可选，加载 ImageNet 预训练权重初始化）
python src/train.py --data-dir data/flowers --model resnet18 --epochs 20 --pretrained
```

训练产物位于 `outputs/`：最优模型 `best.pth`、训练曲线 `training_curves.png`、混淆矩阵 `confusion_matrix.png`、分类报告 `test_report.txt`、每个 epoch 的指标 `logs/history.csv`。

### 4. 推理

```bash
# 单张图片
python src/predict.py --image 图片路径.jpg

# 整个文件夹
python src/predict.py --dir 图片目录 --topk 3
```

单张图片会打印 Top-K 类别与置信度，并保存可视化结果到 `outputs/figures/`。

---

## 核心实现说明

### 手写 ResNet（`src/model/resnet.py`）

- `BasicBlock`：ResNet-18/34 的基础残差块，`conv3x3 -> BN -> ReLU -> conv3x3 -> BN`，再与跳跃连接相加。
- `Bottleneck`：ResNet-50 的瓶颈残差块（1x1 降维 → 3x3 → 1x1 升维）。
- **跳跃连接与维度匹配**：当 `stride != 1` 或通道数变化时，用 `1x1 卷积 + BN` 的 `downsample` 把恒等映射投影到相同形状后再相加，这是 ResNet 的关键。
- `ResNet` 主干：`conv1(7x7,s2) -> BN -> ReLU -> MaxPool -> layer1~4 -> AvgPool -> FC`，层数由 `[2,2,2,2]`（18）/ `[3,4,6,3]`（34/50）控制。
- 工厂函数 `resnet18 / resnet34 / resnet50` 按需构建，`build_model` 支持可选迁移学习初始化。

### 训练要点（`src/train.py`）

- 数据增强：随机裁剪、水平翻转、旋转、颜色抖动，归一化用 ImageNet 均值/方差。
- 优化：SGD（动量 0.9，权重衰减 1e-4）+ CosineAnnealingLR。
- 自动检测设备（CUDA → MPS → CPU），CUDA 下自动启用混合精度（AMP）。
- 验证集选最优模型；测试集输出混淆矩阵 + 分类报告。

---

## 常见问题

- **DataLoader 在 Windows 上卡住**：把 `--num-workers 0` 加上即可。
- **显存不足（OOM）**：减小 `--batch-size` 或 `--image-size`。
- **下载数据集失败**：手动下载后使用 `--source` 指定目录（见 `data/README.md`）。
- **想更换类别数量/数据集**：只需保持 `data/flowers/{train,val,test}/{类别}/` 结构，类别数自动读取，无需改代码。

---

## 参考

- Flowers Recognition 数据集：[Kaggle - Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- ResNet 论文：*Deep Residual Learning for Image Recognition* (He et al., 2015)
- 参考项目方向：flower-classification（仅供思路参考，本项目为自主实现）

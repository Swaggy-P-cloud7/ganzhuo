# 数据集准备说明

本项目使用 **Flowers Recognition** 花卉识别数据集（5 类，约 4300 张图片）：

| 类别 | 含义 |
|---|---|
| daisy | 雏菊 |
| dandelion | 蒲公英 |
| rose | 玫瑰 |
| sunflower | 向日葵 |
| tulip | 郁金香 |

## 方式一：自动下载（推荐）

```bash
python src/prepare_data.py --download
```

脚本使用 `kagglehub` 下载 [alxmamaev/flowers-recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)（首次约 200MB），并自动划分 `train/val/test`。

## 方式二：手动下载

1. 到 Kaggle 下载 Flowers Recognition 数据集：https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
   （或其它任意"按类别分文件夹"的花卉数据集）。
2. 解压后，找到**类别文件夹所在的目录**，例如解压后结构为 `flowers/daisy/...`、`flowers/rose/...`，
   那么 `--source` 就填 `flowers` 这一层。
3. 执行：

```bash
python src/prepare_data.py --source 你的解压目录/flowers
```

## 划分结果

脚本会输出到 `data/flowers/`，结构如下：

```
data/flowers/
├── train/            # 75%（每类）
│   ├── daisy/
│   ├── dandelion/
│   ├── rose/
│   ├── sunflower/
│   └── tulip/
├── val/              # 15%
└── test/             # 10%
```

划分是**按类别分层抽样**的，保证每个类别在三个集合中都按比例出现；随机种子固定（`--seed 42`），结果可复现。

> 注意：复制数千张图片可能需要一两分钟；如需更快可用 `--move`（移动源文件，会清空源目录）。

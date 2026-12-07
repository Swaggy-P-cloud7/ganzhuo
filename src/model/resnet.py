"""手写 ResNet（不调用 torchvision 的现成模型结构）。

本文件从零实现 ResNet 的核心组件，重点理解：
  1. 残差块（BasicBlock / Bottleneck）——两层/三层卷积 + 跳跃连接；
  2. 跳跃连接（skip connection）与维度匹配——当 stride != 1 或通道数变化时，
     用 1x1 卷积 + BN 的 `downsample` 把恒等映射投影到相同形状后再相加；
  3. 组装完整网络——conv1 -> BN -> ReLU -> MaxPool -> layer1..4 -> AvgPool -> FC。

可选：加载 torchvision 的 ImageNet 预训练权重做迁移学习（仅复用权重，
网络结构仍是本文件手写的），不改变"手写 ResNet"这一要求。
"""

from typing import List, Optional, Type, Union

import os
from pathlib import Path

import torch
import torch.nn as nn

# torch 预训练权重的缓存目录放到项目内部，避免用户目录 .cache 无写权限导致下载失败
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[2] / ".torch-cache"))


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """3x3 卷积，padding=1 保证 stride=1 时空间尺寸不变。"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 卷积，用于通道变换或维度匹配（downsample）。"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """ResNet-18/34 的基础残差块。

    结构：conv3x3 -> BN -> ReLU -> conv3x3 -> BN，再与 shortcut 相加 -> ReLU。
    expansion = 1：输出通道与输入 planes 相同。
    """
    expansion: int = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 维度不匹配时，用 1x1 卷积把 identity 投影到与 out 相同形状
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity          # 跳跃连接：残差 + 恒等映射
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    """ResNet-50/101/152 的瓶颈残差块（1x1 降维 -> 3x3 -> 1x1 升维）。"""
    expansion: int = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        width = planes  # 瓶颈中间通道
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """ResNet 主干网络。"""

    def __init__(self, block: Type[Union[BasicBlock, Bottleneck]],
                 layers: List[int], num_classes: int = 1000,
                 zero_init_residual: bool = False) -> None:
        super().__init__()
        self.inplanes = 64

        # 第一层：大卷积快速下采样（224 -> 112 -> 56）
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四个残差层，通道数逐层翻倍、空间逐层减半
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights(zero_init_residual)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """构造一个残差层：blocks 个 block，其中第一个 block 承担下采样/通道变换。"""
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            # 输入输出形状不一致时，需要 downsample 让 identity 能相加
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers: List[nn.Module] = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _init_weights(self, zero_init_residual: bool) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            # 把残差分支最后 BN 的权重置 0，训练初期更稳定
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18(num_classes: int = 1000) -> ResNet:
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def resnet34(num_classes: int = 1000) -> ResNet:
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)


def resnet50(num_classes: int = 1000) -> ResNet:
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes)


_MODEL_FACTORY = {
    "resnet18": resnet18,
    "resnet34": resnet34,
    "resnet50": resnet50,
}


def build_model(name: str = "resnet18", num_classes: int = 5,
                pretrained: bool = False) -> nn.Module:
    """按名称构建手写 ResNet。

    参数:
        name: resnet18 / resnet34 / resnet50
        num_classes: 分类类别数（花卉识别数据集为 5）
        pretrained: 是否加载 ImageNet 预训练权重（迁移学习，可选）。
                    网络结构仍为手写实现，仅复用权重做初始化。
    """
    if name not in _MODEL_FACTORY:
        raise ValueError(f"不支持的模型 {name!r}，可选: {sorted(_MODEL_FACTORY)}")

    model = _MODEL_FACTORY[name](num_classes=num_classes)

    if pretrained:
        try:
            from torchvision.models import resnet18 as tv18, resnet34 as tv34, resnet50 as tv50
            _tv = {"resnet18": tv18, "resnet34": tv34, "resnet50": tv50}[name]
            state_dict = _tv(weights="IMAGENET1K_V1").state_dict()
            # 最后一层 fc 维度不同（1000 -> num_classes），其余层严格同名可加载
            state_dict.pop("fc.weight", None)
            state_dict.pop("fc.bias", None)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"[build_model] 已加载 ImageNet 预训练权重，忽略 fc 层。")
            print(f"[build_model] missing keys: {missing}")
            print(f"[build_model] unexpected keys: {unexpected}")
        except Exception as e:  # 网络受限等情况下优雅降级
            print(f"[build_model] 加载预训练权重失败，改为从零训练：{e}")

    return model

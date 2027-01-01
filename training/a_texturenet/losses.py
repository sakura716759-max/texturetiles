"""纹理损失：用预训练 VGG16 的 Gram 矩阵比较“纹理统计特征”。

关键点
------
1. VGG16 的权重固定，不参与训练。
2. 对生成图和参考图分别取 relu1_2 / relu2_2 / relu3_3 / relu4_3 四层特征。
3. 每个特征图计算 Gram 矩阵，衡量“哪些特征会一起出现”。
4. 用四个 Gram 矩阵的均方误差作为纹理损失，反向传播只更新生成器。

Gram 矩阵的归一化方式：先除以 C*H*W，再对矩阵元素求均方误差，
最后乘以 LOSS_SCALE，让数值适合观察和训练。
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


# VGG16 features 中的层索引：
# 3  = relu1_2, 8 = relu2_2, 15 = relu3_3, 22 = relu4_3
DEFAULT_LAYER_INDICES = (3, 8, 15, 22)
DEFAULT_LAYER_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
LOSS_SCALE = 1e4


class VGG16FeatureExtractor(nn.Module):
    """固定参数的 VGG16 前四段特征提取器。"""

    def __init__(
        self,
        layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
    ) -> None:
        """检查目标层索引，加载并冻结 VGG16 前四段，注册输入标准化参数。"""
        super().__init__()
        self.layer_indices = tuple(layer_indices)
        if not self.layer_indices:
            raise ValueError("layer_indices 不能为空")
        if max(self.layer_indices) >= 23:
            raise ValueError("当前实现只保留 VGG16 的 features[:23]")

        try:
            from torchvision.models import VGG16_Weights, vgg16
        except ImportError as exc:  # pragma: no cover
            raise ImportError("需要安装 torchvision 才能加载预训练 VGG16") from exc

        try:
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        except Exception as exc:
            raise RuntimeError(
                "无法加载预训练 VGG16 权重。请确认已安装 torchvision，"
                "并且首次运行能联网下载（约 528 MB）；"
                "离线时可提前把 vgg16-397923af.pth 放到 "
                "~/.cache/torch/hub/checkpoints/ 后重试。"
            ) from exc

        self.features = nn.Sequential(*list(vgg.features.children())[:23]).eval()
        for param in self.features.parameters():
            param.requires_grad_(False)

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.eval()

    def train(self, mode: bool = True) -> "VGG16FeatureExtractor":
        """即使外层模型切换到训练模式，也让特征提取器保持评估状态。"""
        # 防止训练脚本误把特征提取器切到 train 模式
        return super().train(False)

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        """把 [-1, 1] 的 RGB 图转换为 ImageNet 归一化输入。"""
        image = (image.clamp(-1.0, 1.0) + 1.0) * 0.5
        return (image - self.mean) / self.std

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """将图像标准化后逐层传播，按网络顺序收集指定层的特征图。"""
        x = self.normalize(image)
        outputs: list[torch.Tensor] = []
        last_index = max(self.layer_indices)
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.layer_indices:
                outputs.append(x)
            if index == last_index:
                break
        return outputs


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    """计算每个样本的 Gram 矩阵，形状 (B, C, C)。

    G = F F^T / (C * H * W)
    """
    batch, channels, height, width = features.shape
    flat = features.reshape(batch, channels, height * width)
    gram = torch.bmm(flat, flat.transpose(1, 2))
    return gram / (channels * height * width)


class GramTextureLoss(nn.Module):
    """把生成图与参考图的 VGG 多层 Gram 统计差异作为损失。"""

    def __init__(
        self,
        layer_weights: Sequence[float] = DEFAULT_LAYER_WEIGHTS,
        loss_scale: float = LOSS_SCALE,
        layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
    ) -> None:
        """配置固定特征提取器、各层权重和整体损失缩放系数。"""
        super().__init__()
        self.extractor = VGG16FeatureExtractor(layer_indices)
        self.layer_weights = tuple(float(w) for w in layer_weights)
        if len(self.layer_weights) != len(self.extractor.layer_indices):
            raise ValueError("layer_weights 的数量必须和 VGG 层数一致")
        self.loss_scale = float(loss_scale)

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """加权汇总生成图与目标图各层的 Gram 误差。

        generated 的形状为 (B, 3, H, W)，target 可用 (1, 3, H, W) 或 (B, 3, H, W)。
        """
        generated_features = self.extractor(generated)
        with torch.no_grad():
            target_features = self.extractor(target)

        total = generated.new_zeros(())
        for index, (gen_feat, target_feat, weight) in enumerate(
            zip(generated_features, target_features, self.layer_weights)
        ):
            if weight == 0:
                continue
            gen_gram = gram_matrix(gen_feat)
            with torch.no_grad():
                target_gram = gram_matrix(target_feat)
                # 一张参考裁剪可以对应一个 batch 的多个生成样本
                if target_gram.shape[0] == 1 and gen_gram.shape[0] > 1:
                    target_gram = target_gram.expand(gen_gram.shape[0], -1, -1)
            if target_gram.shape[0] != gen_gram.shape[0]:
                raise ValueError(
                    f"第 {index} 层 batch 数不匹配："
                    f"generated={gen_gram.shape[0]}, target={target_gram.shape[0]}"
                )
            layer_loss = F.mse_loss(gen_gram, target_gram)
            total = total + weight * layer_loss

        return total * self.loss_scale

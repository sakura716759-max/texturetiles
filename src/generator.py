"""生成器和噪声采样。训练和 CPU 推理使用完全相同的网络定义。"""
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from .config import IMAGE_SIZE, MODES

VERSION = "gravel-v1"
SCALES = (32, 64, IMAGE_SIZE)
NOISE_CHANNELS = 8


def sample_noise(rng, batch=1, device="cpu"):
    return [torch.randn(batch, NOISE_CHANNELS, n, n, generator=rng, device=device)
            for n in SCALES]


def seed_noise(seed):
    return sample_noise(torch.Generator().manual_seed(seed))


def to_image(tensor):
    array = (tensor[0].detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
    return Image.fromarray(array.cpu().numpy())


class Generator(nn.Module):
    """三尺度卷积网络。对所有 3×3 卷积统一切换边界条件。"""

    def __init__(self, mode, grayscale=True):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"不支持的卷积填充方式 {mode}")
        self.blocks = nn.ModuleList()
        prev = 0
        for width in (32, 32, 24):
            layers = []
            for channels in (prev + NOISE_CHANNELS, width, width):
                layers.extend([
                    nn.Conv2d(channels, width, 3, padding=1, padding_mode=mode, bias=False),
                    nn.InstanceNorm2d(width, affine=True),
                    nn.LeakyReLU(0.2),
                ])
            self.blocks.append(nn.Sequential(*layers))
            prev = width
        self.head = nn.Conv2d(prev, 1 if grayscale else 3, 1)

    def forward(self, noise):
        x = self.blocks[0](noise[0])
        for block, z in zip(self.blocks[1:], noise[1:], strict=True):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, z], dim=1))
        # 参考照片若为灰度，三个通道共享亮度，避免训练引入伪色。
        return torch.sigmoid(self.head(x)).expand(-1, 3, -1, -1)

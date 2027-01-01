"""生成器和噪声采样。训练与推理共用网络定义。"""
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from .config import IMAGE_SIZE, MODES

VERSION = "gravel-v1"
SCALES = (32, 64, IMAGE_SIZE)
NOISE_CHANNELS = 8


def inference_device():
    """模型加载时选择设备。没有可用的 NVIDIA 显卡时保持 CPU 兼容。"""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # 不同尺寸的卷积可能选择不同的 TF32 算法。用 FP32 保持周期扩边与整图卷积一致。
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def sample_noise(rng, batch=1, device="cpu"):
    """为每个尺度独立采样一批八通道高斯噪声，供生成器逐级融合。"""
    return [torch.randn(batch, NOISE_CHANNELS, n, n, generator=rng, device=device)
            for n in SCALES]


def seed_noise(seed):
    """用独立的 CPU 随机数生成器按种子重建一组噪声，供推理和训练快照复用。"""
    return sample_noise(torch.Generator().manual_seed(seed))


def to_image(tensor):
    """取批次中的第一张图，限制到 [0, 1] 后量化为 8 位 PIL 图像。"""
    array = (tensor[0].detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
    return Image.fromarray(array.cpu().numpy())


class Generator(nn.Module):
    """三尺度卷积网络。对所有 3×3 卷积统一切换边界条件。"""

    def __init__(self, mode, grayscale=True):
        """构建三个尺度的卷积块，统一设置边界填充方式，并按材质选择灰度或彩色输出。"""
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
        """从最小尺度开始，每次上采样后拼接新噪声，最后输出三通道贴图。灰度材质共享亮度。"""
        x = self.blocks[0](noise[0])
        for block, z in zip(self.blocks[1:], noise[1:], strict=True):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, z], dim=1))
        # 参考照片若为灰度，三个通道共享亮度，避免训练引入伪色。
        return torch.sigmoid(self.head(x)).expand(-1, 3, -1, -1)

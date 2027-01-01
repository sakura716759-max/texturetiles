"""小型纹理生成器：把一组随机噪声变成 128x128 RGB 纹理。

网络结构（默认配置）：
    16x16x6 噪声
      -> Conv(3x3) + ReLU
      -> 2 倍上采样 + 拼接 32x32x4 新噪声 -> 两层 Conv(3x3) + ReLU
      -> 2 倍上采样 + 拼接 64x64x4 新噪声 -> 两层 Conv(3x3) + ReLU
      -> 2 倍上采样 + 拼接 128x128x4 新噪声 -> 两层 Conv(3x3) + ReLU
      -> Conv(3x3) -> tanh -> 128x128 RGB

每个卷积层的 padding_mode 可选：
- "zeros"    ：普通零填充（成员 A 的基础版本）
- "circular" ：循环填充（成员 B 改进版本，同一份代码通过参数切换）

注意：inference 时不需要参考照片，参考照片只在训练阶段参与纹理损失计算。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


PADDING_MODES = ("zeros", "circular")
DEFAULT_NOISE_CHANNELS = (6, 4, 4, 4)
DEFAULT_OUTPUT_SIZE = 128


@dataclass(frozen=True)
class GeneratorConfig:
    """生成器配置。会完整保存在权重文件中，加载时无需手动填参数。"""

    noise_channels: tuple[int, ...] = DEFAULT_NOISE_CHANNELS
    base_size: int = 16
    hidden_channels: int = 32
    padding_mode: str = "zeros"
    output_size: int = DEFAULT_OUTPUT_SIZE

    def __post_init__(self) -> None:
        """在创建配置时检查图像尺寸、通道和填充模式是否满足网络约束。"""
        # 兼容从 JSON / 列表恢复配置的情况
        channels = tuple(int(c) for c in self.noise_channels)
        object.__setattr__(self, "noise_channels", channels)

        if self.padding_mode not in PADDING_MODES:
            raise ValueError(
                f"padding_mode 只能是 {PADDING_MODES}，收到 {self.padding_mode!r}"
            )
        if len(channels) < 2:
            raise ValueError("noise_channels 至少需要包含基础噪声层和一个上采样层")
        if any(c <= 0 for c in channels):
            raise ValueError("noise_channels 中的每个通道数都必须为正整数")
        expected = self.base_size * (2 ** (len(channels) - 1))
        if expected != self.output_size:
            raise ValueError(
                f"噪声配置产生 {expected}px 输出，但 output_size={self.output_size}"
            )
        if self.output_size % 16 != 0:
            raise ValueError("output_size 必须是 16 的倍数，才能送入 VGG16")
        if self.base_size < 1:
            raise ValueError("base_size 必须为正整数")

    def to_dict(self) -> dict:
        """把生成器配置转成可随权重保存的字典，供加载时还原网络。"""
        return asdict(self)


class _UpBlock(nn.Module):
    """上采样后拼接新噪声，再做两次 3x3 卷积。"""

    def __init__(
        self,
        in_channels: int,
        noise_channels: int,
        out_channels: int,
        padding_mode: str,
    ) -> None:
        """配置上采样块的卷积层，使其能接收上一层特征和当前尺度噪声。"""
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels + noise_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """上采样已有特征，与同尺寸噪声拼接，再卷积生成更高分辨率的特征。"""
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = torch.cat([x, noise], dim=1)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class TextureGenerator(nn.Module):
    """由随机噪声生成固定尺寸 RGB 纹理的小型卷积网络。"""

    def __init__(self, config: GeneratorConfig) -> None:
        """按配置搭建初始卷积、多级上采样块和 RGB 输出层并初始化参数。"""
        super().__init__()
        self.config = config
        channels = config.noise_channels
        hidden = config.hidden_channels
        mode = config.padding_mode

        self.input_conv = nn.Conv2d(
            channels[0],
            hidden,
            kernel_size=3,
            padding=1,
            padding_mode=mode,
        )
        self.input_act = nn.ReLU(inplace=True)
        self.up_blocks = nn.ModuleList(
            [
                _UpBlock(hidden, noise_ch, hidden, mode)
                for noise_ch in channels[1:]
            ]
        )
        self.to_rgb = nn.Conv2d(
            hidden,
            3,
            kernel_size=3,
            padding=1,
            padding_mode=mode,
        )

        # 让初始输出接近中性灰，避免一开始就落在 tanh 饱和区。
        # 这只影响训练起点，不改变网络结构。
        self._init_weights()

    def _init_weights(self) -> None:
        """给卷积层设置 Kaiming 初值，单独用较小的正态分布初始化输出层。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.to_rgb.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.to_rgb.bias)

    def forward(self, noises: Sequence[torch.Tensor]) -> torch.Tensor:
        """核对噪声尺度数量并逐级合成纹理，用 tanh 把 RGB 输出限制在 [-1, 1]。"""
        if len(noises) != len(self.config.noise_channels):
            raise ValueError(
                f"需要 {len(self.config.noise_channels)} 个尺度的噪声，"
                f"实际收到 {len(noises)} 个"
            )

        x = self.input_act(self.input_conv(noises[0]))
        for block, noise in zip(self.up_blocks, noises[1:]):
            x = block(x, noise)
        return torch.tanh(self.to_rgb(x))


def resolve_device(device: str = "cpu") -> torch.device:
    """支持直接传 cpu/cuda，也支持 auto。"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def sample_noise(
    batch_size: int,
    config: GeneratorConfig,
    *,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """生成一组多尺度随机噪声。

    参数
    ----
    batch_size : 生成几张图
    config     : GeneratorConfig
    seed       : 给定时可复现；函数内部使用独立的 CPU 随机数生成器
    generator  : 训练时可传入/复用 torch.Generator；与 seed 二选一
    device     : 最终张量所在设备

    返回
    ----
    list[Tensor]，形状依次为 (B, C_i, S_i, S_i)，S_i = base_size * 2**i。
    """
    if seed is not None and generator is not None:
        raise ValueError("seed 与 generator 只能二选一")

    target_device = torch.device(device)
    if seed is not None:
        if not isinstance(seed, int):
            raise TypeError("seed 必须是非负整数")
        if seed < 0:
            raise ValueError("seed 必须是非负整数")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

    # 有 generator 时，张量先在 generator 所在设备创建，再搬到目标设备。
    # 训练中不传 generator，直接在目标设备上采样（CPU 训练也很快）。
    if generator is not None:
        source_device = generator.device
    else:
        source_device = target_device

    noises: list[torch.Tensor] = []
    for index, channels in enumerate(config.noise_channels):
        size = config.base_size * (2**index)
        noise = torch.randn(
            (batch_size, channels, size, size),
            generator=generator,
            device=source_device,
            dtype=torch.float32,
        )
        noises.append(noise.to(target_device))
    return noises

"""碎石与草地的 4 倍超分辨率。周期扩边覆盖整个网络的感受野。"""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .config import MATERIALS, MODEL_DIR
from .generator import to_image
from .hashing import sha256_file

SCALE = 4


def sr_version(material):
    return f"{material}-sr4-v1"


def sr_checkpoint(material):
    if material not in MATERIALS or MATERIALS[material]["status"] != "ready":
        raise ValueError("不支持的高清材质")
    return MODEL_DIR / f"{material}_sr4.pt"


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(48, 48, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.2 * self.body(x)


class TextureSR(nn.Module):
    """输入灰度或 RGB 贴图和单通道噪声，预测相对于双线性基底的残差。"""
    def __init__(self, channels=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, 48, 3, padding=1), nn.LeakyReLU(0.2),
            *(ResidualBlock() for _ in range(4)),
            nn.Conv2d(48, 128, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 96, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            nn.Conv2d(25, 24, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(24, 16, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, channels, 3, padding=1),
        )

    def forward(self, low, noise):
        features = self.body((low - 0.5) * 6)
        residual = self.head(torch.cat([features, noise], dim=1))
        return F.interpolate(low, scale_factor=SCALE, mode="bilinear", align_corners=False) + residual / 6

    def periodic(self, low, noise):
        # 低分辨率卷积半径 10，后续各层折算到低分辨率后再留 2 像素。
        border = 12
        trim = border * SCALE
        high = self(F.pad(low, [border] * 4, mode="circular"),
                    F.pad(noise, [trim] * 4, mode="circular"))
        return high[..., trim:-trim, trim:-trim]


def reference_hash(material):
    return sha256_file(MATERIALS[material]["reference"])


@lru_cache(maxsize=2)
def load_sr(material="gravel"):
    data = torch.load(sr_checkpoint(material), map_location="cpu", weights_only=True)
    if data["version"] != sr_version(material) or data["reference_sha256"] != reference_hash(material):
        raise ValueError("高清权重版本或参考照片不匹配")
    model = TextureSR(channels=MATERIALS[material]["channels"])
    model.load_state_dict(data["state_dict"])
    return model.eval()


@torch.inference_mode()
def enhance(image, seed, material="gravel"):
    import numpy as np

    low = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float()[None] / 255
    low = low[:, :MATERIALS[material]["channels"]].contiguous()
    noise = torch.randn(1, 1, image.height * SCALE, image.width * SCALE,
                        generator=torch.Generator().manual_seed(seed))
    high = load_sr(material).periodic(low, noise)
    return to_image(high.expand(-1, 3, -1, -1))

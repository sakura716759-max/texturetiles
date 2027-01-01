"""碎石与草地的 4 倍超分辨率。周期扩边覆盖整个网络的感受野。"""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .config import MATERIALS, MODEL_DIR
from .generator import inference_device, to_image
from .hashing import sha256_file

SCALE = 4


def sr_version(material):
    """根据材质生成四倍超分模型的版本标识，供保存和加载时核对。"""
    return f"{material}-sr4-v1"


def sr_checkpoint(material):
    """校验材质可用性并定位对应的超分权重文件。"""
    if material not in MATERIALS or MATERIALS[material]["status"] != "ready":
        raise ValueError("不支持的高清材质")
    return MODEL_DIR / f"{material}_sr4.pt"


class ResidualBlock(nn.Module):
    def __init__(self):
        """构建保持 48 个通道和空间尺寸不变的两层残差分支。"""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(48, 48, 3, padding=1),
        )

    def forward(self, x):
        """把卷积学到的修正量缩放到五分之一后加回输入，保留原特征。"""
        return x + 0.2 * self.body(x)


class TextureSR(nn.Module):
    """输入灰度或 RGB 贴图和单通道噪声，预测相对于双线性基底的残差。"""
    def __init__(self, channels=1):
        """组合残差块、两次像素重排和融合噪声的输出层，构建四倍超分网络。"""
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
        """将高清特征与噪声合并，预测细节残差并叠加到双线性放大的底图上。"""
        features = self.body((low - 0.5) * 6)
        residual = self.head(torch.cat([features, noise], dim=1))
        return F.interpolate(low, scale_factor=SCALE, mode="bilinear", align_corners=False) + residual / 6

    def periodic(self, low, noise):
        """对低清图和高清噪声同步循环扩边，推理后裁去外圈，使相邻贴图共享边界上下文。"""
        # 低分辨率卷积半径 10，后续各层折算到低分辨率后再留 2 像素。
        border = 12
        trim = border * SCALE
        high = self(F.pad(low, [border] * 4, mode="circular"),
                    F.pad(noise, [trim] * 4, mode="circular"))
        return high[..., trim:-trim, trim:-trim]


def reference_hash(material):
    """计算原始参考照片的文件摘要，检查高清模型的训练来源。"""
    return sha256_file(MATERIALS[material]["reference"])


@lru_cache(maxsize=2)
def load_sr(material="gravel"):
    """校验权重版本与参考照片摘要，在 CPU 上构建并缓存对应材质的推理模型。"""
    data = torch.load(sr_checkpoint(material), map_location="cpu", weights_only=True)
    if data["version"] != sr_version(material) or data["reference_sha256"] != reference_hash(material):
        raise ValueError("高清权重版本或参考照片不匹配")
    model = TextureSR(channels=MATERIALS[material]["channels"])
    model.load_state_dict(data["state_dict"])
    return model.eval().to(inference_device())


@torch.inference_mode()
def enhance(image, seed, material="gravel"):
    """把输入贴图和种子噪声送入周期扩边的超分模型，返回四倍尺寸的 RGB 图像。"""
    import numpy as np

    low = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float()[None] / 255
    low = low[:, :MATERIALS[material]["channels"]].contiguous()
    noise = torch.randn(1, 1, image.height * SCALE, image.width * SCALE,
                        generator=torch.Generator().manual_seed(seed))
    model = load_sr(material)
    device = next(model.parameters()).device
    high = model.periodic(low.to(device), noise.to(device))
    return to_image(high.expand(-1, 3, -1, -1))

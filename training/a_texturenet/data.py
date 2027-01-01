"""参考纹理读取与随机裁剪。

训练不需要“输入噪声 -> 标准答案”的配对数据，只需要一张参考照片。
每一步从参考照片随机裁一个 128x128 小块，作为 VGG Gram 统计的目标。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch


class TextureCropSampler:
    """从一张参考纹理中随机裁剪小图，并可选做水平/垂直翻转。"""

    def __init__(
        self,
        image_path: str | Path,
        crop_size: int = 128,
        *,
        seed: int = 0,
        allow_flips: bool = True,
    ) -> None:
        """载入参考照片并设置裁剪尺寸、翻转选项和随机采样状态。"""
        self.image_path = Path(image_path)
        if not self.image_path.exists():
            raise FileNotFoundError(f"找不到参考图片：{self.image_path}")

        with Image.open(self.image_path) as img:
            self.image = np.asarray(img.convert("RGB"), dtype=np.float32)

        height, width = self.image.shape[:2]
        if min(height, width) < crop_size:
            raise ValueError(
                f"参考图尺寸为 {width}x{height}，小于裁剪尺寸 {crop_size}x{crop_size}。"
                "请换一张至少 128×128 的参考图；当前仓库的 "
                "data/reference/gravel_reference.jpg 为 512×512。"
            )

        self.crop_size = int(crop_size)
        self.allow_flips = bool(allow_flips)
        self.rng = np.random.default_rng(seed)

    def sample_tensor(self) -> torch.Tensor:
        """返回 (3, crop, crop) 的 float32 张量，范围 [-1, 1]。"""
        height, width = self.image.shape[:2]
        y = int(self.rng.integers(0, height - self.crop_size + 1))
        x = int(self.rng.integers(0, width - self.crop_size + 1))
        patch = self.image[y : y + self.crop_size, x : x + self.crop_size]

        if self.allow_flips:
            if bool(self.rng.integers(0, 2)):
                patch = patch[:, ::-1]
            if bool(self.rng.integers(0, 2)):
                patch = patch[::-1]

        # 必须先 copy，避免只读视图触发 PyTorch 警告
        patch = np.ascontiguousarray(patch)
        tensor = torch.from_numpy(patch.copy()).permute(2, 0, 1) / 127.5 - 1.0
        return tensor.float()

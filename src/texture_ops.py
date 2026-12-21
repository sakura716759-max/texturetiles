"""平铺、接缝检查与导出等与模型无关的图像操作。"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import IMAGE_SIZE


def as_rgb_image(image: Image.Image) -> Image.Image:
    """统一转成 RGB，保证导出文件是三通道 PNG。"""
    return image.convert("RGB")


def tile_texture(image: Image.Image, rows: int = 3, cols: int = 3) -> Image.Image:
    """把单张贴图按 rows x cols 重复铺设，返回一张预览图。"""
    if rows < 1 or cols < 1:
        raise ValueError("rows 和 cols 必须为正整数")
    rgb = as_rgb_image(image)
    width, height = rgb.size
    canvas = Image.new("RGB", (width * cols, height * rows))
    for row in range(rows):
        for col in range(cols):
            canvas.paste(rgb, (col * width, row * height))
    return canvas


def rotate_half(image: Image.Image) -> Image.Image:
    """循环平移半张图，把原来位于外边缘的接缝移到画面正中央。

    使用 np.roll 做真正的循环平移：移出右边界的像素会从左边重新进入，
    不会引入新的黑边或插值。
    """
    array = np.asarray(as_rgb_image(image))
    shifted = np.roll(array, shift=(array.shape[0] // 2, array.shape[1] // 2), axis=(0, 1))
    return Image.fromarray(shifted, mode="RGB")


def save_png(image: Image.Image, path, *, optimize: bool = True) -> None:
    """按原始分辨率保存 PNG，不做有损压缩或缩放。"""
    from pathlib import Path

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    as_rgb_image(image).save(output, format="PNG", optimize=optimize, compress_level=1)


def export_name(material: str, seed: int, mode: str, size: int = IMAGE_SIZE) -> str:
    """生成可追溯的文件名，便于答辩时一一对应随机种子与模型版本。"""
    suffix = "" if size == IMAGE_SIZE else f"_sr{size}"
    return f"texture_{material}_{mode}_seed{seed}{suffix}.png"

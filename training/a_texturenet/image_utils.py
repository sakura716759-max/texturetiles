"""图像转换、平铺拼图和带标题的图片网格。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """把 [-1, 1] 的 (3,H,W) 或 (1,3,H,W) 张量转成 RGB PIL 图片。"""
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError("tensor_to_pil 一次只接收一张图")
        tensor = tensor[0]
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(f"需要 (3,H,W)，收到 {tuple(tensor.shape)}")
    array = tensor.detach().to("cpu").float().clamp(-1.0, 1.0)
    array = ((array + 1.0) * 127.5).round().to(torch.uint8)
    array = array.permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """把 RGB PIL 图片转成 [-1, 1] 的 (3,H,W) float32 张量。"""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(array.copy()).permute(2, 0, 1) / 127.5 - 1.0


def tile_image(image: Image.Image, repeats: int = 3) -> Image.Image:
    """把一张图横向、纵向各重复 repeats 次，用于观察平铺接缝。"""
    if repeats < 1:
        raise ValueError("repeats 必须 >= 1")
    width, height = image.size
    canvas = Image.new("RGB", (width * repeats, height * repeats))
    for row in range(repeats):
        for col in range(repeats):
            canvas.paste(image, (col * width, row * height))
    return canvas


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    """依次尝试可用的标注字体，均不可用时返回默认字体。"""
    # 图片来源里的标签用英文，避免不同系统缺中文字体。
    for font_name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_image_grid(
    images: Sequence[Image.Image],
    path: str | Path,
    *,
    labels: Sequence[str] | None = None,
    columns: int = 4,
    scale: int = 1,
    margin: int = 10,
    label_height: int = 24,
    title: str | None = None,
) -> Path:
    """把多张图片排成网格保存，可带每张图的标签和总标题。

    scale=1 时保持每张图原始像素尺寸；scale=2 只用于报告预览放大。
    """
    if not images:
        raise ValueError("images 不能为空")
    if columns < 1:
        raise ValueError("columns 必须 >= 1")
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels 数量必须和 images 数量一致")
    if scale < 1:
        raise ValueError("scale 必须 >= 1")

    prepared: list[Image.Image] = []
    for image in images:
        if scale != 1:
            image = image.resize(
                (image.width * scale, image.height * scale),
                Image.Resampling.LANCZOS,
            )
        prepared.append(image.convert("RGB"))

    cell_width = max(image.width for image in prepared)
    cell_height = max(image.height for image in prepared)
    rows = (len(prepared) + columns - 1) // columns

    title_height = 34 if title else 0
    top = margin + title_height
    width = columns * cell_width + (columns + 1) * margin
    height = (
        top
        + rows * (cell_height + label_height)
        + (rows + 1) * margin
        - label_height
    )

    canvas = Image.new("RGB", (width, height), (246, 246, 246))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(18)
    label_font = _load_font(14)

    if title:
        draw.text((margin, margin // 2 + 2), title, fill=(24, 24, 24), font=title_font)

    for index, image in enumerate(prepared):
        row, col = divmod(index, columns)
        x = margin + col * (cell_width + margin)
        y = top + row * (cell_height + label_height + margin)
        canvas.paste(image, (x, y))

        if labels is not None:
            text = labels[index]
            # 让标签大致居中；不同字体宽度不同，简单测量即可
            text_width = draw.textbbox((0, 0), text, font=label_font)[2]
            text_x = x + max(0, (cell_width - text_width) // 2)
            draw.text(
                (text_x, y + cell_height + 4),
                text,
                fill=(45, 45, 45),
                font=label_font,
            )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path

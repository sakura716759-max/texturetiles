"""交付前自检：权重能否加载、同种子是否稳定、不同种子是否变化。

运行：
    python -m training.a_texturenet.verify
    python -m training.a_texturenet.verify --modes zeros circular
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import ImageChops

from .image_utils import tile_image
from .inference import generate_texture, weights_path_for
from .model import PADDING_MODES


def parse_args() -> argparse.Namespace:
    """读取待检模型参数和验证所用的推理设置。"""
    parser = argparse.ArgumentParser(description="成员 A 模型交付自检")
    parser.add_argument("--material", type=str, default="gravel")
    parser.add_argument(
        "--modes",
        choices=PADDING_MODES,
        nargs="+",
        default=list(PADDING_MODES),
        help="要检查的模型版本",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _assert(condition: bool, message: str) -> None:
    """条件不成立时中止自检，并指出未满足的要求。"""
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def main() -> None:
    """检查权重加载、输出规格、同种子复现性和不同种子的生成差异。"""
    args = parse_args()
    checked = 0

    for mode in args.modes:
        checkpoint = weights_path_for(args.material, mode)
        if not checkpoint.exists():
            print(f"[跳过] 权重不存在：{checkpoint}")
            continue

        image_a = generate_texture(args.material, 0, mode, device=args.device)
        image_b = generate_texture(args.material, 0, mode, device=args.device)
        image_c = generate_texture(args.material, 1, mode, device=args.device)

        _assert(image_a.size == (128, 128), f"{mode}: 输出为 128x128")
        _assert(image_a.mode == "RGB", f"{mode}: 输出为 RGB")
        _assert(
            ImageChops.difference(image_a, image_b).getbbox() is None,
            f"{mode}: 同一随机种子生成完全相同的图片",
        )
        same = np.array_equal(np.asarray(image_a), np.asarray(image_c))
        _assert(not same, f"{mode}: 不同随机种子生成不同图片")

        tiled = tile_image(image_a, 3)
        _assert(tiled.size == (384, 384), f"{mode}: 3x3 平铺后为 384x384")

        print(
            f"       {mode}: checkpoint={checkpoint.name}, "
            f"seed0/seed1 像素平均绝对差="
            f"{np.abs(np.asarray(image_a, dtype=np.float32) - np.asarray(image_c, dtype=np.float32)).mean():.2f}"
        )
        checked += 1

    if checked == 0:
        raise SystemExit("没有找到任何可用权重，请先训练。")
    print(f"全部通过，共检查 {checked} 个模型。")


if __name__ == "__main__":
    main()

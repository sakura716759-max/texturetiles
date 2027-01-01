"""命令行生成纹理：单张 + 3x3 平铺预览。

示例（在仓库根目录）：
    python -m training.a_texturenet.generate --material gravel --mode zeros --seeds 0 1 2 3
    python -m training.a_texturenet.generate --material gravel --mode circular --seed 7 --tile 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .image_utils import save_image_grid, tile_image
from .model import PADDING_MODES
from .inference import generate_texture


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """读取独立版生成所需的权重、种子、设备与输出参数。"""
    parser = argparse.ArgumentParser(
        description="按随机种子生成纹理，并输出单张图与平铺预览",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--material", type=str, default="gravel", help="材质名")
    parser.add_argument(
        "--mode",
        choices=PADDING_MODES,
        default="circular",
        help="模型版本：zeros=普通零填充，circular=循环填充",
    )
    parser.add_argument("--seed", type=int, default=None, help="单个随机种子")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="多个随机种子，例如 --seeds 0 1 2 3",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="权重根目录，默认是仓库的 models/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "a_samples",
        help="图片输出目录",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=3,
        help="额外保存 tile x tile 平铺图；设为 1 表示不平铺",
    )
    parser.add_argument(
        "--sheet",
        action="store_true",
        help="把本次生成的多张单图额外拼成一张网格图",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="推理设备",
    )
    return parser.parse_args()


def main() -> None:
    """从指定权重生成纹理，保存单图及平铺预览供检查接缝。"""
    args = parse_args()

    if args.seed is not None and args.seeds is not None:
        raise ValueError("--seed 和 --seeds 只能给一个")
    seeds = args.seeds if args.seeds is not None else ([args.seed] if args.seed is not None else [0])
    if args.tile < 1:
        raise ValueError("--tile 必须 >= 1")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for seed in seeds:
        image = generate_texture(
            material=args.material,
            seed=seed,
            mode=args.mode,
            weights_dir=args.weights_dir,
            device=args.device,
        )
        images.append(image)

        single_path = output_dir / f"{args.material}_{args.mode}_seed{seed}.png"
        image.save(single_path)
        print(f"单图   : {single_path}")

        if args.tile > 1:
            tiled_path = output_dir / (
                f"{args.material}_{args.mode}_seed{seed}_tile{args.tile}x{args.tile}.png"
            )
            tile_image(image, args.tile).save(tiled_path)
            print(f"平铺图 : {tiled_path}")

    if args.sheet and len(images) > 1:
        sheet_path = output_dir / f"{args.material}_{args.mode}_seeds_sheet.png"
        save_image_grid(
            images,
            sheet_path,
            labels=[f"seed {seed}" for seed in seeds],
            columns=len(images),
            scale=2,
            title=f"{args.material} | {args.mode} | single textures",
        )
        print(f"网格图 : {sheet_path}")


if __name__ == "__main__":
    main()

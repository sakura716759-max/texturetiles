"""生成报告/答辩用的汇总图。

在训练完权重后运行（仓库根目录）：
    python -m training.a_texturenet.report_assets

输出到 training/records/：
- singles_zeros.png / singles_circular.png   多随机种子单图
- tiled_zeros.png / tiled_circular.png       3x3 平铺
- comparison_zeros_vs_circular.png           同一参考裁剪与同一 seed 的对照（若两个模式都有权重）
- training_evolution_zeros.png               初始/中期/结束训练过程拼图
- training_evolution_circular.png

如需重新生成，请确保 training/records/{material}_{mode}/ 下已有训练过程图。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .image_utils import save_image_grid, tile_image
from .inference import DEFAULT_WEIGHTS_DIR, generate_texture, weights_path_for


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """读取报告配图使用的素材路径、生成参数和输出位置。"""
    parser = argparse.ArgumentParser(description="生成成员 A 的报告汇总图")
    parser.add_argument("--material", type=str, default="gravel")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="权重根目录",
    )
    parser.add_argument(
        "--no-circular",
        action="store_true",
        help="即使已有 circular 权重，也不生成循环填充的汇总图",
    )
    return parser.parse_args()


def _center_crop(image: Image.Image, size: int) -> Image.Image:
    """取图像中心的正方形区域，便于按相同尺寸展示细节。"""
    width, height = image.size
    left = (width - size) // 2
    top = (height - size) // 2
    return image.crop((left, top, left + size, top + size))


def _stack_training_boards(training_dir: Path, output_path: Path) -> Path | None:
    """拼接已有的训练过程图，缺少所需素材时返回 None。"""
    boards = sorted(training_dir.glob("progress_step_*.png"))
    if not boards:
        return None

    images = [Image.open(path).convert("RGB") for path in boards]
    margin = 12
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + margin * (len(images) + 1)
    canvas = Image.new("RGB", (width + 2 * margin, height), (246, 246, 246))
    y = margin
    for image in images:
        canvas.paste(image, (margin, y))
        y += image.height + margin
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


def main() -> None:
    """从参考图、权重和训练记录制作报告用的对照图。"""
    args = parse_args()
    report_dir = PROJECT_ROOT / "training" / "records"
    report_dir.mkdir(parents=True, exist_ok=True)

    reference_path = PROJECT_ROOT / "data" / "reference" / "gravel_reference.jpg"
    if not reference_path.exists():
        raise FileNotFoundError(f"找不到参考图：{reference_path}")

    with Image.open(reference_path) as reference_image:
        reference_crop = _center_crop(reference_image.convert("RGB"), args.crop_size)
    reference_crop_path = report_dir / f"{args.material}_reference_crop_{args.crop_size}.png"
    reference_crop.save(reference_crop_path)

    modes = ["zeros"]
    circular_path = weights_path_for(args.material, "circular", args.weights_dir)
    if circular_path.exists() and not args.no_circular:
        modes.append("circular")

    generated: dict[str, list[Image.Image]] = {}
    for mode in modes:
        checkpoint = weights_path_for(args.material, mode, args.weights_dir)
        if not checkpoint.exists():
            print(f"[跳过] 找不到 {args.material}/{mode} 权重：{checkpoint}")
            continue

        mode_images = [
            generate_texture(
                material=args.material,
                seed=seed,
                mode=mode,
                weights_dir=args.weights_dir,
                device="auto",
            )
            for seed in args.seeds
        ]
        generated[mode] = mode_images

        save_image_grid(
            mode_images,
            report_dir / f"singles_{mode}.png",
            labels=[f"seed {seed}" for seed in args.seeds],
            columns=len(mode_images),
            scale=2,
            title=f"{args.material} | {mode} | single 128x128 textures",
        )

        tiled = [tile_image(image, 3) for image in mode_images]
        save_image_grid(
            tiled,
            report_dir / f"tiled_{mode}.png",
            labels=[f"seed {seed} | 3x3" for seed in args.seeds],
            columns=len(tiled),
            scale=1,
            title=f"{args.material} | {mode} | 3x3 tiled previews",
        )

        training_dir = PROJECT_ROOT / "training" / "records" / f"{args.material}_{mode}"
        evolution_path = _stack_training_boards(
            training_dir, report_dir / f"training_evolution_{mode}.png"
        )
        if evolution_path:
            print(f"训练过程拼图：{evolution_path}")

        print(f"{mode}: {len(mode_images)} 张单图 + 平铺图")

    if "zeros" in generated and "circular" in generated:
        images = []
        labels = []
        for index, seed in enumerate(args.seeds):
            images.extend(
                [
                    reference_crop,
                    generated["zeros"][index],
                    generated["circular"][index],
                ]
            )
            labels.extend(
                [
                    "reference crop",
                    f"zeros | seed {seed}",
                    f"circular | seed {seed}",
                ]
            )
        comparison_path = report_dir / "comparison_zeros_vs_circular.png"
        save_image_grid(
            images,
            comparison_path,
            labels=labels,
            columns=3,
            scale=2,
            title=f"{args.material} | same reference and seeds | zeros vs circular",
        )
        print(f"对照图：{comparison_path}")

    print(f"汇总图目录：{report_dir}")


if __name__ == "__main__":
    main()

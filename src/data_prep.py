"""参考纹理的裁剪、缩放与质量筛选。

设计原则：
1. 只做几何处理（裁成正方形、缩放），不做会改变纹理统计的滤镜；
2. 在进入训练前用可解释的阈值筛掉模糊、强阴影、过曝或欠曝的参考图；
3. 输出 RGB PNG，固定为 128x128，供 A 的训练脚本直接读取。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


QUALITY_THRESHOLDS = {
    "min_side": 512,
    "min_brightness": 30.0,
    "max_brightness": 225.0,
    "min_contrast": 22.0,
    "min_sharpness": 60.0,
    "max_shadow_index": 0.35,
    "max_clipped_ratio": 0.05,
}


def _laplacian_variance(gray: np.ndarray) -> float:
    """用四邻域拉普拉斯算子的方差衡量清晰度，越大越清晰。"""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        4.0 * gray[1:-1, 1:-1]
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return float(lap.var())


def quality_metrics(image: Image.Image) -> dict[str, float]:
    """计算筛选指标。图像先转灰度，避免不同材质的固有颜色干扰清晰度判断。"""
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    height, width = gray.shape
    half_h, half_w = max(1, height // 2), max(1, width // 2)
    quadrants = [
        gray[:half_h, :half_w].mean(),
        gray[:half_h, half_w:].mean(),
        gray[half_h:, :half_w].mean(),
        gray[half_h:, half_w:].mean(),
    ]
    brightness = float(gray.mean())
    clipped = float(np.mean((gray <= 2) | (gray >= 253)))
    return {
        "width": int(width),
        "height": int(height),
        "brightness": round(brightness, 3),
        "contrast": round(float(gray.std()), 3),
        "sharpness": round(_laplacian_variance(gray), 3),
        "shadow_index": round(float((max(quadrants) - min(quadrants)) / max(brightness, 1e-6)), 4),
        "clipped_ratio": round(clipped, 5),
    }


def evaluate_quality(metrics: dict[str, float], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """逐项对照阈值，返回可写入数据卡片的检查结果。"""
    limits = thresholds or QUALITY_THRESHOLDS
    checks = {
        "resolution": {
            "passed": min(metrics["width"], metrics["height"]) >= limits["min_side"],
            "rule": f"短边 >= {limits['min_side']} px",
            "value": f"{metrics['width']}x{metrics['height']}",
        },
        "brightness": {
            "passed": limits["min_brightness"] <= metrics["brightness"] <= limits["max_brightness"],
            "rule": f"{limits['min_brightness']} <= 均值 <= {limits['max_brightness']}",
            "value": metrics["brightness"],
        },
        "contrast": {
            "passed": metrics["contrast"] >= limits["min_contrast"],
            "rule": f"标准差 >= {limits['min_contrast']}",
            "value": metrics["contrast"],
        },
        "sharpness": {
            "passed": metrics["sharpness"] >= limits["min_sharpness"],
            "rule": f"拉普拉斯方差 >= {limits['min_sharpness']}",
            "value": metrics["sharpness"],
        },
        "shadow": {
            "passed": metrics["shadow_index"] <= limits["max_shadow_index"],
            "rule": f"四象限亮度差 / 均值 <= {limits['max_shadow_index']}",
            "value": metrics["shadow_index"],
        },
        "exposure": {
            "passed": metrics["clipped_ratio"] <= limits["max_clipped_ratio"],
            "rule": f"过曝或欠曝像素比例 <= {limits['max_clipped_ratio']}",
            "value": metrics["clipped_ratio"],
        },
    }
    failed = [name for name, item in checks.items() if not item["passed"]]
    return {"passed": not failed, "failed": failed, "checks": checks}


def center_square_crop(image: Image.Image) -> Image.Image:
    """裁剪出中心正方形区域，避免直接拉伸造成颗粒变形。"""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess(
    input_path: Path,
    output_path: Path,
    size: int = 128,
    *,
    reject_low_quality: bool = True,
) -> dict[str, Any]:
    """读取参考照片，检查质量并写出 RGB PNG。"""
    image = Image.open(input_path).convert("RGB")
    before = quality_metrics(image)
    quality = evaluate_quality(before)
    if reject_low_quality and not quality["passed"]:
        raise ValueError(
            "参考图未通过质量筛选: " + ", ".join(quality["failed"])
        )

    cropped = center_square_crop(image)
    processed = cropped.resize((size, size), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.save(output_path, format="PNG")

    return {
        "input": str(input_path.as_posix()),
        "output": str(output_path.as_posix()),
        "input_size": list(image.size),
        "crop_size": list(cropped.size),
        "output_size": [size, size],
        "color_mode": "RGB",
        "resampling": "LANCZOS",
        "source_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "metrics_before": before,
        "quality": quality,
        "operation": "center square crop -> resize -> PNG (no color filter)",
    }


def make_degraded_fixtures(reference: Path, fixture_dir: Path) -> dict[str, str]:
    """由合格参考图人工退化出模糊图和强阴影图，仅用于测试筛图规则。"""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(reference).convert("RGB")
    paths: dict[str, str] = {}

    blurred = image.filter(ImageFilter.GaussianBlur(radius=3))
    blurred_path = fixture_dir / "gravel_blurred.jpg"
    blurred.save(blurred_path, quality=92)
    paths["blurred"] = str(blurred_path)

    array = np.asarray(image, dtype=np.float32)
    gradient = np.linspace(1.0, 0.45, array.shape[1], dtype=np.float32)[None, :, None]
    shadowed = Image.fromarray(np.clip(array * gradient, 0, 255).astype(np.uint8), mode="RGB")
    shadow_path = fixture_dir / "gravel_shadowed.jpg"
    shadowed.save(shadow_path, quality=92)
    paths["shadowed"] = str(shadow_path)
    return paths


def _main() -> int:
    import argparse

    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="参考纹理预处理与质量筛选")
    parser.add_argument("--input", default=str(project_root / "data" / "reference" / "gravel_reference.jpg"))
    parser.add_argument("--output", default=str(project_root / "data" / "processed" / "gravel_128.png"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--report", default=str(project_root / "data" / "preprocessing_report.json"))
    parser.add_argument("--fixtures", action="store_true", help="同时生成模糊/阴影测试样本")
    args = parser.parse_args()

    result = preprocess(Path(args.input), Path(args.output), args.size)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ready: {args.output}")
    print(f"metrics: {result['metrics_before']}")
    print(f"quality: {result['quality']['passed']} failed={result['quality']['failed']}")
    if args.fixtures:
        fixture_dir = project_root / "tests" / "fixtures"
        paths = make_degraded_fixtures(Path(args.input), fixture_dir)
        print(f"fixtures: {paths}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

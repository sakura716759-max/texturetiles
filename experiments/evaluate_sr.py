"""单独评估高清预览，不改写三组 128×128 实验的表格或样本。"""
import argparse
import json

import numpy as np
from PIL import Image

from src.config import HD_SIZE, MATERIALS, MODES, RESULT_DIR
from src.data_prep import quality_metrics
from src.inference import generate_texture
from src.seam_metrics import seam_metrics


def evaluate(mode, seed, material="gravel"):
    """对同一种子生成原生和高清贴图，比较清晰度、缩回原尺寸的误差与接缝偏差。"""
    low = generate_texture(material, seed, mode, allow_placeholder=False).image
    high = generate_texture(material, seed, mode, size=HD_SIZE).image
    restored = high.resize(low.size, Image.Resampling.LANCZOS)
    enlarged = low.resize(high.size, Image.Resampling.BILINEAR)
    return {
        "sharpness_bilinear": quality_metrics(enlarged)["sharpness"],
        "sharpness_sr": quality_metrics(high)["sharpness"],
        "downsample_mae": float(np.abs(np.asarray(low, float) - np.asarray(restored)).mean()),
        "seam_deviation_128": seam_metrics(low)["deviation"],
        "seam_deviation_512": seam_metrics(high)["deviation"],
    }


def main():
    """对两种填充模式各评估 32 个种子，分别保存单次高清指标与均值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=["gravel", "grass"], default="gravel")
    material = parser.parse_args().material
    with Image.open(MATERIALS[material]["reference"]) as reference:
        results = {"material": material, "reference_sharpness": quality_metrics(reference)["sharpness"]}
    for mode in MODES:
        rows = {seed: evaluate(mode, seed, material) for seed in range(2026, 2058)}
        averages = {key: float(np.mean([r[key] for r in rows.values()])) for key in rows[2026]}
        results[mode] = {"mean": averages, "seeds": rows}
        print(mode, averages, flush=True)
    path = RESULT_DIR / "sr" / ("metrics.json" if material == "gravel" else f"{material}/metrics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Reference sharpness:", results["reference_sharpness"])
    print(path)


if __name__ == "__main__":
    main()

"""Reproduce synthetic bends and intersections with known held-out geometry."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from src.expansion_validation import _baseline, split_center
from src.structure import continue_structure


def examples():
    """依次产生弯道和路口掩码及噪声强度，首例重现 PR5 验收中失败的弯道。"""
    y, x = np.indices((256, 256)) - 128
    for i in range(16):
        u, v = (x, y) if i % 2 == 0 else (y, x)
        sign = -1 if i % 4 > 1 else 1
        curve = (u - [0, 5, -6, 4][i//4])**2 / [180, 240, 320, 210][i//4] - 26
        yield f"bend_{i:02}", abs(v - sign*curve) <= 8, 0 if i < 4 else i
    for i in range(8):
        tee = (abs(y+9) <= 8) | ((y > -9) & (abs(x-7) <= 6))
        yield f"tee_{i:02}", np.rot90(tee, i % 4), 10 if i >= 4 else 0
        cross = (abs(y-i*2) <= 9) | (abs(x-8+i) <= 6)
        yield f"cross_{i:02}", cross, i*2


def main():
    """比较平铺、镜像与几何延续的外围道路交并比，把未识别的结构按零分计入。"""
    out = Path(__file__).resolve().parents[1] / "results" / "shapes"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (name, target, noise) in enumerate(examples()):
        rng = np.random.default_rng(715+i)
        gray = np.where(target, 210., 45.) + rng.normal(0, noise, target.shape)
        truth = np.repeat(gray.round().clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
        center, plan = split_center(truth)
        match = continue_structure(center, plan)
        methods = [("tile", _baseline(center, plan, False)), ("mirror", _baseline(center, plan, True))]
        # Surface a detection failure explicitly, never drop a difficult sample.
        methods.append((match[1]["strategy"], match[0]) if match else ("unrecognized", None))
        hidden = np.ones(target.shape, bool)
        h, w = center.shape[:2]
        hidden[plan.top:plan.top+h, plan.left:plan.left+w] = False
        if name.endswith("_00"):
            Image.fromarray(truth).save(out / f"{name}_truth.png")
        for strategy, image in methods:
            if image is not None:
                assert np.array_equal(image[~hidden].reshape(center.shape), center)
                if name.endswith("_00"):
                    Image.fromarray(image).save(out / f"{name}_{strategy}.png")
            # This benchmark measures the geometry detector alone. A rejection
            # receives zero recall and zero IoU, without training a fallback.
            pred = image[..., 0] >= 128 if image is not None else np.zeros_like(target)
            intersection = int((pred & target & hidden).sum())
            extra = int((pred & ~target & hidden).sum())
            missing = int((target & ~pred & hidden).sum())
            rows.append(dict(sample=name, noise=noise, method=strategy,
                             iou=round(intersection / (intersection+extra+missing), 6),
                             extra=extra, missing=missing))
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for part in ("bend", "tee", "cross"):
        cases = [r for r in rows if r["sample"].startswith(part)]
        print(part, np.mean([r["iou"] for r in cases[::3]]),
              np.mean([r["iou"] for r in cases[1::3]]), np.mean([r["iou"] for r in cases[2::3]]),
              "rejections", sum(r["method"] == "unrecognized" for r in cases))


if __name__ == "__main__":
    main()

"""Reproduce a center-only comparison and an independent synthetic noise sweep.

Run python -m experiments.evaluate_roads. No weights are stored.
"""
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from src.expansion import expand
from src.expansion_validation import split_center
from src.structure import continue_structure
from training.expand import fit


def main():
    """对比单图纹理扩充和几何延续，再以不同斜率和噪声强度测试直路还原。"""
    out = Path(__file__).resolve().parents[1] / "results" / "roads"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    y, x = np.indices((256, 256)) - 128
    rng = np.random.default_rng(716)
    rng.normal(0, 0, x.shape)  # Keep the noise stream of the original PR5 audit.
    rows = []

    def measure(truth, prediction, name, strategy, noise_seed, seed=""):
        """确认中心未被修改，统计隐藏区道路的交并比、误添及遗漏像素数。"""
        c, p = split_center(truth)
        sl = np.s_[p.top:p.top+len(c), p.left:p.left+c.shape[1]]
        assert np.array_equal(prediction[sl], c)
        hidden = np.ones_like(x, bool)
        hidden[sl] = False
        actual = truth[..., 0][hidden] >= 128
        pred = prediction[..., 0][hidden] >= 128
        iou = (actual & pred).sum() / (actual | pred).sum()
        rows.append(dict(sample=name, strategy=strategy, noise_seed=noise_seed,
                         inference_seed=seed, iou=round(float(iou), 7),
                         extra=int((pred & ~actual).sum()), missing=int((actual & ~pred).sum())))
        if name == "audit" and seed in ("", 2026):
            Image.fromarray(prediction).save(out / f"{strategy}.png")

    def make(dx, dy, offset, noise):
        """按给定方向、偏移和噪声生成带直路的灰度 RGB 测试图。"""
        mask = np.abs(dx*(y-offset) - dy*x) <= 8*max(dx, abs(dy))
        gray = (np.where(mask, 210., 45.) + noise).round().clip(0, 255).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)

    truth = make(2, 1, 0, rng.normal(0, 6, x.shape))
    Image.fromarray(truth).save(out / "original.png")
    center, plan = split_center(truth)
    model, _ = fit(center, device, lambda _: None)
    for seed in range(2026, 2058):
        measure(truth, expand(center, plan, model, seed), "audit", "texture", 716, seed)
    result, info = continue_structure(center, plan)
    measure(truth, result, "audit", info["strategy"], 716)
    for i in range(32):
        dx, dy = [(3, -1), (1, 2), (4, 3), (5, -4)][i % 4]
        std = [4, 8, 12, 16][(i // 4) % 4]
        noise = np.random.default_rng(800+i).normal(0, std, x.shape)
        truth = make(dx, dy, -6 if i < 16 else 6, noise)
        # Keep missed detections in the benchmark by scoring the texture fallback.
        match = continue_structure(*split_center(truth))
        if match:
            result, info = match
        else:
            c, p = split_center(truth)
            net, _ = fit(c, device, lambda _: None)
            result, info = expand(c, p, net, 2026), {"strategy": "fallback"}
        measure(truth, result, f"sweep_{dx}_{dy}_{std}", info["strategy"], 800+i,
                2026 if not match else "")
    with (out / "road_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for group in (rows[:32], rows[32:33], rows[33:]):
        print(len(group), set(r["strategy"] for r in group),
              {k: mean(r[k] for r in group) for k in ("iou", "extra", "missing")})


if __name__ == "__main__":
    main()

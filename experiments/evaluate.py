"""固定种子配对评估，不经过应用缓存或占位生成器。"""
import argparse
import csv
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from src.a_model import validate_models, generate_texture, checkpoint, load_model
from src.config import MATERIALS
from src.seam_metrics import seam_metrics
from src.texture_ops import rotate_half, tile_texture

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "samples"
MODES = ("crop", "zeros", "circular")
SEEDS = list(range(2026, 2058))


def write_csv(path, rows):
    """将同一结构的指标记录按字段名写入带表头的 CSV 文件。"""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diversity(images):
    """计算全部图像对的平均绝对像素差，只有一张图时无法比较。"""
    if len(images) < 2:
        return None
    values = [np.asarray(image, dtype=float) for image in images]
    return float(np.mean([np.abs(a - b).mean() for a, b in itertools.combinations(values, 2)]))


def summarize(rows, images):
    """汇总一组样本的指标均值、标准差和图像间差异。"""
    keys = [k for k in rows[0] if k not in ("mode", "seed")]
    summary = {"n": len(rows), "pair_mae": diversity(images)}
    for key in keys:
        values = [row[key] for row in rows]
        if None in values:
            raise ValueError("出现退化样本，不能计算相对偏差")
        summary[key] = float(np.mean(values))
        summary[key + "_sd"] = float(np.std(values))
    return summary


def blind_set(images):
    """打乱待评样本并保存匿名单图、平铺预览与标签对应表。"""
    # 只将 survey 文件夹交给评分者，答案单独保存。
    folder = ROOT / "survey"
    folder.mkdir(exist_ok=True)
    items = [(mode, i, image) for mode, group in images.items()
             for i, image in enumerate(group[:5])]
    random.Random(716).shuffle(items)
    key, form = [], []
    for k, (mode, i, img) in enumerate(items, 1):
        label = f"T{k:02d}"
        img.save(folder / f"{label}.png")
        tile_texture(img).save(folder / f"{label}_tile.png")
        key.append(dict(id=label, mode=mode, seed="" if mode == "crop" else SEEDS[i]))
        form.append({"编号": label, "像碎石程度(1低5高)": "", "接缝明显度(1低5高)": ""})
    write_csv(ROOT / "survey_key.csv", key)
    write_csv(folder / "评分表.csv", form)


def save_triplet(images, seed):
    """按种子保存三组贴图及其平铺、接缝移至中心的预览。"""
    for mode in MODES:
        image = images[mode][0 if mode == "crop" else SEEDS.index(seed)]
        prefix = OUTPUT / (mode if mode == "crop" else f"{mode}_{seed}")
        image.save(f"{prefix}.png")
        tile_texture(image).save(f"{prefix}_tile.png")
        rotate_half(image).save(f"{prefix}_center.png")


def main():
    """直接调用模型做固定种子配对实验，输出接缝、纹理和多样性记录及盲评样本。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vgg", action="store_true", help="另算每个样本相对参考图的 Gram 误差，需 VGG16")
    args = parser.parse_args()
    validate_models()
    OUTPUT.mkdir(exist_ok=True)
    ref = Image.open(MATERIALS["gravel"]["processed"]).convert("RGB")
    if args.vgg:
        import torch
        from torchvision.transforms.functional import to_tensor
        from training.loss import TextureLoss
        objective = TextureLoss(to_tensor(ref).unsqueeze(0))
    images, rows, summary, deviations = {}, [], {}, {}
    for mode in MODES:
        group, records = [], []
        for seed in ([None] if mode == "crop" else SEEDS):
            image = ref if seed is None else generate_texture("gravel", seed, mode)
            row = dict(mode=mode, seed=seed, **seam_metrics(image))
            if args.vgg:
                with torch.no_grad():
                    row["gram"] = objective(to_tensor(image).unsqueeze(0))[1].item()
            group.append(image)
            records.append(row)
        images[mode] = group
        rows.extend(records)
        summary[mode] = summarize(records, group)
        deviations[mode] = np.array([r["deviation"] for r in records])
    diff = deviations["zeros"] - deviations["circular"]
    worst = SEEDS[int(diff.argmin())]
    stats = dict(groups=summary, seeds=SEEDS, wins=int((diff > 0).sum()),
                 mean_difference=float(diff.mean()), least_improved=worst,
                 settings=load_model("zeros")[1],
                 hashes={m: hashlib.sha256(checkpoint(m).read_bytes()).hexdigest()
                         for m in MODES[1:]})
    for seed in {*SEEDS[:3], worst}:
        save_triplet(images, seed)
    blind_set(images)
    write_csv(ROOT / "metrics.csv", rows)
    write_csv(ROOT / "summary.csv", [dict(mode=m, **s) for m, s in summary.items()])
    (ROOT / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

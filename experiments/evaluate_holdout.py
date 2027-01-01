"""Re-evaluate single-image expansion on four new source materials.

Default outputs go to results/holdout/run. The shipped examples never change
during re-evaluation. Pass --archives DIR to crop from ambientCG 1K JPG ZIPs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch

from src.expansion import expand
from src.expansion_validation import _baseline, evaluate, split_center
from training.expand import fit, STEPS, VERSION

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("Grass001", "Grass005", "Gravel001", "Ground037")
SEEDS = (2026, 2027, 2028, 2029)


def read_sample(name, archives):
    """从自带样本读取真图，或从原始材质压缩包裁取同位置的中心区域。"""
    if archives is None:
        with Image.open(ROOT / "web" / "holdout" / f"{name}_truth.png") as image:
            return np.array(image.convert("RGB"))
    with zipfile.ZipFile(archives / f"{name}.zip") as z:
        data = z.read(f"{name}_1K-JPG_Color.jpg")
    with Image.open(io.BytesIO(data)) as im:
        if im.width < 320 or im.height < 224:
            raise ValueError(f"{name} source too small")
        x, y = (im.width-320)//2, (im.height-224)//2
        return np.array(im.convert("RGB").crop((x, y, x+320, y+224)))


def run(archives=None):
    """在四种额外材质上分别用中心训练，核对中心像素并保存三组对照、指标及样本清单。"""
    out = ROOT / "results" / "holdout" / "run"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = dict(model=VERSION, steps=STEPS, torch=str(torch.__version__),
                    device=device, preview_seed=SEEDS[0], seeds=SEEDS, samples=[])
    rows = []
    for name in MATERIALS:
        truth = read_sample(name, archives)
        center, plan = split_center(truth)
        model, _ = fit(center, device, lambda _: None)
        for seed in SEEDS:
            result = expand(center, plan, model, seed)
            h, w = center.shape[:2]
            assert np.array_equal(center, result[plan.top:plan.top+h, plan.left:plan.left+w])
            scores = evaluate(truth, center, plan, result)
            for method, metrics in scores["methods"].items():
                if method == "ai" or seed == SEEDS[0]:
                    rows.append(dict(sample=name, method=method, seed=seed if method=="ai" else "",
                                     pixels=scores["pixels"], **metrics))
            if seed == SEEDS[0]:
                images = {"truth": truth, "tile": _baseline(center, plan, False),
                          "mirror": _baseline(center, plan, True), "ai": result}
                for key, array in images.items():
                    Image.fromarray(array).save(out / f"{name}_{key}.png")
                manifest["samples"].append(dict(name=name, scores=scores["methods"],
                    source_rgb_sha256=hashlib.sha256(truth.tobytes()).hexdigest()))
        print(name, "completed", flush=True)
    (out / "index.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    with (out / "metrics.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in ("tile", "mirror", "ai"):
        group = [row for row in rows if row["method"] == key]
        print(key, {k:round(float(np.mean([r[k] for r in group])), 4)
                    for k in ("mae", "color", "gradient", "seam", "repeat")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    run(parser.parse_args().archives)

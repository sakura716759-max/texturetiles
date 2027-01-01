"""Offline GroundFill pretraining. Only --download contacts Poly Haven."""
import argparse
import hashlib
import json
import math
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .expand import GroundFill, PRIOR, TRANSFER_VERSION, _batch, masked_loss

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "polyhaven_expansion.json"
CACHE = ROOT / "results" / "pretraining" / "polyhaven"
SEED = 8712


def sources(include_test=False):
    rows = json.loads(MANIFEST.read_text(encoding="utf8"))
    splits = {"train", "validation"}
    if include_test:
        rows += json.loads((ROOT / "data" / "polyhaven_test.json").read_text(encoding="utf8"))
        splits.add("test")
    if (len({row["id"] for row in rows}) != len(rows)
            or len({row["sha256"] for row in rows}) != len(rows)
            or {row["split"] for row in rows} != splits):
        raise ValueError("请检查材质清单的重复项和训练/验证划分。")
    return rows


def verified(row, download=False):
    path = CACHE / (row["id"] + ".jpg")
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
        return path
    if not download:
        raise ValueError(f"{path.name} 缺失或校验失败，请先运行 --download。")
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(row["url"], headers={
        "User-Agent": "TextureTiles/1.0 (educational local texture pretraining)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"{path.name} 内容与清单不符。")
    path.write_bytes(raw)
    return path


def pyramid(row, device):
    with Image.open(verified(row)) as image:
        raw = np.array(image.convert("RGB"))
    data = torch.as_tensor(raw, device=device).float()
    std, mean = torch.std_mean(data, dim=(0, 1), unbiased=False)
    data = (data - mean) / std.clamp(min=8)
    levels = [data]
    for _ in range(2):
        levels.append(F.avg_pool2d(levels[-1].permute(2, 0, 1), 2, 2).permute(1, 2, 0))
    return levels


@torch.inference_mode()
def validate(net, materials, device):
    # Reset the generator so every checkpoint sees the same crops and masks.
    rng = torch.Generator(device=device).manual_seed(SEED + 2)
    errors = [masked_loss(net, *_batch(level, rng, 12, side))
              for levels in materials for level in levels for side in (32, 48, 64)]
    return torch.stack(errors).mean().item()


def train(steps, output):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    picker = random.Random(SEED)
    rows = sources()
    train_set = [pyramid(r, device) for r in rows if r["split"] == "train"]
    held_out = [pyramid(r, device) for r in rows if r["split"] == "validation"]
    print(device, len(train_set), "train /", len(held_out), "validation", flush=True)
    net = GroundFill().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00008)
    history = [[0, validate(net, held_out, device)]]
    print(*history[0], flush=True)
    bag = []
    for step in range(1, steps+1):
        if not bag:
            bag = list(train_set)
            picker.shuffle(bag)
        level = picker.choice(bag.pop())
        crop, missing, score = _batch(level, rng, 12, picker.choice((32, 48, 64)))
        crop = torch.rot90(crop, picker.randrange(4), (2, 3))
        if picker.randrange(2):
            crop = crop.flip(3)
        loss = masked_loss(net, crop, missing, score)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 400 == 0 or step == steps:
            value = validate(net, held_out, device)
            if not math.isfinite(value):
                raise ValueError("Non-finite validation loss")
            history.append([step, value])
            print(step, value, flush=True)
    record = dict(version=TRANSFER_VERSION, steps=steps, seed=SEED,
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  validation=history, body=net.cpu().body.state_dict())
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Only download / verify source assets")
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--output", type=Path, default=PRIOR)
    args = parser.parse_args()
    if args.download:
        for row in sources(include_test=True):
            print(verified(row, download=True))
    else:
        train(args.steps, args.output)

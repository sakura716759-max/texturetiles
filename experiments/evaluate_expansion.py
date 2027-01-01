"""Repeatable center-only evaluation. Run python -m experiments.evaluate_expansion."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import torch

from src import config
from src.expansion import decode, expand
from src.expansion_validation import evaluate, split_center
from training.expand import VERSION, fit


def main():
    """分别从草地和碎石的中心学习纹理，按 32 个种子扩图，记录真实外围上的各项误差。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=config.RESULT_DIR / "expansion_metrics.csv")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = []
    for material, path in (("grass", config.DATA_DIR / "expansion_demo/original.png"),
                           ("gravel", config.MATERIALS["gravel"]["reference"])):
        truth = decode(path.read_bytes())
        center, plan = split_center(truth)
        model, _ = fit(center, device, lambda _: None)
        rows = []
        for seed in range(2026, 2058):
            scores = evaluate(truth, center, plan, expand(center, plan, model, seed))
            rows.append(dict(version=VERSION, material=material, seed=seed,
                             repeat_method=scores["repeat_method"], **scores["methods"]["ai"]))
        print(VERSION, material, {k: round(mean(row[k] for row in rows), 4)
                                 for k in scores["methods"]["ai"]}, flush=True)
        records.extend(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

"""Compare adaptation budgets on identical held-out borders, without network access."""
import csv
import argparse
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from experiments.evaluate_holdout import MATERIALS, SEEDS, read_sample
from src.expansion import expand
from src.expansion_validation import make_scorer, split_center
from training.expand import PRIOR, STEPS, TRANSFER_STEPS, fit, read_prior
from training.pretrain_expansion import ROOT, sources, verified


def samples(test):
    if not test:
        for name in MATERIALS:
            yield "ambientCG", name, read_sample(name, None)
    for row in sources(include_test=test):
        if row["split"] == ("test" if test else "validation"):
            with Image.open(verified(row)) as image:
                x, y = (image.width-320)//2, (image.height-224)//2
                yield "Poly Haven", row["id"], np.array(image.convert("RGB").crop((x, y, x+320, y+224)))


def run(test):
    out = ROOT / "results" / "pretraining" / ("test" if test else "benchmark")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    body, fingerprint = read_prior(PRIOR)
    print("prior", fingerprint, device, torch.__version__)
    methods = [("scratch", TRANSFER_STEPS, None), ("pretrained", TRANSFER_STEPS, body),
               ("original", STEPS, None)]
    rows = []
    # Warm up the optimizer and kernels on unrelated input before timing.
    fit(np.zeros((112, 160, 3), np.uint8), device, lambda _: None, steps=4)
    for source, name, truth in samples(test):
        center, plan = split_center(truth)
        measure, _ = make_scorer(truth, center, plan)
        for method, steps, prior in methods:
            start = perf_counter()
            net, _ = fit(center, device, lambda _: None, steps=steps, prior=prior)
            seconds = round(perf_counter()-start, 4)
            variants = [(method, test and method != "original")]
            if test and method == "pretrained":
                variants.append(("prior_only", False))
            for label, diverse in variants:
                for seed in SEEDS:
                    start = perf_counter()
                    prediction = expand(center, plan, net, seed, diverse=diverse)
                    duration = round(perf_counter()-start, 4)
                    np.testing.assert_array_equal(split_center(prediction)[0], center)
                    rows.append(dict(source=source, sample=name, method=label, steps=steps,
                                     fit_seconds=seconds, expand_seconds=duration, seed=seed,
                                     **measure(prediction)))
                    if seed == SEEDS[0]:
                        Image.fromarray(prediction).save(out / f"{name}_{label}.png")
            print(name, method, seconds, flush=True)
        with (out / "transfer.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for source in (["all"] if test else ["ambientCG", "Poly Haven", "all"]):
        for method in dict.fromkeys(r["method"] for r in rows):
            group = [r for r in rows if r["method"] == method and source in ("all", r["source"])]
            print(source, method, "median fit", median(r["fit_seconds"] for r in group),
                  {k: round(mean(r[k] for r in group), 4)
                   for k in ("mae", "color", "gradient", "seam", "repeat")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run frozen comparison with 16 new materials")
    run(parser.parse_args().test)

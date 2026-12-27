"""Validate shipped benchmark outputs and the anonymous survey format."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from experiments.summarize_ratings import COLUMNS, INDEX, METHODS, summarize
from src.expansion_validation import _baseline, evaluate, split_center


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(INDEX.read_text("utf8"))
        self.names = [s["name"] for s in self.manifest["samples"]]

    def test_shipped_images_reproduce_all_preview_metrics(self):
        self.assertEqual(len(set(self.names)), 4)
        for group in self.manifest["samples"]:
            images = {}
            for key in (*METHODS, "truth"):
                with Image.open(INDEX.parent / f"{group['name']}_{key}.png") as f:
                    images[key] = np.array(f)
            truth = images["truth"]
            self.assertEqual(hashlib.sha256(truth.tobytes()).hexdigest(), group["source_rgb_sha256"])
            center, plan = split_center(truth)
            for key in METHODS:
                self.assertTrue(np.array_equal(split_center(images[key])[0], center))
            self.assertTrue(np.array_equal(images["tile"], _baseline(center, plan, False)))
            self.assertTrue(np.array_equal(images["mirror"], _baseline(center, plan, True)))
            self.assertEqual(group["scores"], evaluate(truth, center, plan, images["ai"])["methods"])

    def test_record_has_all_seeds_and_no_duplicate_baselines(self):
        with (INDEX.parents[2]/"experiments"/"holdout_metrics.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        for group in self.manifest["samples"]:
            subset = [r for r in rows if r["sample"] == group["name"]]
            for key in METHODS:
                cases = [r for r in subset if r["method"] == key]
                self.assertEqual([r["seed"] for r in cases],
                                 [str(s) for s in self.manifest["seeds"]] if key == "ai" else [""])
                self.assertEqual(int(cases[0]["pixels"]), 53760)
                for field, expected in group["scores"][key].items():
                    self.assertEqual(float(cases[0][field]), expected)

    def test_survey_import_and_invalid_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            def save(name, rows):
                path = Path(folder) / name
                with path.open("w", newline="", encoding="utf8") as f:
                    writer = csv.writer(f)
                    writer.writerow(COLUMNS)
                    writer.writerows(rows)
                return path
            rows = [["a"*24, sample, pos, method, 4, 3] for sample in self.names
                    for pos, method in zip("ABC", METHODS)]
            one = save("one.csv", rows)
            two = save("two.csv", [["b"*24, *r[1:4], 2, 4] for r in rows])
            result = summarize([two, one])
            self.assertEqual(result["sessions"], 2)
            self.assertEqual(result["means"]["ai"], {"natural":3, "seamless":3.5})
            for files in ([], [one, one], [save("incomplete.csv", rows[:-1])],
                          [save("repeat.csv", rows[:-1]+rows[:1])],
                          [save("out.csv", rows[:-1]+[[*rows[-1][:-1],6]])]):
                with self.assertRaises(ValueError):
                    summarize(files)

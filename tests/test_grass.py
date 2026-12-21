"""验证彩色草地、材质隔离与旧碎石模型兼容性。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from src import config, inference, server
from src.data_prep import evaluate_quality, quality_metrics


class GrassDataTests(unittest.TestCase):
    def test_grass_reference_and_target(self):
        material = config.MATERIALS["grass"]
        with Image.open(material["reference"]) as reference, Image.open(material["processed"]) as low:
            self.assertTrue(evaluate_quality(quality_metrics(reference))["passed"])
            self.assertEqual(reference.size, (512, 512))
            self.assertEqual(low.size, (128, 128))
            np.testing.assert_array_equal(low, reference.resize(low.size, Image.Resampling.LANCZOS))

    def test_grass_does_not_use_gravel_placeholder(self):
        with patch.object(inference, "_model_for", return_value=(None, "missing grass")):
            with self.assertRaisesRegex(FileNotFoundError, "missing grass"):
                inference.generate_texture("grass", 42)
            self.assertEqual(server.config_payload()["materials"][1]["status"], "unavailable")


@unittest.skipUnless(all((config.MODEL_DIR / f"grass_{name}.pt").is_file()
                         for name in config.MODES), "需要草地两份生成器权重")
class GrassGenerationTests(unittest.TestCase):
    def test_color_seed_and_mode(self):
        def run(seed, mode):
            result = inference.generate_texture("grass", seed, mode)
            self.assertTrue(result.is_model)
            self.assertEqual(result.version, "grass-v1")
            rgb = np.asarray(result.image, float)
            self.assertEqual(rgb.shape, (128, 128, 3))
            red, green, blue = rgb.mean(axis=(0, 1))
            self.assertGreater(green, max(red, blue))
            return rgb

        circular = run(2026, "circular")
        np.testing.assert_array_equal(circular, run(2026, "circular"))
        for other in (run(2027, "circular"), run(2026, "zeros")):
            self.assertGreater(np.abs(circular - other).mean(), 5)

    def test_grass_comparison_and_source(self):
        grass = next(m for m in server.config_payload()["materials"] if m["id"] == "grass")
        self.assertEqual(grass["status"], "ready")
        self.assertIn("Grass 004", grass["reference_credit"]["source"])
        with TemporaryDirectory() as tmp, patch.object(server, "OUTPUT_DIR", Path(tmp)):
            result = server.generate_and_store("grass", 42, "zeros")
            self.assertEqual([r["mode"] for r in result["comparison"]], ["crop", "zeros", "circular"])
            for row in result["comparison"]:
                self.assertIn("grass", row["single"])
            with Image.open(Path(tmp) / "grass_crop.png") as crop, \
                    Image.open(config.MATERIALS["grass"]["processed"]) as ref:
                np.testing.assert_array_equal(crop, ref)

    @unittest.skipUnless((config.MODEL_DIR / "grass_sr4.pt").is_file(), "需要草地高清权重")
    def test_grass_sr_is_rgb_and_reproducible(self):
        for mode in config.MODES:
            with self.subTest(mode=mode):
                high = inference.generate_texture("grass", 2026, mode, size=512)
                self.assertEqual(high.version, "grass-v1+grass-sr4-v1")
                self.assertEqual(high.image.size, (512, 512))
                red, green, blue = np.asarray(high.image).mean(axis=(0, 1))
                self.assertGreater(green, max(red, blue))
                np.testing.assert_array_equal(high.image,
                    inference.generate_texture("grass", 2026, mode, size=512).image)
                low = inference.generate_texture("grass", 2026, mode).image
                restored = high.image.resize(low.size, Image.Resampling.LANCZOS)
                self.assertLess(np.abs(np.asarray(restored, float) - np.asarray(low)).mean(), 8)

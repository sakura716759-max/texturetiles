"""组长验收。无权重时跳过真实模型测试，发布验收时不得跳过。"""
import unittest
from importlib.util import find_spec

import numpy as np
from PIL import Image

from src import config, inference, server
from src.seam_metrics import seam_metrics
from src.texture_ops import rotate_half


class SeamTests(unittest.TestCase):
    def test_periodic_and_jump(self):
        y, x = np.indices((32, 32))
        natural = ((x + y) % 2 * 10 + 30).astype(np.uint8)
        rgb = np.repeat(natural[:, :, None], 3, axis=2)
        self.assertEqual(seam_metrics(rgb)["deviation"], 0)
        rgb[:, -1] += 170
        metrics = seam_metrics(rgb)
        self.assertGreater(metrics["ratio_x"], 8)
        self.assertEqual(metrics["ratio_y"], 1)
        center = np.asarray(rotate_half(Image.fromarray(rgb)), dtype=float)
        self.assertEqual(metrics["seam_x"], abs(center[:, 15] - center[:, 16]).mean())

    def test_flat_is_not_perfect(self):
        metrics = seam_metrics(Image.new("RGB", (128, 128), (120, 120, 120)))
        self.assertIsNone(metrics["deviation"])
        self.assertEqual(metrics["contrast"], 0)

    def test_wraparound_no_unsigned_underflow(self):
        grid = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        self.assertEqual(seam_metrics(np.repeat(grid[:, :, None], 3, 2))["seam_y"], 255)

    def test_input_shape(self):
        for shape in ((2, 2), (1, 10, 3), (2, 2, 4)):
            with self.assertRaises(ValueError):
                seam_metrics(np.zeros(shape))


@unittest.skipUnless(find_spec("torch"), "需 PyTorch")
class NetworkTests(unittest.TestCase):
    def test_only_padding_differs(self):
        import torch
        from src.generator import Generator
        torch.manual_seed(716)
        a = Generator("zeros")
        torch.manual_seed(716)
        b = Generator("circular")
        self.assertEqual(sum(p.numel() for p in a.parameters()), 70249)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        for net, mode in ((a, "zeros"), (b, "circular")):
            layers = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)
                      and m.kernel_size == (3, 3)]
            self.assertEqual([m.padding_mode for m in layers], [mode] * 9)

    def test_gram_is_spatially_invariant(self):
        import torch
        from training.loss import gram
        x = torch.randn(2, 3, 4, 4)
        torch.testing.assert_close(gram(x), gram(x.roll(1, 3)))
        self.assertEqual(gram(x).shape, (2, 3, 3))

    def test_mismatched_training_rejected(self):
        from src.a_model import check_pair
        with self.assertRaises(ValueError):
            check_pair({"steps": 1}, {"steps": 2})


@unittest.skipUnless(all((config.MODEL_DIR / f"gravel_{m}.pt").exists()
                         for m in config.MODES), "需两套权重")
class IntegrationTests(unittest.TestCase):
    def test_device_matches_loaded_models(self):
        import torch
        from src.a_model import load_model
        from src.super_resolution import load_sr
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        for material in ("gravel", "grass"):
            status = inference.model_status(material)
            if not status["available"]:
                self.assertEqual(material, "grass")
                self.assertIsNone(status["device"])
                continue
            self.assertEqual(status["device"], expected)
            for mode in config.MODES:
                network, _ = load_model(mode, material)
                device = next(network.parameters()).device
                self.assertEqual(device.type, expected)
                name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
                self.assertEqual(status["device_name"], name)
            if status["hd_available"]:
                self.assertEqual(next(load_sr(material).parameters()).device, device)

    def test_determinism_and_diversity(self):
        from src.a_model import generate_texture
        self.assertTrue(inference.model_status()["available"])
        for mode in config.MODES:
            a = np.asarray(generate_texture("gravel", 2026, mode), dtype=float)
            b = np.asarray(generate_texture("gravel", 2026, mode))
            c = np.asarray(generate_texture("gravel", 2027, mode))
            np.testing.assert_array_equal(a, b)
            self.assertGreater(abs(a - c).mean(), 10)
            self.assertGreater(a.std(), 15)
            self.assertEqual(a.shape, (128, 128, 3))

    def test_live_comparison(self):
        data = server.generate_and_store("gravel", 2026, "circular")
        self.assertTrue(data["is_model"])
        self.assertEqual([row["mode"] for row in data["comparison"]], ["crop", "zeros", "circular"])
        for row in data["comparison"]:
            image = Image.open(config.OUTPUT_DIR / row["single"].split("?")[0].split("/")[-1])
            self.assertEqual(seam_metrics(image), row["metrics"])
        self.assertEqual(data["comparison"][2]["single"], data["single_url"])

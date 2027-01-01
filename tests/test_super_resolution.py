"""高清推理的周期边界、降级、预览和导出。"""
import io
import tempfile
import unittest
import urllib.request
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import numpy as np
from PIL import Image

from src import config, inference, server
from src.texture_ops import rotate_half, tile_texture


class OutputSizeTests(unittest.TestCase):
    def test_invalid_size(self):
        for value in (0, True, 128.5, 256, "1024", [], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.parse_generation_args({"seed": 42, "size": value})

    def test_missing_sr_preserves_original(self):
        with patch.object(inference, "_sr_error", return_value="无高清权重"):
            self.assertFalse(inference.model_status()["hd_available"])
            self.assertEqual(server.config_payload()["defaults"]["size"], 128)
            self.assertEqual(inference.generate_texture("gravel", 42).image.size, (128, 128))
            with self.assertRaises(FileNotFoundError):
                inference.generate_texture("gravel", 42, size=512)


@unittest.skipUnless(all((config.MODEL_DIR / f"gravel_{name}.pt").is_file()
                         for name in ("circular", "zeros", "sr4")), "需两套生成器和高清权重")
class SuperResolutionTests(unittest.TestCase):
    def test_wrap_matches_interior(self):
        import torch
        from src.super_resolution import load_sr
        with torch.inference_mode():
            net = load_sr()
            device = next(net.parameters()).device
            self.assertEqual(device.type, "cuda" if torch.cuda.is_available() else "cpu")
            rng = torch.Generator().manual_seed(1)
            low = torch.rand(1, 1, 20, 20, generator=rng).to(device)
            noise = torch.randn(1, 1, 80, 80, generator=rng).to(device)
            tiled = net(low.repeat(1, 1, 3, 3), noise.repeat(1, 1, 3, 3))
            torch.testing.assert_close(net.periodic(low, noise), tiled[..., 80:160, 80:160],
                                       atol=1e-5, rtol=1e-5)

    def test_repeatable_and_faithful(self):
        for mode in config.MODES:
            with self.subTest(mode=mode):
                low = inference.generate_texture("gravel", 865460411, mode).image
                high = inference.generate_texture("gravel", 865460411, mode, size=512).image
                repeat = inference.generate_texture("gravel", 865460411, mode, size=512).image
                self.assertEqual(high.size, (512, 512))
                self.assertEqual(high.mode, "RGB")
                np.testing.assert_array_equal(high, repeat)
                restored = high.resize(low.size, Image.Resampling.LANCZOS)
                self.assertLess(np.abs(np.asarray(restored, float) - np.asarray(low)).mean(), 8)
                self.assertFalse(np.array_equal(high, low.resize(high.size, Image.Resampling.BILINEAR)))

    def test_preview_and_export_agree(self):
        import json
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "OUTPUT_DIR", Path(tmp)), \
                patch.object(server, "QUIET", True), server.create_server(port=0) as httpd:
            base = f"http://127.0.0.1:{httpd.server_port}"
            worker = Thread(target=httpd.serve_forever, daemon=True)
            worker.start()
            try:
                data = json.dumps({"seed": 2026, "size": 512}).encode()
                with urllib.request.urlopen(base + "/api/generate", data=data, timeout=30) as response:
                    payload = json.load(response)
                self.assertEqual(payload["size"], [512, 512])
                self.assertEqual(payload["comparison"], [])
                self.assertTrue(payload["export_name"].endswith("_sr512.png"))

                def read(field):
                    with urllib.request.urlopen(base + payload[field], timeout=30) as response:
                        if field == "export_url":
                            self.assertIn(payload["export_name"], response.headers["Content-Disposition"])
                        image = Image.open(io.BytesIO(response.read()))
                        image.load()
                        return image

                single = read("single_url")
                np.testing.assert_array_equal(single, read("export_url"))
                np.testing.assert_array_equal(tile_texture(single), read("tile_url"))
                np.testing.assert_array_equal(rotate_half(single), read("shifted_url"))
                np.testing.assert_array_equal(tile_texture(rotate_half(single)), read("shifted_tile_url"))
            finally:
                httpd.shutdown()
                worker.join(timeout=5)

"""成员 C 交付包的自动化测试。

运行：
    python -m unittest discover -s tests -v

测试覆盖数据预处理、平铺/接缝居中、PNG 导出、确定性生成与 HTTP 接口。
模型权重不是测试的前置条件：没有权重时，生成接口会明确返回“联调占位”。
"""
from __future__ import annotations

import io
import json
import sys
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.data_prep import (  # noqa: E402
    evaluate_quality,
    preprocess,
    quality_metrics,
)
from src import inference  # noqa: E402
from src import server as server_module  # noqa: E402
from src.inference import generate_texture, model_status  # noqa: E402
from src.server import create_server  # noqa: E402
from src.texture_ops import export_name, rotate_half, tile_texture  # noqa: E402


class DataPreprocessingTests(unittest.TestCase):
    def test_reference_is_128_rgb_png(self) -> None:
        path = config.PROCESSED_DIR / "gravel_128.png"
        with Image.open(path) as image:
            self.assertEqual(image.size, (128, 128))
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.format, "PNG")

    def test_reference_passes_quality_gate(self) -> None:
        image = Image.open(config.REFERENCE_DIR / "gravel_reference.jpg").convert("RGB")
        result = evaluate_quality(quality_metrics(image))
        self.assertTrue(result["passed"], result["failed"])

    def test_blurred_fixture_is_rejected(self) -> None:
        image = Image.open(PROJECT_ROOT / "tests" / "fixtures" / "gravel_blurred.jpg").convert("RGB")
        result = evaluate_quality(quality_metrics(image))
        self.assertFalse(result["passed"])
        self.assertIn("sharpness", result["failed"])
        self.assertIn("contrast", result["failed"])

    def test_shadowed_fixture_is_rejected(self) -> None:
        image = Image.open(PROJECT_ROOT / "tests" / "fixtures" / "gravel_shadowed.jpg").convert("RGB")
        result = evaluate_quality(quality_metrics(image))
        self.assertFalse(result["passed"])
        self.assertIn("shadow", result["failed"])

    def test_preprocess_writes_requested_size(self) -> None:
        output = PROJECT_ROOT / "tests" / "_test_processed.png"
        output.unlink(missing_ok=True)
        self.addCleanup(lambda: output.unlink(missing_ok=True))
        report = preprocess(config.REFERENCE_DIR / "gravel_reference.jpg", output, size=128)
        self.assertTrue(report["quality"]["passed"])
        self.assertEqual(report["input"], "data/reference/gravel_reference.jpg")
        self.assertEqual(report["output"], "tests/_test_processed.png")
        with Image.open(output) as image:
            self.assertEqual(image.size, (128, 128))
            self.assertEqual(image.mode, "RGB")

    def test_preprocess_rejects_low_quality_by_default(self) -> None:
        output = PROJECT_ROOT / "tests" / "_should_not_exist.png"
        output.unlink(missing_ok=True)
        self.addCleanup(lambda: output.unlink(missing_ok=True))
        with self.assertRaises(ValueError):
            preprocess(
                PROJECT_ROOT / "tests" / "fixtures" / "gravel_blurred.jpg",
                output,
            )
        self.assertFalse(output.exists())


class TextureOperationTests(unittest.TestCase):
    def test_tile_is_three_by_three(self) -> None:
        source = Image.new("RGB", (128, 128), (30, 40, 50))
        tiled = tile_texture(source, 3, 3)
        self.assertEqual(tiled.size, (384, 384))
        self.assertEqual(tiled.getpixel((0, 0)), (30, 40, 50))
        self.assertEqual(tiled.getpixel((383, 383)), (30, 40, 50))

    def test_tile_blocks_are_identical(self) -> None:
        array = np.arange(128 * 128 * 3, dtype=np.uint8).reshape(128, 128, 3)
        source = Image.fromarray(array, mode="RGB")
        tiled = np.asarray(tile_texture(source, 3, 3))
        self.assertTrue(np.array_equal(tiled[:128, :128], array))
        self.assertTrue(np.array_equal(tiled[128:256, 128:256], array))
        self.assertTrue(np.array_equal(tiled[256:, 256:], array))

    def test_rotate_half_is_wrap_not_crop(self) -> None:
        array = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
        source = Image.fromarray(array, mode="RGB")
        shifted = np.asarray(rotate_half(source))
        expected = np.roll(array, shift=(2, 2), axis=(0, 1))
        self.assertTrue(np.array_equal(shifted, expected))

    def test_export_name_contains_material_seed_mode(self) -> None:
        name = export_name("gravel", 2026, "circular")
        self.assertEqual(name, "texture_gravel_circular_seed2026.png")


class GenerationTests(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        first = generate_texture("gravel", 2026, "circular")
        second = generate_texture("gravel", 2026, "circular")
        self.assertEqual(first.image.size, (128, 128))
        self.assertEqual(first.image.mode, "RGB")
        self.assertTrue(np.array_equal(np.asarray(first.image), np.asarray(second.image)))

    def test_different_seeds_differ(self) -> None:
        a = np.asarray(generate_texture("gravel", 2026, "circular").image)
        b = np.asarray(generate_texture("gravel", 2027, "circular").image)
        self.assertFalse(np.array_equal(a, b))

    def test_modes_can_both_generate(self) -> None:
        for mode in ("circular", "zeros"):
            result = generate_texture("gravel", 2026, mode)
            self.assertEqual(result.image.size, (128, 128))
            self.assertIn(result.backend, {"model", "placeholder"})

    def test_bad_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_texture("not-a-material", 1, "circular")
        with self.assertRaises(ValueError):
            generate_texture("gravel", -1, "circular")
        with self.assertRaises(ValueError):
            generate_texture("gravel", 1, "reflect")

    def test_model_status_is_serializable(self) -> None:
        status = model_status()
        json.dumps(status, ensure_ascii=False)
        self.assertIn("available", status)
        self.assertIn("label", status)
        self.assertIn("version", status)

    def test_adapter_accepts_numpy_from_member_a(self) -> None:
        """用一个假模块验证 A 的 numpy 返回值和缓存逻辑，不依赖真实权重。"""
        old_module = inference._model_module
        old_attempted = inference._import_attempted
        old_error = inference._import_error
        module = types.SimpleNamespace(
            __file__=str(PROJECT_ROOT / "src" / "a_model.py"),
            MODEL_LABEL="假模型",
            MODEL_VERSION="test-v1",
            generate_texture=lambda material, seed, mode: np.full((128, 128, 3), seed % 256, dtype=np.uint8),
        )
        inference._model_module = module
        inference._import_attempted = True
        inference._import_error = None

        def restore() -> None:
            inference._model_module = old_module
            inference._import_attempted = old_attempted
            inference._import_error = old_error

        self.addCleanup(restore)
        result = generate_texture("gravel", 7, "circular")
        self.assertEqual(result.backend, "model")
        self.assertEqual(result.version, "test-v1")
        self.assertEqual(result.image.getpixel((0, 0)), (7, 7, 7))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        server_module.QUIET = True
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request_json(self, path: str, payload: dict | None = None) -> tuple[int, dict]:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_health_and_config(self) -> None:
        status, health = self.request_json("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        status, config_payload = self.request_json("/api/config")
        self.assertEqual(status, 200)
        self.assertEqual(config_payload["materials"][0]["id"], "gravel")
        self.assertEqual(config_payload["image_size"], 128)
        self.assertEqual(config_payload["tile_grid"], 3)

    def test_generate_returns_four_images(self) -> None:
        status, payload = self.request_json(
            "/api/generate", {"material": "gravel", "seed": 2026, "mode": "circular"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["size"], [128, 128])
        for key in ("single_url", "tile_url", "shifted_url", "shifted_tile_url"):
            with urllib.request.urlopen(self.base + payload[key], timeout=30) as response:
                body = response.read()
                content_type = response.headers.get_content_type()
            self.assertEqual(content_type, "image/png")
        image = Image.open(io.BytesIO(body))
        self.assertEqual(image.size, (384, 384))

    def test_export_has_attachment_header(self) -> None:
        url = self.base + "/api/export?material=gravel&seed=11&mode=zeros"
        with urllib.request.urlopen(url, timeout=90) as response:
            self.assertEqual(response.headers.get_content_type(), "image/png")
            disposition = response.headers.get("Content-Disposition", "")
            self.assertIn("attachment", disposition)
            self.assertIn("texture_gravel_zeros_seed11.png", disposition)
            image = Image.open(io.BytesIO(response.read()))
            self.assertEqual(image.size, (128, 128))
            self.assertEqual(image.mode, "RGB")

    def test_invalid_requests_return_400(self) -> None:
        cases = [
            ("/api/generate", {"material": "grass", "seed": 1, "mode": "circular"}),
            ("/api/generate", {"material": "gravel", "seed": -1, "mode": "circular"}),
            ("/api/generate", {"material": "gravel", "seed": 1, "mode": "bad"}),
            ("/api/generate", {"material": "gravel", "seed": "abc", "mode": "circular"}),
        ]
        for path, payload in cases:
            status, body = self.request_json(path, payload)
            self.assertEqual(status, 400, (payload, body))
            self.assertFalse(body["ok"])

    def test_path_traversal_is_blocked(self) -> None:
        url = self.base + "/outputs/../data/processed/gravel_128.png"
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(url, timeout=30)
        self.assertEqual(context.exception.code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

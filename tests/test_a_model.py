"""成员 A 模型接入测试。

运行：
    python -m unittest tests.test_a_model -v

这些测试要求 A 的权重文件随仓库存在：
    models/gravel/zeros.pt
    models/gravel/circular.pt
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import a_model, inference  # noqa: E402
from src.config import IMAGE_SIZE, MODEL_DIR  # noqa: E402


class AModelTests(unittest.TestCase):
    def test_weights_are_present(self) -> None:
        for mode in ("zeros", "circular"):
            path = MODEL_DIR / "gravel" / f"{mode}.pt"
            self.assertTrue(path.is_file(), f"缺少 A 的 {mode} 权重：{path}")
            self.assertGreater(path.stat().st_size, 100_000)

    def test_adapter_reports_real_model(self) -> None:
        status = inference.model_status()
        self.assertTrue(status["available"])
        self.assertEqual(status["version"], a_model.MODEL_VERSION)
        self.assertNotIn("placeholder", status["version"])
        self.assertNotIn("占位", status["label"])

    def test_both_modes_generate_through_adapter(self) -> None:
        for mode in ("zeros", "circular"):
            result = inference.generate_texture("gravel", 2026, mode)
            self.assertEqual(result.backend, "model", result)
            self.assertEqual(result.version, a_model.MODEL_VERSION)
            self.assertEqual(result.image.size, (IMAGE_SIZE, IMAGE_SIZE))
            self.assertEqual(result.image.mode, "RGB")

    def test_same_seed_is_exactly_repeatable(self) -> None:
        for mode in ("zeros", "circular"):
            first = a_model.generate_texture("gravel", 2026, mode)
            second = a_model.generate_texture("gravel", 2026, mode)
            self.assertEqual(first.size, (IMAGE_SIZE, IMAGE_SIZE))
            self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))

    def test_different_seeds_change_pixels(self) -> None:
        for mode in ("zeros", "circular"):
            a = np.asarray(a_model.generate_texture("gravel", 2026, mode))
            b = np.asarray(a_model.generate_texture("gravel", 2027, mode))
            self.assertFalse(np.array_equal(a, b))

    def test_invalid_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            a_model.generate_texture("grass", 1, "zeros")
        with self.assertRaises(ValueError):
            a_model.generate_texture("gravel", 1, "reflect")
        with self.assertRaises(ValueError):
            a_model.generate_texture("gravel", -1, "zeros")
        with self.assertRaises(TypeError):
            a_model.generate_texture("gravel", "2026", "zeros")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main(verbosity=2)

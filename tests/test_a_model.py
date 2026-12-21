"""成员 A 独立参考实现的测试（默认跳过）。

运行：
    python -m unittest tests.test_a_model -v

合并后主界面默认使用成员 B 的整合模型；本文件测试 A 的参考入口
``src.a_model_texturenet``。这些测试要求 A 的权重存在：
    models/gravel/zeros.pt
    models/gravel/circular.pt

按协作约定，权重不随仓库提交，因此默认会跳过，而不是假装通过。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import a_model_texturenet as a_model  # noqa: E402
from src.config import IMAGE_SIZE, MODEL_DIR  # noqa: E402


WEIGHTS_AVAILABLE = all(
    (MODEL_DIR / "gravel" / f"{mode}.pt").is_file() for mode in ("zeros", "circular")
)


@unittest.skipUnless(
    WEIGHTS_AVAILABLE,
    "需要 A 的参考权重 models/gravel/{zeros,circular}.pt（按约定不入库）",
)
class AModelTests(unittest.TestCase):
    def test_weights_are_present(self) -> None:
        for mode in ("zeros", "circular"):
            path = MODEL_DIR / "gravel" / f"{mode}.pt"
            self.assertTrue(path.is_file(), f"缺少 A 的 {mode} 权重：{path}")
            self.assertGreater(path.stat().st_size, 100_000)

    def test_both_modes_generate(self) -> None:
        for mode in ("zeros", "circular"):
            image = a_model.generate_texture("gravel", 2026, mode)
            self.assertEqual(image.size, (IMAGE_SIZE, IMAGE_SIZE))
            self.assertEqual(image.mode, "RGB")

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

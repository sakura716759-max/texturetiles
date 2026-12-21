"""成员 A 独立参考实现的测试。

运行：
    python -m unittest tests.test_a_model -v

合并后主界面默认使用成员 B 的整合模型；本文件测试 A 的参考入口
``src.a_model_texturenet``。这些测试要求 A 的权重存在：
    models/gravel/zeros.pt
    models/gravel/circular.pt

按协作约定，权重不随仓库提交，因此依赖真实权重的 5 项测试默认跳过，而不是
假装通过。另有 2 项不依赖预训练权重的检查，用随机初始化的临时 checkpoint
验证网络规模、权重加载与同种子复现，确保参考实现的基础代码路径始终被覆盖。
"""
from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path

import numpy as np
import torch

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


class AReferenceCheckpointTests(unittest.TestCase):
    """不依赖预训练权重，验证 A 的网络定义和 checkpoint 读取路径。"""

    def test_default_generator_shape(self) -> None:
        from training.a_texturenet.model import GeneratorConfig, TextureGenerator

        model = TextureGenerator(GeneratorConfig(padding_mode="zeros"))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 61_571)
        convolutions = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual(len(convolutions), 8)
        self.assertTrue(all(layer.padding_mode == "zeros" for layer in convolutions))

    def test_checkpoint_roundtrip_and_reproducibility(self) -> None:
        from training.a_texturenet import inference as reference_inference
        from training.a_texturenet.model import GeneratorConfig, TextureGenerator

        temporary_root = PROJECT_ROOT / "results"
        temporary_root.mkdir(parents=True, exist_ok=True)
        # 使用仓库的忽略目录和普通 mkdir，兼容 Windows 沙箱对临时目录的 ACL 限制。
        directory = temporary_root / f"checkpoint_test_{uuid.uuid4().hex}"
        directory.mkdir()
        try:
            model = TextureGenerator(GeneratorConfig(padding_mode="zeros"))
            path = Path(directory) / "smoke.pt"
            torch.save(
                {
                    "format_version": 1,
                    "material": "gravel",
                    "padding_mode": "zeros",
                    "generator_config": model.config.to_dict(),
                    "state_dict": model.state_dict(),
                },
                path,
            )
            try:
                loaded, payload, device = reference_inference.load_checkpoint(path, device="cpu")
                self.assertEqual(loaded.config.padding_mode, "zeros")
                self.assertEqual(payload["material"], "gravel")
                self.assertEqual(str(device), "cpu")
                first = reference_inference.generate_from_checkpoint_tensor(path, 2026, device="cpu")
                second = reference_inference.generate_from_checkpoint_tensor(path, 2026, device="cpu")
                changed = reference_inference.generate_from_checkpoint_tensor(path, 2027, device="cpu")
                self.assertEqual(tuple(first.shape), (3, 128, 128))
                self.assertTrue(torch.equal(first, second))
                self.assertFalse(torch.equal(first, changed))
                self.assertTrue(torch.isfinite(first).all())
                self.assertGreaterEqual(first.min().item(), -1.0)
                self.assertLessEqual(first.max().item(), 1.0)
            finally:
                # 临时目录会被删除，不在模块级缓存中保留其权重路径。
                with reference_inference._MODEL_CACHE_LOCK:
                    reference_inference._MODEL_CACHE.clear()
        finally:
            for child in directory.iterdir():
                child.unlink()
            directory.rmdir()


if __name__ == "__main__":
    unittest.main(verbosity=2)

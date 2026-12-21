"""成员 A 的独立参考生成入口（不是当前界面的默认模型）。

当前主界面默认使用成员 B 整合版的 ``src/a_model.py``。本模块保留 A 的独立纹理
生成实现，用于复现 A 的训练、查看训练记录和做并行对照；它不参与当前界面的
默认推理，也不替代 B 的 32 种子接缝实验结论。

调用签名与 C 的适配层约定保持一致：

    generate_texture(material: str, seed: int, mode: str = "circular")

模型结构、训练代码和权重加载全部封装在 ``training/a_texturenet`` 中。
本模块需要以下权重：
    models/gravel/zeros.pt     普通零填充基线
    models/gravel/circular.pt  循环填充参考版本

这两个权重**不随仓库提交**（按协作约定，模型权重不入库）。可用
``python -m training.a_texturenet.train`` 重新训练，或从成员 A 处获取后放入
``models/gravel/``；没有权重时本模块会抛出 FileNotFoundError。
"""

from __future__ import annotations

import os
import threading

# 必须在导入 torch 之前设置，避免 Windows 下 PyTorch/OpenMP 的重复库错误。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from PIL import Image  # noqa: E402

from training.a_texturenet.inference import generate_texture as _generate  # noqa: E402


MODEL_LABEL = "多尺度纹理生成器（成员 A 参考实现）"
MODEL_VERSION = "a-v1"

SUPPORTED_MATERIALS = ("gravel",)
SUPPORTED_MODES = ("circular", "zeros")

# 推理串行化：模型缓存和 PyTorch 前向在多次请求之间共享；串行可避免首次加载
# 权重时的竞争条件。单次 CPU 推理很快，串行不会影响演示。
_GENERATION_LOCK = threading.Lock()


def generate_texture(material: str, seed: int, mode: str = "circular") -> Image.Image:
    """按材质、随机种子和填充模式生成一张 128×128 RGB 纹理。

    参数
    ----
    material : 当前只支持 "gravel"；
    seed     : 0 到 4294967295 的整数，同种子可复现；
    mode     : "circular"（循环填充参考版）或 "zeros"（普通零填充基线）。

    返回
    ----
    PIL.Image.Image，尺寸 128×128、模式 RGB。
    """
    if material not in SUPPORTED_MATERIALS:
        raise ValueError(f"未知材质: {material!r}；当前支持 {SUPPORTED_MATERIALS}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed 必须是整数")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed 必须在 0 到 4294967295 之间")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"未知填充模式: {mode!r}；当前支持 {SUPPORTED_MODES}")

    with _GENERATION_LOCK:
        return _generate(material=material, seed=seed, mode=mode, device="auto")


__all__ = [
    "MODEL_LABEL",
    "MODEL_VERSION",
    "SUPPORTED_MATERIALS",
    "SUPPORTED_MODES",
    "generate_texture",
]

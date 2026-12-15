"""界面联调用的程序化占位纹理。

这不是深度学习结果，只在模型权重缺失时保证界面可以走通功能测试。
页面会用醒目的“联调占位”标记区分，避免把占位图误认为 AI 生成图。
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def generate_periodic_placeholder(seed: int, size: int = 128) -> Image.Image:
    """用频谱合成一张周期性灰度纹理。FFT 天然保证四边可以循环拼接。"""
    rng = np.random.default_rng(int(seed) % (2**32))
    white = rng.standard_normal((size, size))
    frequencies = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(frequencies, frequencies)
    radius = np.sqrt(fx * fx + fy * fy) + 1e-6
    # 比白噪声更平滑，但仍保留颗粒感；高频项让平铺时不会显得空。
    spectrum = np.fft.fft2(white) / (radius**0.75)
    first = np.real(np.fft.ifft2(spectrum))
    first = (first - first.mean()) / max(first.std(), 1e-6)

    # 叠加一个较低频的分量，模拟石块成片分布的明暗变化。
    coarse = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) / (radius**1.35)))
    coarse = (coarse - coarse.mean()) / max(coarse.std(), 1e-6)
    field = 0.82 * first + 0.35 * coarse
    field = (field - field.min()) / max(field.max() - field.min(), 1e-6)
    tone = np.clip(0.18 + 0.62 * field, 0, 1)
    array = np.repeat((tone * 255).astype(np.uint8)[..., None], 3, axis=2)
    return Image.fromarray(array, mode="RGB")

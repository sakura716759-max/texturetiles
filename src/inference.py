"""模型适配层：界面只调用 generate_texture(material, seed, mode)。

成员 A 的模型通过 `src/a_model.py` 提供，必须暴露：

    generate_texture(material: str, seed: int, mode: str = "circular")

返回值可以是 PIL.Image、numpy.ndarray（H×W×3，uint8 或 0~1 浮点）或
带 "image" 键的字典。C 的界面不关心 A 用的是什么网络、权重叫什么名字。
在 A 的模块尚未提供时，只允许返回带明确标记的程序化占位图，方便界面测试。
"""
from __future__ import annotations

import hashlib
import importlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .procedural import generate_periodic_placeholder


@dataclass
class GenerationResult:
    image: Image.Image
    backend: str
    model_label: str
    generation_ms: float
    version: str
    fingerprint: str

    @property
    def is_model(self) -> bool:
        return self.backend == "model"


_cache: dict[tuple[str, str, int, str], Image.Image] = {}
_cache_lock = threading.Lock()
_import_lock = threading.Lock()
_model_module = None
_import_error: str | None = None
_import_attempted = False


def _load_a_module():
    """只尝试导入一次成员 A 的模块，避免每次请求重复加载。"""
    global _model_module, _import_error, _import_attempted
    with _import_lock:
        if _import_attempted:
            return _model_module
        _import_attempted = True
        try:
            module = importlib.import_module("src.a_model")
            if not callable(getattr(module, "generate_texture", None)):
                raise AttributeError("src/a_model.py 缺少 generate_texture(material, seed, mode)")
            _model_module = module
            _import_error = None
        except ModuleNotFoundError:
            _import_error = "尚未提供 src/a_model.py"
        except Exception as exc:  # noqa: BLE001
            _import_error = f"{type(exc).__name__}: {exc}"
            _model_module = None
        return _model_module


def model_status() -> dict:
    """返回可供页面展示的模型接入状态。"""
    module = _load_a_module()
    available = module is not None
    if available:
        label = getattr(module, "MODEL_LABEL", "成员 A 的纹理生成器")
        version = str(getattr(module, "MODEL_VERSION", "a-model"))
        note = "已接入成员 A 的生成函数 generate_texture(material, seed, mode)。"
    else:
        label = "未接入成员 A 的模型"
        version = "placeholder"
        note = (
            f"当前使用程序化占位纹理验证界面流程，不能作为 AI 结果展示"
            f"（{_import_error or '模型模块不可用'}）。"
        )
    return {
        "available": available,
        "label": label,
        "version": version,
        "note": note,
        "error": None if available else _import_error,
    }


def _to_pil_image(value) -> Image.Image:
    if isinstance(value, dict):
        if "image" not in value:
            raise ValueError("模型返回的字典缺少 image 字段")
        return _to_pil_image(value["image"])
    if isinstance(value, Image.Image):
        image = value.convert("RGB")
    elif isinstance(value, np.ndarray):
        array = value
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"模型返回的数组形状应为 H×W×3，实际为 {array.shape}")
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0)
            array = (array * 255.0).round().astype(np.uint8)
        elif array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array, mode="RGB")
    else:
        raise ValueError(f"模型返回类型不支持: {type(value)!r}")
    if image.size != (config.IMAGE_SIZE, config.IMAGE_SIZE):
        raise ValueError(
            f"模型输出尺寸应为 {config.IMAGE_SIZE}×{config.IMAGE_SIZE}，实际为 {image.size}"
        )
    return image


def _module_fingerprint() -> str:
    """把 A 的模块文件名/修改时间和版本号合成短指纹，用于刷新浏览器缓存。"""
    module = _load_a_module()
    version = str(getattr(module, "MODEL_VERSION", "a-model")) if module else "placeholder"
    module_file = Path(getattr(module, "__file__", "")) if module else None
    if module_file and module_file.exists():
        stat = module_file.stat()
        token = f"{version}:{stat.st_mtime_ns}:{stat.st_size}"
    else:
        token = version
    return hashlib.sha1(token.encode("utf-8")).hexdigest()[:10]


def generate_texture(
    material: str,
    seed: int,
    mode: str = "circular",
    *,
    allow_placeholder: bool = True,
) -> GenerationResult:
    """生成一张 128×128 RGB 贴图。

    优先调用 A 的 generate_texture；没有模型时，只有 allow_placeholder=True
    才返回程序化占位图，并在 backend 中标记为 placeholder。
    """
    if material not in config.MATERIALS:
        raise ValueError(f"未知材质: {material}")
    if config.MATERIALS[material]["status"] != "ready":
        raise ValueError(f"材质 {config.MATERIALS[material]['name']} 当前版本尚未开放")
    if mode not in config.MODES:
        raise ValueError(f"未知填充模式: {mode}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not (
        config.SEED_MIN <= seed <= config.SEED_MAX
    ):
        raise ValueError(f"随机种子必须是 {config.SEED_MIN} 到 {config.SEED_MAX} 之间的整数")

    started = time.perf_counter()
    module = _load_a_module()
    if module is not None:
        cache_key = (material, mode, seed, _module_fingerprint())
        with _cache_lock:
            cached = _cache.get(cache_key)
        if cached is None:
            raw_result = module.generate_texture(material, seed, mode)
            image = _to_pil_image(raw_result)
            with _cache_lock:
                if len(_cache) > 128:
                    _cache.clear()
                _cache[cache_key] = image
        else:
            # 缓存命中时也要给 image 赋值；否则后面的 image.copy() 会触发
            # UnboundLocalError，导致同一材质/种子/模式的第二次请求返回 500。
            image = cached
        elapsed_ms = (time.perf_counter() - started) * 1000
        return GenerationResult(
            image=image.copy(),
            backend="model",
            model_label=getattr(module, "MODEL_LABEL", "成员 A 的纹理生成器"),
            generation_ms=round(elapsed_ms, 1),
            version=str(getattr(module, "MODEL_VERSION", "a-model")),
            fingerprint=_module_fingerprint(),
        )

    if not allow_placeholder:
        raise FileNotFoundError(_import_error or "成员 A 的模型尚未提供")
    image = generate_periodic_placeholder(seed, config.IMAGE_SIZE)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return GenerationResult(
        image=image,
        backend="placeholder",
        model_label="联调占位（非 AI）",
        generation_ms=round(elapsed_ms, 1),
        version="placeholder",
        fingerprint="placeholder",
    )

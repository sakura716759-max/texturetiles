"""默认纹理生成器的适配层：界面只调用 generate_texture(material, seed, mode)。

默认后端 `src/a_model.py` 是成员 B 整合后的多尺度纹理生成器（文件名是合并
前遗留的兼容入口，并非成员 A 的参考实现）。后端必须暴露：

    generate_texture(material: str, seed: int, mode: str = "circular")

返回值可以是 PIL.Image、numpy.ndarray（H×W×3，uint8 或 0~1 浮点）或
带 "image" 键的字典。界面不关心后端用的是什么网络、权重叫什么名字。
在后端不可用或权重不匹配时，只允许返回带明确标记的程序化占位图，方便界面测试。
成员 A 的独立参考实现通过 `src/a_model_texturenet.py` 单独调用，不经过此处。
"""
from __future__ import annotations

import hashlib
import importlib
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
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
        """判断结果是否来自已训练模型，便于页面区分模型输出和程序占位图。"""
        return self.backend == "model"


_cache: dict[tuple[str, str, int, str], Image.Image] = {}
_cache_lock = threading.Lock()
_import_lock = threading.Lock()
_model_module = None
_import_error: str | None = None
_import_attempted = False


def _load_model_module():
    """只尝试导入一次默认后端，避免每次请求重复加载。"""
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
        except ModuleNotFoundError as exc:
            _import_error = f"缺少依赖 {exc.name}，请用项目环境启动"
        except Exception as exc:  # noqa: BLE001
            _import_error = f"{type(exc).__name__}: {exc}"
            _model_module = None
        return _model_module


def _model_for(material):
    """独立验证每种材质的权重，缺少一组时其余材质继续使用。"""
    module = _load_model_module()
    if module is None:
        return None, _import_error
    try:
        if hasattr(module, "validate_models"):
            module.validate_models(material)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return module, None


@lru_cache(maxsize=2)
def _sr_error(material) -> str | None:
    """高清权重是可选项，缺失或不兼容时原版仍能正常使用。"""
    try:
        from .super_resolution import load_sr
        load_sr(material)
    except FileNotFoundError:
        return f"缺少高清权重 models/{material}_sr4.pt"
    except Exception as exc:
        return f"高清模型加载失败（{type(exc).__name__}）"
    return None


def _version(module, material):
    """优先查询分材质的版本号，兼容仅提供全局版本常量的旧后端。"""
    if hasattr(module, "model_version"):
        return module.model_version(material)
    return str(getattr(module, "MODEL_VERSION", "a-model"))


def model_status(material=config.DEFAULT_MATERIAL) -> dict:
    """返回可供页面展示的模型接入状态。"""
    module, error = _model_for(material)
    available = module is not None
    device, device_name = None, None
    if available:
        label = getattr(module, "MODEL_LABEL", "多尺度卷积生成器")
        version = _version(module, material)
        if hasattr(module, "device_info"):
            device, device_name = module.device_info(material)
        note = "已接入两套训练权重，点击“三组对照”即可同时查看两版结果和参考图。"
    else:
        label = "未加载整合版模型"
        version = "placeholder" if material == "gravel" else "unavailable"
        note = f"当前使用程序化占位纹理（{error}）。" if material == "gravel" else str(error)
    sr_error = _sr_error(material) if available else "需要先加载两套生成器权重"
    return {
        "available": available,
        "device": device,
        "device_name": device_name,
        "hd_available": sr_error is None,
        "hd_error": sr_error,
        "label": label,
        "version": version,
        "note": note,
        "error": error,
    }


def _to_pil_image(value) -> Image.Image:
    """从字典、数组或 PIL 图像中取得 RGB 结果，统一像素范围并核对原生尺寸。"""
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


def _module_fingerprint(material) -> str:
    """把后端模块文件名/修改时间和版本号合成短指纹，用于刷新浏览器缓存。"""
    module = _load_model_module()
    version = _version(module, material) if module else "placeholder"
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
    size: int = config.IMAGE_SIZE,
) -> GenerationResult:
    """生成原生 128×128 贴图，可选用训练好的超分模型输出 512×512。

    优先调用默认后端的 generate_texture；没有模型时，只有 allow_placeholder=True
    才返回程序化占位图，并在 backend 中标记为 placeholder。
    """
    if type(size) is not int or size not in (config.IMAGE_SIZE, config.HD_SIZE):
        raise ValueError("输出尺寸仅支持 128 或 512")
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
    module, error = _model_for(material)
    if module is not None:
        cache_key = (material, mode, seed, _module_fingerprint(material))
        with _cache_lock:
            image = _cache.get(cache_key)
        if image is None:
            raw_result = module.generate_texture(material, seed, mode)
            image = _to_pil_image(raw_result)
            with _cache_lock:
                if len(_cache) > 128:
                    _cache.clear()
                _cache[cache_key] = image
        label = getattr(module, "MODEL_LABEL", "多尺度卷积生成器")
        version = _version(module, material)
        fingerprint = cache_key[-1]
        if size == config.HD_SIZE:
            if error := _sr_error(material):
                raise FileNotFoundError(error)
            from .super_resolution import enhance, sr_version
            image = enhance(image, seed, material)
            label += " + 4 倍超分辨率"
            version += "+" + sr_version(material)
            fingerprint += "-" + sr_version(material)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return GenerationResult(
            image=image.copy(),
            backend="model",
            model_label=label,
            generation_ms=round(elapsed_ms, 1),
            version=version,
            fingerprint=fingerprint,
        )

    if not allow_placeholder or size == config.HD_SIZE or material != "gravel":
        raise FileNotFoundError(error or "缺少生成器权重")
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

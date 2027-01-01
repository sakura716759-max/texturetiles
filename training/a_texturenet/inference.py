"""加载权重并按随机种子生成纹理。

成员 A 的参考入口是 ``src/a_model_texturenet.py``（当前界面默认使用 B 的
``src/a_model.py``，两者不要混淆）；本模块提供底层实现，也可以用下面的命令直接生成图片：

    from training.a_texturenet.inference import generate_texture

    img = generate_texture(material="gravel", seed=42, mode="circular")
    img.save("result.png")

这里不带 ``reference`` 参数，因为训练完成后的模型只依赖随机种子出图，
推理阶段不会读取参考照片。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .image_utils import tensor_to_pil
from .model import PADDING_MODES, GeneratorConfig, TextureGenerator, resolve_device, sample_noise


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "models"

# key: (weights 文件路径, 文件修改时间, 设备)
_MODEL_CACHE: dict[tuple[str, int, str], tuple[TextureGenerator, dict[str, Any], torch.device]] = {}
_MODEL_CACHE_LOCK = threading.RLock()


def weights_path_for(
    material: str,
    mode: str = "circular",
    weights_dir: str | Path | None = None,
) -> Path:
    """按材质子目录和填充模式拼出独立版模型的权重路径。"""
    if mode not in PADDING_MODES:
        raise ValueError(f"mode 只能是 {PADDING_MODES}，收到 {mode!r}")
    base = Path(weights_dir) if weights_dir is not None else DEFAULT_WEIGHTS_DIR
    return base / material / f"{mode}.pt"


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[TextureGenerator, dict[str, Any], torch.device]:
    """读取自己的 .pt 权重。返回 (model, checkpoint, torch_device)。

    注意：只应加载自己训练得到的或来源可信的 checkpoint。
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到模型权重：{path}")

    target_device = resolve_device(device) if isinstance(device, str) else device
    stat = path.stat()
    cache_key = (str(path), stat.st_mtime_ns, str(target_device))
    with _MODEL_CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"读取权重失败：{path}") from exc

        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(
                f"{path} 不是本项目保存的权重文件（缺少 state_dict）。"
            )

        if "generator_config" not in payload:
            raise ValueError(f"{path} 缺少 generator_config，无法恢复模型结构。")

        config = GeneratorConfig(**payload["generator_config"])
        model = TextureGenerator(config)
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
        if missing or unexpected:
            raise ValueError(
                f"权重与模型结构不一致：missing={missing}, unexpected={unexpected}"
            )

        model.to(target_device).eval()
        for param in model.parameters():
            param.requires_grad_(False)

        _MODEL_CACHE[cache_key] = (model, payload, target_device)
        return _MODEL_CACHE[cache_key]


def generate_from_checkpoint_tensor(
    checkpoint_path: str | Path,
    seed: int,
    *,
    device: str = "auto",
) -> torch.Tensor:
    """从任意权重文件生成一张图，返回范围 [-1,1] 的 (3,128,128) 张量。"""
    model, _payload, target_device = load_checkpoint(checkpoint_path, device)
    if not isinstance(seed, int):
        raise TypeError("seed 必须是整数")
    if seed < 0:
        raise ValueError("seed 必须是非负整数")
    noises = sample_noise(1, model.config, seed=seed, device=target_device)
    with torch.inference_mode():
        output = model(noises)
    return output[0].detach().cpu()


def generate_from_checkpoint(
    checkpoint_path: str | Path,
    seed: int,
    *,
    device: str = "auto",
) -> Image.Image:
    """从指定检查点按种子生成纹理，并将输出张量转换为 PIL 图像。"""
    return tensor_to_pil(generate_from_checkpoint_tensor(checkpoint_path, seed, device=device))


def generate_tensor(
    material: str,
    seed: int,
    mode: str = "circular",
    *,
    weights_dir: str | Path | None = None,
    device: str = "auto",
) -> torch.Tensor:
    """根据材质和填充模式定位权重，返回指定种子的纹理张量。"""
    checkpoint = weights_path_for(material, mode, weights_dir)
    return generate_from_checkpoint_tensor(checkpoint, seed, device=device)


def generate_texture(
    material: str,
    seed: int,
    mode: str = "circular",
    *,
    weights_dir: str | Path | None = None,
    device: str = "auto",
) -> Image.Image:
    """按材质、随机种子和填充模式生成一张 128×128 RGB 纹理。

    参数
    ----
    material   : 材质名，当前为 "gravel"
    seed       : 随机种子；同一种子 + 同一权重 = 同一张图
    mode       : "circular"（循环填充参考版）或 "zeros"（普通零填充基线）
    weights_dir: 权重根目录，默认是仓库的 models/（结构 models/{material}/{mode}.pt）
    device     : "cpu" / "cuda" / "auto"

    示例：
        from training.a_texturenet.inference import generate_texture
        image = generate_texture("gravel", 2026, "zeros")
        image.save("gravel_seed2026.png")
    """
    prefix = weights_path_for(material, mode, weights_dir)
    if not prefix.exists():
        raise FileNotFoundError(
            f"没有找到 {material!r} 的 {mode!r} 模型：{prefix}\n"
            "请先运行 training/a_texturenet/train.py，"
            "或确认 material / mode / weights_dir 是否正确。"
        )
    return generate_from_checkpoint(prefix, seed, device=device)

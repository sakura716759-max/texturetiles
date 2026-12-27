"""当前界面默认的整合版生成器，支持灰度碎石与彩色草地。

文件名 ``a_model.py`` 是合并前遗留的兼容入口，当前实现来自成员 B 的整合版；
成员 A 的独立参考实现位于 ``src.a_model_texturenet``，不要与这里混淆。
推理时无需 torchvision、VGG 或网络连接。
"""
from functools import lru_cache

import torch
from PIL import Image

from .config import MATERIALS, MODEL_DIR, MODES, SEED_MAX
from .generator import Generator, VERSION, seed_noise, to_image
from .hashing import sha256_file

MODEL_LABEL = "多尺度卷积生成器"
MODEL_VERSION = VERSION


def checkpoint(mode, material="gravel"):
    if mode not in MODES:
        raise ValueError("无效的填充模式")
    if material not in MATERIALS or MATERIALS[material]["status"] != "ready":
        raise ValueError("不支持的材质")
    return MODEL_DIR / f"{material}_{mode}.pt"


def check_pair(first, second):
    if first != second:
        raise ValueError("训练参数或参考图不一致，请使用相同设置重新训练两版模型")


@lru_cache(maxsize=4)
def load_model(mode, material="gravel"):
    path = checkpoint(mode, material)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 models/{path.name}，请解压权重或执行 python -m training.train --material {material}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    settings = data["settings"]
    if data["mode"] != mode or settings["version"] != model_version(material):
        raise ValueError(f"{path.name} 的填充方式或版本不匹配")
    if settings["reference_sha256"] != sha256_file(MATERIALS[material]["processed"]):
        raise ValueError("训练图与权重记录不匹配，请用当前参考图重新训练")
    net = Generator(mode, settings["grayscale"])
    net.load_state_dict(data["state_dict"])
    return net.eval(), settings


def model_version(material):
    return VERSION if material == "gravel" else f"{material}-v1"


def validate_models(material="gravel"):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    check_pair(load_model("zeros", material)[1], load_model("circular", material)[1])


@torch.inference_mode()
def generate_texture(material: str, seed: int, mode: str = "circular") -> Image.Image:
    if type(seed) is not int or not 0 <= seed <= SEED_MAX:
        raise ValueError("需要 32 位无符号整数种子")
    net, _ = load_model(mode, material)
    return to_image(net(seed_noise(seed)))

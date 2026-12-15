# 模型对接约定（C ↔ A）

## 1. 最小接口

成员 A 在 `src/a_model.py` 暴露：

```python
generate_texture(material, seed, mode) -> 128×128 RGB image
```

只要这个函数可用，C 的页面、3×3 平铺、接缝检查和 PNG 导出都不需要改动。

## 2. 调用链

```
浏览器
  └─ POST /api/generate {material, seed, mode}
       └─ src/inference.py::generate_texture()
            └─ src/a_model.py::generate_texture(material, seed, mode)
                 └─ A 的生成器 + 权重
       └─ src/texture_ops.py::tile_texture() / rotate_half()
            └─ 单图、3×3 平铺、接缝居中图
```

## 3. 返回类型兼容

适配层接受：

- `PIL.Image.Image`（推荐）；
- `numpy.ndarray`，形状 `(128, 128, 3)`，`uint8` 或 0~1 浮点；
- `{"image": ...}` 字典。

尺寸不是 128×128、通道不是 3、类型不支持时，接口会返回错误，不会悄悄拉伸或改成别的尺寸。

## 4. 推荐的 A 文件模板

```python
from pathlib import Path
import torch
from PIL import Image

MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"

_MODEL_DIR = Path(__file__).resolve().parent.parent / "weights"
_CACHE = {}


def _load(mode: str):
    if mode not in _CACHE:
        # 这里换成 A 自己的网络和权重加载方式
        ...
    return _CACHE[mode]


def generate_texture(material: str, seed: int, mode: str = "circular") -> Image.Image:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load(mode).to(device).eval()
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, 8, 16, 16, generator=generator).to(device)
    with torch.no_grad():
        image = model(noise).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((image * 255).round().astype("uint8"), mode="RGB")
```

这只是接口示例，不代表 A 的最终网络结构。A 应按自己的训练脚本调整 `_load`、噪声维度和输入输出。

## 5. 联调检查清单

- [ ] 同一种子连续生成两次，逐像素一致；
- [ ] 相邻种子输出有变化，不是几乎同一张图；
- [ ] `zeros` 和 `circular` 都能生成；
- [ ] 返回 128×128 RGB；
- [ ] 页面显示“A 模型已接入”；
- [ ] 3×3 平铺与 PNG 导出正常；
- [ ] A 模型版本号写进 `MODEL_VERSION`，方便报告和图注对应。

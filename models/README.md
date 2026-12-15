# 模型接入说明

本目录不包含成员 A 的正式权重，也不把任何“联调占位图”伪装成 AI 结果。
成员 A 完成后，把推理入口文件放到 `src/a_model.py`，界面会自动从
“联调占位”切换为“A 模型已接入”，不需要改前端代码。

## A 需要提供的 Python 接口

```python
# src/a_model.py
from PIL import Image

MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"


def generate_texture(material: str, seed: int, mode: str = "circular") -> Image.Image:
    """返回 128×128 的 RGB 图像。"""
    ...
```

约束：

- `material` 目前只有 `"gravel"`；
- `seed` 为 0 ~ 4294967295 的整数，同一种子应可复现；
- `mode` 为 `"circular"`（循环填充）或 `"zeros"`（普通零填充）；
- 返回 `PIL.Image`、`numpy.ndarray`（H×W×3）或 `{"image": ...}` 均可；
- 输出必须固定为 128×128、RGB；
- 模型文件名和网络结构由 A 自己决定，C 的适配层不依赖具体权重命名。

## 为什么不是 C 直接写死权重文件

分工里“模型训练和基础权重”由 A 负责，C 只负责数据与交互。C 对 A 的要求
收敛为一个函数签名，这样两边可以并行：C 用明确的占位纹理测试界面，
A 交付时只需替换 `src/a_model.py` 和权重，不影响数据、界面、平铺和导出逻辑。

## A 未交付时如何自测

```powershell
python app.py --port 8501 --no-open
```

页面顶部会显示“未接入成员 A 的模型”，并提示当前为程序化占位。
这不是系统最终效果；功能测试只验证界面、接口、平铺和导出链路是否可用。

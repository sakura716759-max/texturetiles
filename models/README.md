# 模型接入说明

成员 A 的模型已经接入：`src/a_model.py` 提供界面需要的生成函数，权重位于本目录的
`gravel/` 下。页面会自动从“联调占位”切换为“A 模型已接入”，不需要改前端代码。

## 当前权重

| 文件 | 用途 | 说明 |
|---|---|---|
| `gravel/zeros.pt` | 普通零填充基线 | 600 步训练，61,571 个参数 |
| `gravel/circular.pt` | 循环填充参考版 | 与基线同参考图、同 seed、同设置，供 B 对接和复核 |

每个文件约 0.25 MB。它们是仓库中**唯一被显式纳入版本控制的模型权重**，因为演示界面
直接运行离不开它们；其他训练检查点仍由 `.gitignore` 忽略。权重由
`training/a_texturenet/train.py` 保存，训练说明和结果见 `training/README.md`。

## A 提供的 Python 接口

```python
# src/a_model.py
from PIL import Image

MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"


def generate_texture(material: str, seed: int, mode: str = "circular") -> Image.Image:
    """返回 128×128 的 RGB 图像。"""
```

约束与实际行为：

- `material` 目前只有 `"gravel"`；
- `seed` 为 0 ~ 4294967295 的整数，同一种子可复现；
- `mode` 为 `"circular"`（循环填充参考版）或 `"zeros"`（普通零填充基线）；
- 返回 `PIL.Image`，输出固定为 128×128、RGB；
- 推理只读取本目录的生成器权重，不读取参考照片，也不加载 VGG16；
- 模型文件、网络结构和权重命名由 A 自己维护，C 的适配层只依赖函数签名和返回值。

详细的适配层调用链、缓存和联调检查见 `docs/model_integration.md`。

## 重新训练与参考图替换

把权重换成新版本：

```powershell
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600
python -m training.a_texturenet.train --material gravel --padding-mode circular --steps 600
```

默认输出到 `models/gravel/`。首次训练需要 torchvision 下载约 528 MB 的 VGG16 预训练权重；
只运行界面做推理不需要 VGG16。

当前两个权重都是用 `data/reference/gravel_reference.jpg` 训练的。该图是公开 CC0 开发联调图，
不是组内自拍；正式提交前如果替换了参考图，必须让 A 用新图重新训练两个模式并更新权重，
否则界面左侧的参考照片和右侧的 AI 结果会来自不同素材。循环填充的最终接缝实验结论由成员 B
完成，A 的 `circular` 权重只提供对照起点。

## A 未交付或权重缺失时如何自测

只有当 `src/a_model.py` 或对应权重被删除时，适配层才会回退到程序化占位：

```powershell
python app.py --port 8501 --no-open
```

此时页面顶部会显示“未接入成员 A 的模型”，并明确标记当前为程序化占位。这不是系统最终效果；
功能测试仍可验证界面、接口、平铺和导出链路。

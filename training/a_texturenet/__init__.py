"""小型卷积纹理生成器（成员 A）。

模块：
- model.py     生成器结构、多尺度噪声、设备选择
- losses.py    冻结的 VGG16 与 Gram 纹理损失
- data.py      参考图随机裁剪
- train.py     训练入口
- inference.py 加载权重并按随机种子生成
- generate.py  命令行生成单图 / 平铺预览
"""

import os

# 某些 Windows 环境同时加载 PyTorch 与 torchvision 的 OpenMP 运行库时会出现
# "OMP: Error #15"。本项目的训练和推理流程不依赖两份 OpenMP 同时工作，
# 使用官方提示的兼容开关；不会覆盖外部已设置的值。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "1.0.0"

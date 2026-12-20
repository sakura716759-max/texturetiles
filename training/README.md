# 成员 A：纹理生成模型

本目录是成员 A 的模型、训练代码和实验记录。模型已经接入 C 的界面，入口是仓库根目录的
`src/a_model.py`；当前第一版只支持灰色碎石，输出固定为 128×128 RGB。答辩讲法和报告分工另见
`docs/member_a_defense.md`。

## 1. 交付物

| 内容 | 位置 |
|---|---|
| 生成入口 | `src/a_model.py` |
| 生成器与噪声 | `training/a_texturenet/model.py` |
| VGG16 + Gram 损失 | `training/a_texturenet/losses.py` |
| 训练脚本 | `training/a_texturenet/train.py` |
| 推理与命令行生成 | `training/a_texturenet/inference.py`、`generate.py` |
| 普通零填充权重 | `models/gravel/zeros.pt` |
| 循环填充参考权重 | `models/gravel/circular.pt` |
| 训练过程与对照图 | `training/records/` |
| 自检 | `training/a_texturenet/verify.py` |

两个权重各约 0.25 MB，已通过 `.gitignore` 例外随仓库提供，克隆后即可让界面显示真实模型结果。
C 的数据预处理产物 `data/processed/gravel_128.png` 仍用于质检和展示；A 的训练代码默认从
512×512 原始参考图随机裁 128×128 小块，以增加训练样本的多样性。

## 2. 训练结果

参考图：`data/reference/gravel_reference.jpg`（512×512，当前公开 CC0 联调图，不是组内自拍）。
两个模式均使用相同参考图、同一步数、同一 batch、同一学习率、同一随机种子（1234）和相同
数据增强设置，只切换 `--padding-mode`。

| 模式 | 权重 | 训练步数 | 最后一步 loss | 本机 CPU 耗时 |
|---|---|---:|---:|---:|
| 普通零填充（基线） | `models/gravel/zeros.pt` | 600 | 0.229 | 约 7 分 06 秒 |
| 循环填充（参考版） | `models/gravel/circular.pt` | 600 | 0.244 | 约 8 分 31 秒 |

训练前 1 步的 loss 分别约为 9.08 和 10.05；训练曲线见
`records/gravel_zeros/loss_curve.png` 和 `records/gravel_circular/loss_curve.png`。
由于每一步的参考裁剪、生成的噪声都不同，单步 loss 有波动，不能只比较某个时刻的数值。
这两个 loss 只用于说明优化过程，不是“接缝好坏”或人眼质量的直接指标。

普通版训练前 / 中 / 后（相同 4 个随机种子）：

![普通版训练过程](records/training_evolution_zeros.png)

用最终普通版权重生成的 4 张单图：

![普通版单图](records/singles_zeros.png)

## 3. 网络结构

生成器是一个小型卷积神经网络，可训练参数 61,571 个。

输入为同一随机种子产生的多尺度噪声：

| 尺度 | 形状 |
|---|---|
| 基础噪声 | 6 × 16 × 16 |
| 上采样层 1 | 4 × 32 × 32 |
| 上采样层 2 | 4 × 64 × 64 |
| 上采样层 3 | 4 × 128 × 128 |

共 `6×16×16 + 4×32×32 + 4×64×64 + 4×128×128 = 87,552` 个随机数。

```text
16×16 噪声
  → Conv3×3 + ReLU
  → 最近邻 2 倍上采样 + 拼接 32×32 噪声 → 两层 Conv3×3 + ReLU
  → 最近邻 2 倍上采样 + 拼接 64×64 噪声 → 两层 Conv3×3 + ReLU
  → 最近邻 2 倍上采样 + 拼接 128×128 噪声 → 两层 Conv3×3 + ReLU
  → Conv3×3 + tanh → 128×128 RGB
```

- 隐藏通道数为 32；
- 所有生成卷积层共享同一个 `padding_mode`；
- `padding_mode="zeros"` 是普通零填充基线；`padding_mode="circular"` 是循环填充参考实现；
- 推理时只执行前向网络，不需要参考照片，也不需要 VGG16。

## 4. 纹理损失

训练使用 torchvision 的 ImageNet 预训练 VGG16 作为特征提取器。**VGG16 参数全部冻结**，
只提供纹理统计特征；反向传播只更新生成器。

取 `relu1_2`、`relu2_2`、`relu3_3`、`relu4_3` 四层特征。对形状为 `C × H × W` 的特征图：

```text
G = F Fᵀ / (C · H · W)
```

生成图和参考裁剪图分别计算四层 Gram 矩阵，按层求均方误差后求和，再乘以 `1e4`：

```text
L = 1e4 × Σ_l w_l × MSE(G_l(generated), G_l(reference))
```

本实现四层权重都取 1.0。Gram 矩阵统计的是不同视觉特征共同出现的程度，允许石子位置变化，
因此比逐像素误差更适合“同一材质的新样本”这个目标；它不要求为每组噪声准备一张唯一的标准答案。

## 5. 训练设置

| 项目 | 值 |
|---|---|
| 参考图 | `data/reference/gravel_reference.jpg`，512×512 |
| 训练裁剪 | 每个 step 从参考图随机取 128×128 小块，可随机水平/垂直翻转 |
| 训练步数 | 600 步 |
| batch size | 4 |
| 优化器 | Adam，初始学习率 1e-3，余弦退火到 1e-4 |
| 梯度裁剪 | 1.0 |
| 随机种子 | 1234（数据裁剪 RNG 在脚本内另用 `seed + 17`） |
| 设备 | 本机 CPU；脚本支持 CUDA |
| 生成器参数 | 61,571 |
| 填充模式切换 | `--padding-mode zeros` / `--padding-mode circular` |

说明：训练时的随机裁剪与翻转是 A 的训练增强，不是 C 对参考图的预处理；C 的预处理只做
质检、中心裁剪、LANCZOS 缩放和格式转换。两种填充模式必须保持完全相同的训练设置，才能把
差异归因于边界处理。A 已验证在同一 seed 下，两种模式的初始参数、噪声序列和参考裁剪序列一致。
如果不希望使用翻转，可以加 `--no-flips`。

## 6. 复现训练

在仓库根目录执行。首次训练需要 torchvision 下载约 528 MB 的 VGG16 ImageNet 权重；
只使用现有权重运行界面时不需要下载。训练脚本生成损失曲线时需要 Matplotlib，已写入
`requirements.txt`。

```powershell
# 普通零填充基线
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600

# 循环填充参考版（除 padding-mode 外保持同样设置）
python -m training.a_texturenet.train --material gravel --padding-mode circular --steps 600
```

默认路径：

- 权重：`models/gravel/zeros.pt` 或 `models/gravel/circular.pt`；
- 运行记录：`results/training/{material}_{mode}/`（`results/` 不入库）；
- 本仓库固定的训练证据已经在 `training/records/`，可用下面命令重新生成同位置的过程图和曲线：

```powershell
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600 `
  --weights models/gravel/zeros.pt --run-dir training/records/gravel_zeros
```

## 7. 生成与调用

界面通过 `src/a_model.py` 调用：

```python
from src.a_model import generate_texture

image = generate_texture("gravel", 2026, "circular")  # PIL.Image, 128x128 RGB
image = generate_texture("gravel", 2026, "zeros")
```

- 同一种子 + 同一权重得到同一张图；
- 种子范围是 0 ~ 4294967295；
- 当前只支持 `material="gravel"`；
- `zeros` 与 `circular` 都返回 128×128 RGB；
- 推理不依赖参考图或 VGG16，也不使用网络连接。

也可以直接使用命令行（输出到不入库的 `results/a_samples/`）：

```powershell
python -m training.a_texturenet.generate --material gravel --mode circular --seeds 0 1 2 3 --tile 3 --sheet
python -m training.a_texturenet.verify
```

## 8. 验证记录

- A 自检：`python -m training.a_texturenet.verify`，两个模式全部通过（同种子逐像素一致、
  异种子不同、尺寸 128×128 RGB、3×3 平铺 384×384）；
- 仓库自动化测试：A 接入后 `python tests/run_tests.py`，**27/27 通过**（C 原有 21 项 + A 新增
  6 项模型接入测试）；
- 浏览器按钮自测：用无头 Edge 加载真实界面，**11/11 通过**，页面状态显示“A 模型已接入”；
- 适配层缓存修复：接入真实模型后，重复请求相同 `(material, seed, mode)` 命中缓存时，
  `src/inference.py` 原先没有给 `image` 赋值，会抛出 `UnboundLocalError` 并返回 500；
  已补上缓存命中分支，测试覆盖了该路径。

## 9. 限制与后续工作

- 当前参考图是公开 CC0 联调图，不是组内自拍。正式提交前如果替换参考图，必须重新训练两个
  模式并更新 `models/gravel/`，再重跑测试和截图；否则左侧参考照片和右侧 AI 结果来自不同素材。
- 当前只训练了灰色碎石，输出固定为 128×128。小模型在 600 步后能生成灰色石子纹理，但
  石子尺度、棱角等细节与参考仍有肉眼可见的差异，这是当前模型容量、训练步数和纹理损失的
  局限，不影响它验证完整的“参考图 → VGG Gram 训练 → 换种子生成”流程。
- 循环填充版只是参考实现；它是否改善接缝、哪些材质改善明显，需要成员 B 用接缝指标、三组
  对照、隐藏方案评价和失败案例来回答，不能仅凭 A 的训练 loss 下结论。
- C 的旧报告/PPT 里的生成区截图还是接入前的占位图，合稿前需要按真实模型重新截图并更新。
- 参考图一旦替换为自拍图，A 需要重训权重，B 需要重跑实验；这些步骤不能只改界面上的图片。

## 10. 参考来源

1. Ulyanov et al. *Texture Networks: Feed-forward Synthesis of Textures and Stylized Images*, ICML 2016.  
   <https://proceedings.mlr.press/v48/ulyanov16.html>
2. Gatys et al. *Image Style Transfer Using Convolutional Neural Networks*, CVPR 2016.  
   <https://doi.org/10.1109/CVPR.2016.265>
3. Simonyan & Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015.  
   <https://arxiv.org/abs/1409.1556>
4. 参考图来源：scikit-image `data.gravel()`，原始来源 CC0Textures *Gravel04*，CC0 1.0；  
   详见 `data/reference/CREDITS.md` 与 `data/data_sources.csv`。
5. PyTorch `Conv2d` 文档（`padding_mode="circular"`）：  
   <https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html>

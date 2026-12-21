# TextureTiles

**基于卷积神经网络的可平铺游戏地表纹理生成系统**  
人工智能导论自主实验第 4 题，灰色碎石版本。

## 下载

- [完整提交包](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-v1.0.0.zip) 包含源码、两套权重、实验结果、报告和演示文稿。
- 已克隆仓库的同学只需下载 [两套生成器权重](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip)，解压至项目根目录，使两个 `.pt` 文件直接位于 `models/` 下。
- [版本说明与 SHA-256 校验值](https://github.com/sakura716759-max/texturetiles/releases/tag/v1.0.0)。GitHub 自动生成的 Source code 压缩包不包含权重。

## 现场演示

在本机双击 [启动演示.cmd](启动演示.cmd)。启动器会在项目和上级目录寻找虚拟环境并检查两份权重，随后打开 [本地界面](http://127.0.0.1:8501/)。关闭终端或按 Ctrl+C 停止服务。

1. 在“生成预览”中选择循环填充，输入 2026，查看参考图、AI 单图和 3 × 3 平铺预览。可通过“换一个”改变随机种子。
2. 选择“三组对照”，同时查看裁剪、普通版、循环版。切换“接缝居中”检查十字位置。再试 [种子 2030 的反例](http://127.0.0.1:8501/?compare=1&seed=2030)。
3. “导出 PNG”保存当前选中的填充版本，大小 128 × 128，RGB。平移检查不改变导出的单图。

![三组对照，种子 2026](report/figures/model_compare.png)

## 换电脑运行

先完整解压提交包。提交包包含两份训练好的生成器权重。Git 忽略 .pt 文件，单独克隆源代码时需另取权重放入 models/ 或重新训练。推理只需 Python、NumPy、Pillow 和 PyTorch，支持 CPU 离线运行。无需下载 VGG。安装依赖时需要网络。

推荐 Python 3.11 至 3.13 的 64 位版本。在本目录运行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

端口占用时可加 `--port 8510`。若使用原始 `app.py` 且未正确载入两份权重，仍保留 C 的占位模式和明确提示，三组对照不可用。正式演示请确认页面显示“模型已就绪”。

## 重现实验

实现基于仓库提交 9cf6f7b。训练实测环境为 Windows、Python 3.13.0、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 2.4.4、Pillow 12.2.0 和 RTX 4060 Laptop GPU。切换设备或底层库时浮点结果可能略有不同。

下列命令在项目根目录执行，python 指安装依赖的解释器。本机直接运行 `..\.venv\Scripts\Activate.ps1` 可激活上一级虚拟环境，也可将 python 替换成 `..\.venv\Scripts\python.exe`。本机的预训练缓存位于上一级 torch-home 目录，可以设置 `$env:TORCH_HOME=(Resolve-Path ..\torch-home).Path`。其他电脑上首次训练或开启 --vgg 评估时，torchvision 会从官方站点下载约 528 MiB 的 VGG16。

```powershell
# 核对真实权重和自动化测试
python -c "from src.a_model import validate_models; validate_models()"
python tests/run_tests.py

# 查看现有结果无需重跑。以下命令会更新同名训练记录、权重、实验表或图，请在项目副本上复现。
python -m training.train --mode both --steps 2000 --seed 716 --batch 4 --lr 0.002
python -m experiments.evaluate --vgg
python -m experiments.figures
```

两组共用一个训练入口，可以单独指定 `--mode zeros` 或 `--mode circular`。首次训练前仓库已提供 128 × 128 目标。若更换照片，先保留原实验副本，更新来源清单、界面来源信息和参考图，再运行 `python -m src.data_prep --fixtures`，重训两版并重新评估。仅运行 `python -m experiments.evaluate` 不需要 VGG，但生成的表中没有 Gram 列。替换权重后重启应用。

## 怎样解读结果

同一参考图、初始化、训练噪声、网络规模和优化设置。两版分别训练 2,000 步，九个 3 × 3 卷积的填充方式是唯一设计变量。A/B/C 在下表中指实验组。

| 方案 | 张数 | 左右跨缝 / 内部色差 | 上下跨缝 / 内部色差 | 接缝偏差均值 | 亮度标准差 | 跨种子 MAE |
|---|---:|---:|---:|---:|---:|---:|
| A 直接裁剪后缩放 | 1 | 34.76 / 25.77 | 41.55 / 26.60 | 0.4555 | 33.56 | 不适用 |
| B 普通零填充 | 32 | 29.04 / 26.26 | 22.41 / 27.25 | 0.1422 | 33.34 | 37.52 |
| C 循环填充 | 32 | 24.84 / 26.17 | 26.91 / 26.96 | 0.0797 | 33.51 | 37.77 |

按单图计算两个方向的跨缝平均绝对色差与同方向内部平均绝对色差之比，再取两个比值离 1 的绝对距离的平均值。内部色差为零时不评分。先逐图计算，后按种子取均值。固定推理种子 2026–2057，循环版 26/32 次偏差更低，平均下降约 44.0%。种子 2030 的偏差从 0.0557 上升到 0.1519。平均 Gram 误差普通版 0.0109，循环版 0.0117。边界改善与纹理匹配是两个维度。

结果只覆盖一张 CC0 公开碎石图和一对训练权重。采样 32 次不能替代独立重训。尚未收集人工评分。[盲评文件夹](experiments/survey/)中含 11 组匿名单图、平铺图和空白评分表，只将此目录复制给评分者，答案在外层 survey_key.csv。保存填好的表时另起文件名。

## 成员 A 的独立参考实现

仓库同时保留了成员 A 的独立纹理生成器实现（来源提交 `feature/model-a` / `bfa253d`）。它与当前界面默认模型是**两套并行实现**，不要混淆：

| 项目 | 当前界面默认（B 整合版） | A 的独立参考实现 |
|---|---|---|
| 入口 | `src/a_model.py` | `src/a_model_texturenet.py` |
| 生成器 | `src/generator.py`，70,249 个参数 | `training/a_texturenet/`，61,571 个参数 |
| 训练 | `training/train.py`，2,000 步 | `training/a_texturenet/train.py`，600 步 |
| 权重 | `models/gravel_{zeros,circular}.pt`，从 v1.0.0 Release 获取 | `models/gravel/{zeros,circular}.pt`，**不随仓库提交** |
| 作用 | 界面、三组对照、32 种子实验与小组报告 | 保留 A 的训练流程、训练记录、答辩材料和并行参考 |

A 的训练记录在 `training/records/`，答辩提纲在 `docs/member_a_defense.md`，完整技术说明在 `training/README.md`。A 的参考入口需要先训练或从 A 处取得两份 `.pt` 权重；没有权重时 `tests/test_a_model.py` 会跳过，而不是伪装通过。A 的参考实现不参与当前界面默认推理，也不替代 B 的接缝实验结论。

合并后的完整测试套件为 `python tests/run_tests.py`：共 35 项，其中整合版 30 项通过；A 的 5 项参考测试在没有 A 权重时跳过，临时放入 A 的两份权重后可以全部运行通过。

## 项目索引

| 内容 | 位置 |
|---|---|
| 数据出处和质检 | [数据清单](data/data_sources.csv)、[质检](data/preprocessing_report.md)、[处理脚本](src/data_prep.py) |
| 模型和训练（默认） | [生成器](src/generator.py)、[损失](training/loss.py)、[训练](training/train.py)、[权重约定](models/README.md) |
| A 的独立参考实现 | [入口](src/a_model_texturenet.py)、[训练说明](training/README.md)、[训练记录](training/records/README.md)、[答辩提纲](docs/member_a_defense.md) |
| 组长的评估与集成 | [接缝指标](src/seam_metrics.py)、[评估脚本](experiments/evaluate.py)、[接口](src/server.py)、[前端](web/app.js) |
| 训练记录与输出 | [完整日志和快照](experiments/training/)、[损失曲线](experiments/loss.png)、[样本](experiments/samples/) |
| 数值证据 | [逐图表](experiments/metrics.csv)、[汇总](experiments/summary.json)、[配对曲线](experiments/paired.png) |
| 验收 | [30 项整合版自动化测试](experiments/tests.txt)、[11 项浏览器自测](experiments/browser_tests.json)、[在线自测入口](http://127.0.0.1:8501/static/browser_selftest.html)；A 的参考测试需额外权重 |
| 小组材料 | [实验报告](report/小组实验报告.docx)、[答辩演示](presentation/小组答辩.pptx)、[演示流程](docs/demo_script.md)、[答辩问答](docs/defense_qa.md) |

成员 C 原始独立报告与幻灯片保留在开发仓库供追溯。原截图来自占位阶段，提交包采用真实模型的整合版。

方法参考 [Texture Networks, ICML 2016](https://proceedings.mlr.press/v48/ulyanov16.html) 与 [Texture Synthesis Using Convolutional Neural Networks, NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/a5e00132373a7031000fd987a3c9f87b-Abstract.html)。数据来自 [scikit-image gravel](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel)，原始来源 CC0Textures Gravel04。未使用组内自拍照片。

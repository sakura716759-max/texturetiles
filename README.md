# TextureTiles

**基于卷积神经网络的可平铺游戏地表纹理生成系统**  
人工智能导论自主实验第 4 题，当前公开版本为灰色碎石。

## 项目信息

| 项目 | 说明 |
|---|---|
| 题目 | 可平铺游戏地表纹理生成系统（灰色碎石） |
| 课程 | 人工智能导论 · 自主实验 |
| 当前版本 | `1.0.0`；`v1.0.0` 标签和 Release 保存的是早期课程交付快照 |
| 参与分工 | 三人课程小组，按成员 A / B / C 分工；仓库由项目维护者统一维护 |
| 核心能力 | 从参考碎石图训练两版生成器，按种子生成 128 × 128 RGB 贴图，提供 3 × 3 平铺、接缝居中、三组对照与 PNG 导出 |
| 当前边界 | 只验证一张 CC0 公开碎石图；第二版草地、沙土尚未开放；人工盲评尚未收集 |
| 许可 | 参考纹理为 CC0，见[来源与许可](data/reference/CREDITS.md)；仓库代码的许可证尚未确定，见文末“仍需确认” |

## 目录结构

```text
texturetiles/
├── app.py                 # 本地网页服务入口（--host / --port / --no-open）
├── 启动演示.cmd           # Windows 一键检查权重并启动
├── requirements.txt      # 应用、训练、实验和绘图的核心依赖
├── requirements-tools.txt# 仅重新生成历史报告材料时需要的可选依赖
├── src/                  # 核心代码
│   ├── config.py         # 路径、默认值、材质和模式配置
│   ├── a_model.py        # 默认整合版生成器（名称是历史兼容入口）
│   ├── generator.py      # 默认生成器网络与噪声采样
│   ├── inference.py      # 后端适配、结果缓存、占位回退与状态
│   ├── server.py         # 标准库 HTTP 服务、生成/导出接口
│   ├── texture_ops.py    # 平铺、循环平移、PNG 保存
│   ├── seam_metrics.py   # 接缝偏差指标
│   ├── data_prep.py      # 参考图质检与预处理
│   ├── a_model_texturenet.py # 成员 A 的独立参考入口
│   └── ...               # procedural.py、hashing.py、__init__.py
├── training/             # 默认模型训练（train.py、loss.py）
│   ├── a_texturenet/     # 成员 A 的独立参考实现与训练
│   └── records/          # A 的静态训练记录和对照图
├── experiments/          # 默认模型的评估脚本、训练日志、样本、盲评材料与结果表
├── data/                 # 参考图、预处理图、来源清单、质检报告
├── models/               # 权重约定与说明；权重文件按约定不入 Git
├── docs/                 # 结构、配置、集成接口、演示与答辩说明
├── tests/                # unittest 自动化测试、退化测试图与历史测试记录
├── web/                  # 原生 HTML/CSS/JS 界面和浏览器自测页
├── tools/                # 历史报告生成工具与当前项目打包工具
├── report/               # 小组报告、成员 C 原始章节与图表
├── presentation/         # 小组答辩与成员 C 原始演示
├── results/              # 运行时输出（不入 Git，本地运行时自动创建）
└── 历史发布材料见 GitHub Releases
```

为什么保留两套模型、哪些文件看起来重复但不能删除，见[项目结构与维护说明](docs/architecture.md)。

## 获取代码、数据与权重

- [完整提交包 v1.0.0](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-v1.0.0.zip) 是早期课程交付快照，包含当时版本的源码、两套默认权重、实验结果、报告和演示文稿；最新整理后的源码以本仓库 `main` 分支为准。
- 已克隆仓库时，下载 [两套默认生成器权重](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip)，解压至项目根目录，使 `gravel_zeros.pt`、`gravel_circular.pt` 直接位于 `models/` 下。
- [版本说明与 SHA-256](https://github.com/sakura716759-max/texturetiles/releases/tag/v1.0.0)。GitHub 自动生成的 Source code 压缩包不含权重；仓库按 `.gitignore` 约定也不提交 `.pt`。
- 参考图、预处理图、实验表和报告已随 Git 提交。成员 A 的独立参考权重是另一组文件，同样不入库，见下文。

## 本地运行

### Windows 现场演示

在本机双击 [启动演示.cmd](启动演示.cmd)。脚本会优先寻找项目和上级目录的虚拟环境，先核对默认两套权重及参考图哈希，再打开 [本地界面](http://127.0.0.1:8501/)。关闭终端或按 `Ctrl+C` 停止服务。权重缺失时启动器会直接提示并退出；若直接运行 `python app.py`，页面会醒目显示“联调占位”，不能作为 AI 结果展示。

1. 在“生成预览”中选择循环填充，输入 `2026`，查看参考图、AI 单图和 3 × 3 平铺预览。点击“换一个”可改变随机种子。
2. 选择“三组对照”，同时查看裁剪、普通版、循环版。切换“接缝居中”检查十字位置；再试[种子 2030 的反例](http://127.0.0.1:8501/?compare=1&seed=2030)。
3. “导出 PNG”保存当前选中的填充版本，大小 128 × 128、RGB。平移检查不改变导出的单图。

![三组对照，种子 2026](report/figures/model_compare.png)

### 手动启动与换电脑运行

推荐 Python 3.11 至 3.13 的 64 位版本。在本目录运行以下 PowerShell 命令：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

`app.py` 还支持 `--port 8510`、`--host 127.0.0.1`、`--no-open`。默认只监听回环地址，适合本地演示；完整参数、依赖、路径与权重配置见[配置说明](docs/configuration.md)。

推理需要 Python、NumPy、Pillow 和 PyTorch，训练好的默认权重准备好后可断网、用 CPU 推理；安装依赖、首次训练或开启 VGG 评估时需要相应网络。默认权重与参考图不匹配、版本不符或缺少依赖时，界面不会冒充 AI 输出。成员 A 参考入口缺权重时会明确报错，不回退到占位图。

## 两套模型不要混淆

仓库保留成员 A 的独立纹理生成器作为参考实现；它与当前界面默认模型是**两套并行实现**，没有合并网络或权重：

| 项目 | 当前界面默认（B 整合版） | A 的独立参考实现 |
|---|---|---|
| 入口 | `src/a_model.py`（历史文件名，保留兼容） | `src/a_model_texturenet.py` |
| 生成器 | `src/generator.py`，70,249 个参数 | `training/a_texturenet/`，61,571 个参数 |
| 训练 | `training/train.py`，2,000 步 | `training/a_texturenet/train.py`，600 步 |
| 权重 | `models/gravel_{zeros,circular}.pt`，从 v1.0.0 权重 Release 获取 | `models/gravel/{zeros,circular}.pt`，不随仓库提交 |
| 作用 | 界面、三组对照、32 种子实验与小组报告 | 保留 A 的训练流程、训练记录、答辩材料和并行参考 |

A 的训练记录在 `training/records/`，答辩提纲在 `docs/member_a_defense.md`，完整技术说明在 `training/README.md`。A 的参考入口需要先训练或从 A 处取得两份 `.pt` 权重；普通克隆默认只运行不依赖 A 权重的检查，不会把跳过算作通过。A 不参与当前界面默认推理，也不替代 B 的接缝实验结论。

## 重现实验与验证

实现基于仓库提交 `9cf6f7b`。记录中的训练环境为 Windows、Python 3.13.0、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 2.4.4、Pillow 12.2.0 和 RTX 4060 Laptop GPU；切换设备或底层库时浮点结果可能略有不同。整理后的 `main` 另在 Python 3.12.10、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu、NumPy 2.5.5、Pillow 13.0.0、Matplotlib 3.10.5 下复验。`requirements.txt` 固定记录时的 PyTorch / torchvision 版本；如使用 CPU 或更新版本，请保持二者兼容并重新跑测试。

以下命令在项目根目录执行，`python` 指安装好核心依赖的解释器：

```powershell
# 1. 核对默认权重、参考图哈希与模型配对
python -c "from src.a_model import validate_models; validate_models()"
# 2. 运行全部自动化测试；完整日志写入不入库的 results/test_run_output.txt
python tests/run_tests.py
# 3. 可选：按当前仓库内容重新打交付包（需本地默认权重，输出包不入库）
python tools/package_project.py
```

合并后的测试套件共 **37 项**：默认没有 A 参考权重时 **32 项通过、5 项跳过**；提供 A 的 `models/gravel/{zeros,circular}.pt` 后，5 项真实权重测试会运行。另有 2 项不依赖预训练权重的检查始终验证 A 的网络规模、checkpoint 加载与同种子复现。

以下命令会更新同名训练记录、权重、实验表、盲评目录或图，**请先备份或在项目副本上复现**：

```powershell
# 默认整合版两版模型：各 2,000 步
python -m training.train --mode both --steps 2000 --seed 716 --batch 4 --lr 0.002
python -m experiments.evaluate --vgg
python -m experiments.figures

# 成员 A 的独立参考实现：各 600 步，权重默认写到 models/gravel/
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600
python -m training.a_texturenet.train --material gravel --padding-mode circular --steps 600
```

默认两版共用一个训练入口，可单独指定 `--mode zeros` 或 `--mode circular`。首次训练需下载 VGG16 权重（约 528 MiB）；已有本机缓存时可设 `$env:TORCH_HOME` 指向缓存根目录。只运行 `python -m experiments.evaluate` 不需要 VGG，但生成的表中没有 Gram 列。详细复现命令、输出位置和可选历史工具见[配置说明](docs/configuration.md)与[tools/README.md](tools/README.md)。

若更换照片，请保留原实验副本，更新来源清单、界面来源信息和参考图，再运行 `python -m src.data_prep --fixtures`，重训两版默认模型并重新评估。替换权重后重启应用；只改文件名或只换其中一版权重不会通过加载校验。

## 怎样解读结果

同一参考图、初始化、训练噪声、网络规模和优化设置。两版分别训练 2,000 步，九个 3 × 3 卷积的填充方式是唯一设计变量。A/B/C 在下表中指实验组，不是代码入口名。

| 方案 | 张数 | 左右跨缝 / 内部色差 | 上下跨缝 / 内部色差 | 接缝偏差均值 | 亮度标准差 | 跨种子 MAE |
|---|---:|---:|---:|---:|---:|---:|
| A 直接裁剪后缩放 | 1 | 34.76 / 25.77 | 41.55 / 26.60 | 0.4555 | 33.56 | 不适用 |
| B 普通零填充 | 32 | 29.04 / 26.26 | 22.41 / 27.25 | 0.1422 | 33.34 | 37.52 |
| C 循环填充 | 32 | 24.84 / 26.17 | 26.91 / 26.96 | 0.0797 | 33.51 | 37.77 |

按单图计算两个方向的跨缝平均绝对色差与同向内部平均绝对色差之比，再取两个比值离 1 的绝对距离的平均值。内部色差为零时不评分。先逐图计算，再按种子取均值。固定推理种子 2026–2057，循环版 26/32 次偏差更低，平均下降约 44.0%；种子 2030 的偏差从 0.0557 上升到 0.1519。平均 Gram 误差普通版 0.0109，循环版 0.0117。边界改善与纹理匹配是两个维度。

结果只覆盖一张 CC0 公开碎石图和一对训练权重。采样 32 次不能替代独立重训。尚未收集人工评分。[盲评文件夹](experiments/survey/)含 11 组匿名单图、平铺图和空白评分表，只将此目录复制给评分者，答案在外层 `survey_key.csv`。保存填好的表时另起文件名。**不要因为盲评图与 `experiments/samples/` 逐字节相同就删除或做软链接**，匿名副本是盲评材料的一部分。

## 项目索引

| 内容 | 位置 |
|---|---|
| 目录职责、调用关系与重复项判定 | [项目结构与维护说明](docs/architecture.md) |
| 依赖、启动参数、路径、权重和可选工具 | [配置说明](docs/configuration.md)、[requirements.txt](requirements.txt)、[requirements-tools.txt](requirements-tools.txt) |
| 数据出处与质检 | [数据说明](data/README.md)、[数据清单](data/data_sources.csv)、[质检报告](data/preprocessing_report.md)、[处理脚本](src/data_prep.py) |
| 默认模型和训练 | [生成器](src/generator.py)、[损失](training/loss.py)、[训练](training/train.py)、[权重约定](models/README.md) |
| A 的独立参考实现 | [入口](src/a_model_texturenet.py)、[训练说明](training/README.md)、[训练记录](training/records/README.md)、[答辩提纲](docs/member_a_defense.md) |
| 评估与接口 | [接缝指标](src/seam_metrics.py)、[评估脚本](experiments/evaluate.py)、[接口约定](docs/model_integration.md)、[服务端](src/server.py)、[前端](web/app.js) |
| 训练证据与数值 | [完整日志和快照](experiments/training/)、[损失曲线](experiments/loss.png)、[样本](experiments/samples/)、[逐图表](experiments/metrics.csv)、[汇总](experiments/summary.json)、[配对曲线](experiments/paired.png) |
| 验收与工具 | [自动化测试记录](experiments/tests.txt)、[浏览器自测记录](experiments/browser_tests.json)、[在线自测入口](http://127.0.0.1:8501/static/browser_selftest.html)、[工具说明](tools/README.md) |
| 小组材料 | [实验报告](report/小组实验报告.docx)、[答辩演示](presentation/小组答辩.pptx)、[演示流程](docs/demo_script.md)、[答辩问答](docs/defense_qa.md) |

成员 C 原始独立报告与幻灯片保留在 `report/`、`presentation/` 供追溯，`tools/` 中对应生成器属于历史材料工具，不是应用运行依赖。原截图来自占位阶段；小组报告与交付包采用真实模型的整合版。

## 维护约定与仍需确认

- 路径、默认种子/模式、材质与模式选项集中定义在 `src/config.py`；库代码和脚本都从仓库根目录按 `src.*`、`training.*`、`experiments.*` 导入，不依赖当前工作目录的偶然状态。
- `src/a_model.py`、`training/README.md` 等历史命名可以保留，但默认整合版与成员 A 参考实现的边界见上表。两者网络、损失、训练步数与权重格式不同，不合并。
- 代码许可证、三位成员的真实姓名/学号、是否将公开 CC0 参考图换成组内自拍、人工盲评结果、最新报告与答辩附件是否需要按整理后的源码重生成，仍需小组确认；这些未擅自补造或改动。

方法参考 [Texture Networks, ICML 2016](https://proceedings.mlr.press/v48/ulyanov16.html) 与 [Texture Synthesis Using Convolutional Neural Networks, NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/a5e00132373a7031000fd987a3c9f87b-Abstract.html)。数据来自 [scikit-image gravel](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel)，原始来源 CC0Textures Gravel04，详见[来源与许可](data/reference/CREDITS.md)。未使用组内自拍照片。

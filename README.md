# TextureTiles

**基于卷积神经网络的可平铺游戏地表纹理生成系统**  
人工智能导论 · 自主实验 · 第 4 题

本仓库是小组协作仓库：成员 C 已完成数据与交互应用，成员 A 已接入纹理生成模型和训练流程，成员 B 继续完成无缝改进的接缝指标、三组对照与结果分析。
仓库包含 A 的两个小型生成器权重（`models/gravel/zeros.pt`、`models/gravel/circular.pt`，共约 0.5 MB），因此界面可以直接生成真实模型结果；业务运行输出（`results/`）、缓存和虚拟环境仍不入库。A 的 loss 曲线、训练过程图、最终权重生成的少量对照图和 JSON 记录作为实验证据放在 `training/records/`。

仓库地址：<https://github.com/sakura716759-max/texturetiles>（Public）

## 当前状态

- **成员 C 已交付**：数据质检与来源清单、可运行交互界面、3×3 平铺、接缝居中检查、PNG 导出、自动化测试、报告和演示材料。
- **成员 A 已交付**：训练流程、普通零填充基线权重、循环填充参考权重、`src/a_model.py` 生成接口；模型说明和复现命令见 `training/README.md`。
- **成员 B 待交付**：循环填充的最终实验评估、接缝指标、三组对照实验与结果分析。A 提供的 `circular` 权重是同一训练配置下的对照/参考起点，不能替代 B 的接缝结论和失败案例分析。
- 当前页面已经接入 A 的模型。只有 `src/a_model.py` 或对应权重文件缺失时，界面才回退到带明确警告的“联调占位”。
- 当前参考碎石图是**公开 CC0 开发联调图**，不是组内自拍照片；正式提交前要替换，替换后必须让 A 重新训练并更新权重，见 `docs/photo_capture_checklist.md` 和 `training/README.md`。
- 界面默认模式是 `circular`。A 已提供 `zeros` 和 `circular` 两个版本的参考权重，二者可以在同一组种子上切换；最终“循环填充是否改善接缝”的结论仍以 B 的对照实验为准。

> 原分工中“负责无缝改进、对照实验和集成评估”的角色被写成“你（组长）”；本仓库统一按 **成员 B** 称呼该角色。C 的报告里也有“组长负责”的字样，指的就是 B 的这部分工作。

## 成员职责与本仓库的对应位置

| 成员 | 负责内容 | 代码/资源位置 |
|---|---|---|
| **A：纹理生成模型** | PyTorch 生成器、预训练 VGG 特征提取、Gram 纹理损失、普通填充基线训练、保存权重、生成函数 | 已提供 `training/a_texturenet/`、`training/records/`、`models/gravel/`、`src/a_model.py` |
| **B：无缝改进与实验评估** | 循环填充实现、接缝居中检查、接缝指标、三组对照（直接裁剪 / 普通生成器 / 改进生成器）、失效案例分析 | B 后续创建 `experiments/`；循环填充通过同一个生成接口的 `mode="circular"` 暴露；A 的 `--padding-mode` 与 `circular` 权重可作为对照起点 |
| **C：数据与交互应用** | 参考图来源与质检、预处理、材质选择、随机种子、3×3 平铺、PNG 导出、界面测试和文档 | 本仓库当前已提供：`data/`、`src/data_prep.py`、`src/texture_ops.py`、`src/server.py`、`web/`、`tests/`、`docs/`、`report/`、`presentation/` |

分工边界：C 不训练模型；A 和 B 不需要重写界面。C 的界面已经预留 `mode` 开关（`circular` / `zeros`）和接缝居中视图。

## 目录结构

```text
texturetiles/
├── README.md                   本文件
├── requirements.txt
├── app.py                      启动交互应用
├── data/
│   ├── reference/              参考照片、CREDITS.md
│   ├── processed/              128×128 预处理后的参考/展示图
│   ├── data_sources.csv        来源、作者、许可、用途清单
│   ├── preprocessing_report.md / .json
│   └── README.md
├── src/
│   ├── a_model.py               A 的生成入口（供适配层调用）
│   ├── data_prep.py            质检测试、裁剪、缩放
│   ├── texture_ops.py          3×3 平铺、半张循环平移、PNG 保存
│   ├── inference.py            模型适配层（调用 A 的生成函数）
│   ├── procedural.py           缺模型时的联调占位（有明确标记）
│   ├── server.py               HTTP 接口与静态资源
│   └── config.py               材质、模式、路径常量
├── training/
│   ├── README.md               A 的模型说明、训练配置、复现命令和限制
│   ├── a_texturenet/           生成器、VGG Gram 损失、训练/推理脚本
│   └── records/                loss 曲线、训练过程图、少量样本/对照图和 JSON 记录
├── models/
│   ├── README.md               权重接入和重新训练说明
│   └── gravel/
│       ├── zeros.pt            A 的普通零填充基线（约 0.25 MB）
│       └── circular.pt         A 的循环填充参考权重（约 0.25 MB）
├── web/                        主界面、样式、JS、浏览器自测页
├── tests/                      自动化测试、退化样本、功能测试记录
├── docs/                       拍摄清单、模型接口、演示稿、答辩问答
├── report/                     C 的报告（Word + PDF）及报告图
├── presentation/               C 的答辩 PPT + PDF
└── tools/                      报告/图/测试记录的生成脚本（可选）
```

B 后续创建的约定目录：

```text
experiments/                    B 的接缝指标、三组对照和结果表
src/seam_metrics.py             B 可选：供 experiments/ 和报告调用的指标函数
```

## 获取代码

仓库当前为 **Public**，可以直接克隆：

```bash
git clone https://github.com/sakura716759-max/texturetiles.git
cd texturetiles
```

如果之后改回 Private，需要仓库所有者把 GitHub 账号添加为 Collaborator 并接受邀请；需要直接 push 时请让所有者在
`Settings → Collaborators` 中赋予 **Write** 权限，也可以 fork 后提交 Pull Request。

## 运行交互应用

要求 Python 3.10+；当前在 Windows 11、Python 3.12.10 上测试。界面需要 NumPy + Pillow；A 的模型推理需要 PyTorch；只有重新训练时才需要 Torchvision 和 VGG16 预训练权重。

```powershell
python -m pip install -r requirements.txt
python app.py --port 8501 --no-open
# 浏览器打开 http://127.0.0.1:8501
```

仓库已包含 A 的两个小型权重，因此克隆后不需要额外下载模型即可在当前参考图上生成真实 AI 结果，页面状态应显示“A 模型已接入”。普通填充版可通过 `http://127.0.0.1:8501/?mode=zeros` 打开，循环填充版通过 `?mode=circular` 打开。

只有在 `src/a_model.py` 或对应权重被删除时，页面才会回退到有明确标记的“联调占位”；该状态只用于验证界面链路，不是最终 AI 效果。

## A 的模型：`src/a_model.py`

A 已在 **`src/a_model.py`** 提供仓库约定的生成函数：

```python
MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"

def generate_texture(material: str, seed: int, mode: str = "circular"):
    """返回 128×128 RGB 的 PIL.Image。"""
```

接口行为：

- `material` 目前为 `"gravel"`；
- `seed` 为 0～4294967295 的整数，同种子可复现，不同种子有差异；
- `mode` 为 `"circular"`（循环填充参考版）或 `"zeros"`（普通零填充基线）；
- 返回 `PIL.Image`，输出固定为 **128×128 RGB**；C 的适配层还会再次校验类型和尺寸；
- 推理只依赖随机种子和生成器权重，**不读取参考照片，也不加载 VGG16**；VGG16 只在训练时用于计算 Gram 损失；
- `MODEL_LABEL` 和 `MODEL_VERSION` 用于页面状态显示和缓存刷新。

模型与训练代码在 `training/a_texturenet/`，权重在 `models/gravel/`：

| 权重 | 用途 | 当前实现 |
|---|---|---|
| `models/gravel/zeros.pt` | 普通零填充基线 | 600 步、61,571 个参数 |
| `models/gravel/circular.pt` | 循环填充参考版 | 与基线同参考图、同 seed、同配置训练，供 B 对接和复核 |

完整的模型结构、损失函数、训练配置、结果与限制见 **`training/README.md`**；答辩讲法、高频问答和报告分工见 **`docs/member_a_defense.md`**；接口与缓存约定见 `docs/model_integration.md` 和 `models/README.md`。

**权重处理**：仓库已经纳入上面两个小型权重（每个约 0.25 MB）作为 `.gitignore` 的例外，因为界面直接运行离不开它们；其他训练检查点、运行时输出和缓存仍不入库。

**A 的训练与自检命令**（在仓库根目录执行）：

```powershell
# 普通零填充基线（其余参数与其保持一致）
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600

# 循环填充参考版
python -m training.a_texturenet.train --material gravel --padding-mode circular --steps 600

# 交付自检
python -m training.a_texturenet.verify
```

默认训练命令会把权重写到 `models/gravel/{padding_mode}.pt`，记录写到 `results/training/`；仓库中的 `training/records/` 是本次交付固定保存的损失曲线、过程图和 JSON 记录（运行命令时可用 `--run-dir training/records/...` 复现）。

**A 已交付清单**：

- [x] `training/` 下的训练脚本，可复现普通零填充基线；
- [x] 训练后的基线权重和循环填充参考权重（随仓库提供）；
- [x] `src/a_model.py`，支持 `mode="zeros"` 与 `mode="circular"`；
- [x] 训练记录、损失曲线、训练过程图和模型说明（`training/records/`、`training/README.md`）；
- [x] 与 B 共用的 `--padding-mode` 参数和统一 `generate_texture` 接口。

A 的普通版训练前 / 中 / 后（相同 4 个随机种子）：

![A 普通版训练过程](training/records/training_evolution_zeros.png)

当前参考图上的普通版 / 循环版并排对照（同一 seed，供 B 继续做接缝评估）：

![A 普通版与循环版对照](training/records/comparison_zeros_vs_circular.png)

## B 的对接：循环填充与实验

B 不新增第二个前端接口。B 的循环填充版必须通过同一个 `generate_texture(material, seed, mode="circular")` 被界面调用；`mode="zeros"` 与 `mode="circular"` 使用同一材质、网络规模、训练轮数和同一组种子做对照。

B 可以新增/修改：

- 复核并（如有需要）调整 A 训练脚本中的 `padding_mode` 开关；A 已经提供了 `--padding-mode zeros/circular` 和 `circular` 参考权重，B 的改动必须保持两种模式除边界处理外完全可比；
- `experiments/` 下的三组对照脚本：A 直接裁剪、B 普通生成器、C 改进生成器；
- `src/seam_metrics.py` 或 `experiments/metrics.py`：计算跨接缝相邻像素色差、内部色差、图像相似性和多样性等指标；不要只报告边界色差，否则纯灰图的边界差为零会被误判为最好；
- 增加/修改界面检查视图时与 C 协调；现有 `src/texture_ops.py::rotate_half()` 已实现“半张循环平移”，可作为接缝居中和指标计算的基础。

> A 已经交付同一训练脚本的 `--padding-mode` 开关和一份 `circular` 参考权重。它们只说明“接口和对照条件已准备好”，**不是 B 的接缝实验结论**。B 需要独立完成对照、指标、人眼评价和失败案例分析；可以复核或替换 A 的参考权重，并在报告中说明最终采用哪一版权重。

**B 的交付清单**：

1. `mode="circular"` 的最终训练/推理实现和权重（A 已提供参考实现与参考权重，B 复核或替换）；
2. 三组对照的脚本与结果表；
3. 接缝居中、指标计算的代码或说明；
4. 失败案例分析；
5. 与 C 一起验证“同种子、同轮数、只改边界处理”的一致性。

## C 已完成的功能

1. **材质选择**：第一版只开放灰色碎石；草地、沙土显示为第二版规划且禁用。
2. **随机种子**：输入整数或点击“换一个”；同种子可复现。
3. **填充模式**：`circular`（循环填充）与 `zeros`（普通填充）一键切换。
4. **三块画面**：参考照片、AI 单图、3×3 平铺预览同时显示。
5. **接缝居中**：用 `np.roll` 循环平移半张图，把原外边缘接缝移到画面中央；它与最终导出图分开，避免误认。
6. **PNG 导出**：128×128 RGB，文件名包含材质、模式、种子。
7. **模型状态提示**：缺模型时明确显示占位，不把占位当作 AI 结果。

数据预处理只做质量检查和几何处理，不做会改变纹理统计的锐化、调色或美颜。当前质检规则和实测值见 `data/preprocessing_report.md`。

## 测试

```powershell
python tests/run_tests.py
# 或
python -m unittest discover -s tests -v
```

最近一次结果（A 模型接入后）：**自动化 27/27 通过**。C 原有的 21 项测试（数据质检、平铺、循环平移、导出、生成适配、非法输入和路径穿越）全部通过，另加上 A 新增的 6 项模型接入测试（`tests/test_a_model.py`）。接入时还修复了 `src/inference.py` 在缓存命中分支没有给 `image` 赋值、导致相同材质/种子/模式的第二次请求返回 500 的问题。

浏览器按钮自测：

```text
启动 app.py 后打开
http://127.0.0.1:8501/static/browser_selftest.html
```

该页面会在同源 iframe 中加载真实界面并实际点击按钮。A 模型接入后已用无头 Edge 重新运行，**11/11 通过**；首页状态为“A 模型已接入”，测试时实际使用的是真实权重而不是占位图。浏览器自测结果会显示在页面顶部；`tests/functional_test_records.xlsx` 仍是 C 在 A 接入前保存的测试记录，合稿时可按新结果重建。

> `results/` 是运行时输出目录，已被 `.gitignore` 忽略。自动化测试日志、浏览器自测截图、单图/平铺图等会在本地运行后重新生成，不随仓库提交。`tests/functional_test_records.xlsx` 记录的是 C 当时在本地生成的证据路径。

`tools/` 下的 `build_report.py`、`build_ppt.py` 和 `make_figures.py` 依赖仓库中已提交的 `report/figures/`；`build_test_records.py` 会读取 `results/test_run_output.txt`，所以要先运行一次测试再重建测试记录。

## 数据与许可

- 当前参考图：`data/reference/gravel_reference.jpg`，来源为 scikit-image `data.gravel()`，原始来源 CC0Textures Gravel04，许可是 **CC0 1.0**；这是公开联调图，不是组员自拍。
- 来源清单：`data/data_sources.csv`；
- 参考图说明：`data/reference/CREDITS.md`；
- 正式提交前按 `docs/photo_capture_checklist.md` 重拍并替换，然后更新来源清单和 `data/preprocessing_report.*`。

## 报告与演示

- 报告：[report/成员C报告章节.docx](report/成员C报告章节.docx) / [report/成员C报告章节.pdf](report/成员C报告章节.pdf)
- 演示：[presentation/成员C答辩演示.pptx](presentation/成员C答辩演示.pptx) / [presentation/成员C答辩演示.pdf](presentation/成员C答辩演示.pdf)
- 报告图与 PPT 图源：`report/figures/`
- 报告/PPT/测试记录生成脚本：`tools/`（可选；A/B 不改文档时可以忽略）
- 成员 A 的答辩提纲：[docs/member_a_defense.md](docs/member_a_defense.md)

报告封面的姓名、学号和“提交前可删除”的交付说明需要在合稿时处理。`report/` 和 `presentation/` 里现有的生成区截图还是 A 接入前的**联调占位**版本（C 当时用占位验证界面）；A 的真实模型接入后，应按最新分支重新截图，并把真实输出、模型版本和耗时更新到报告和 PPT。A 的训练证据图已经放在 `training/records/`。

## 不纳入版本控制的内容

- `.venv/`、`venv/` 等虚拟环境；
- `__pycache__/`、`*.pyc`、测试和编辑器缓存；
- 除 `models/gravel/zeros.pt`、`models/gravel/circular.pt` 两个小型 A 权重之外的其他模型权重（`.pth`、`.pt`、`.ckpt` 等）；
- `results/` 下的运行输出、生成图片和截图（`training/records/` 中用于实验证据的曲线、过程图、少量对照图和 JSON 记录除外）；
- `*.zip`、`*.tar.gz` 等打包压缩包；
- 本地 `.env` 等保密配置。

`.gitignore` 已覆盖以上内容，并对 A 的两个权重做了显式例外。若 B 在实验中产生新的权重、日志或实验图片，请继续遵守“大文件不入库”的约定；实验表格和必要的小型说明可以放到 `experiments/`。

## 建议的协作流程

1. A 已在 `feature/model-a` 分支交付训练代码、`src/a_model.py` 和两个小型权重，等待与 `main` 合并；
2. B 在 `feature/seamless-b` 分支完成循环填充的复核、接缝指标、三组对照和实验结论；
3. 每次合并前先跑 `python tests/run_tests.py`，再由 B/C 用同一组种子检查 `zeros` 与 `circular` 的并排结果；
4. 确认最新模型并替换自拍参考图后，重新训练、重新截图、更新报告和 PPT，最后合并到 `main`。

当前 A 的模型代码和参考权重已就位，B 的接缝实验结论、C 的自拍参考图和报告/PPT 更新仍待完成；本仓库还不是三个成员全部交付后的最终版本。

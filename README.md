# TextureTiles

**基于卷积神经网络的可平铺游戏地表纹理生成系统**  
人工智能导论 · 自主实验 · 第 4 题

本仓库是小组协作仓库：成员 C 已完成数据与交互应用，成员 A、B 在此代码基础上继续完成纹理生成模型和无缝拼接实验。
仓库中**不包含模型权重、运行生成的图片、虚拟环境或缓存**；没有 A 的模型时，界面会用带有明确警告的联调占位图保证流程可运行、可测试。

仓库地址：<https://github.com/sakura716759-max/texturetiles>（private）

## 当前状态

- **成员 C 已交付**：数据质检与来源清单、可运行交互界面、3×3 平铺、接缝居中检查、PNG 导出、自动化测试、报告和演示材料。
- **成员 A 待交付**：生成器训练流程、普通填充基线权重、`src/a_model.py` 生成接口。
- **成员 B 待交付**：循环填充实现、接缝指标、三组对照实验与结果分析。
- 当前**没有** `src/a_model.py`，因此页面默认显示“联调占位”；运行 `python app.py` 后即可看到这一状态。
- 当前参考碎石图是**公开 CC0 开发联调图**，不是组内自拍照片；正式提交前要替换，见 `docs/photo_capture_checklist.md`。
- 界面默认模式是 `circular`。如果 A 只先完成了普通填充版，可访问 `http://127.0.0.1:8501/?mode=zeros` 测试，或在合稿前与 B 约定临时回退；临时回退结果不能当作改进版实验结果。

> 原分工中“负责无缝改进、对照实验和集成评估”的角色被写成“你（组长）”；本仓库统一按 **成员 B** 称呼该角色。C 的报告里也有“组长负责”的字样，指的就是 B 的这部分工作。

## 成员职责与本仓库的对应位置

| 成员 | 负责内容 | 代码/资源位置 |
|---|---|---|
| **A：纹理生成模型** | PyTorch 生成器、预训练 VGG 特征提取、Gram 纹理损失、普通填充基线训练、保存权重、生成函数 | A 后续创建 `training/`；最终提供 `src/a_model.py` 和独立分发的权重 |
| **B：无缝改进与实验评估** | 循环填充实现、接缝居中检查、接缝指标、三组对照（直接裁剪 / 普通生成器 / 改进生成器）、失效案例分析 | B 后续创建 `experiments/`；循环填充通过同一个生成接口的 `mode="circular"` 暴露 |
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
│   ├── processed/              128×128 预处理输入
│   ├── data_sources.csv        来源、作者、许可、用途清单
│   ├── preprocessing_report.md / .json
│   └── README.md
├── src/
│   ├── data_prep.py            质检测试、裁剪、缩放
│   ├── texture_ops.py          3×3 平铺、半张循环平移、PNG 保存
│   ├── inference.py            模型适配层（调用 A 的生成函数）
│   ├── procedural.py           缺模型时的联调占位（有明确标记）
│   ├── server.py               HTTP 接口与静态资源
│   └── config.py               材质、模式、路径常量
├── web/                        主界面、样式、JS、浏览器自测页
├── tests/                      自动化测试、退化样本、功能测试记录
├── docs/                       拍摄清单、模型接口、演示稿、答辩问答
├── models/README.md            权重约定（权重本身不入库）
├── report/                     C 的报告（Word + PDF）及报告图
├── presentation/               C 的答辩 PPT + PDF
└── tools/                      报告/图/测试记录的生成脚本（可选）
```

A、B 后续创建的约定目录：

```text
training/                       A 的训练代码；权重放 models/（被 .gitignore 忽略）
src/a_model.py                  A 提供、B 协同支持 circular 的生成入口
experiments/                    B 的接缝指标、三组对照和结果表
src/seam_metrics.py             B 可选：供 experiments/ 和报告调用的指标函数
```

## 获取代码

仓库当前为 **private**，克隆前需要仓库所有者把 GitHub 账号添加为 Collaborator 并接受邀请：

```bash
git clone https://github.com/sakura716759-max/texturetiles.git
cd texturetiles
```

如果克隆时提示 404 或没有权限，通常是还没有接受邀请。只读克隆需要 Collaborator 权限；若 A/B 需要直接 push，请让所有者在
`Settings → Collaborators` 中赋予 **Write** 权限。也可以由 A/B fork 后提交 Pull Request。

## 运行交互应用

要求 Python 3.10+；当前在 Windows 11、Python 3.12.10 上测试。界面本身只需要 NumPy + Pillow；A 的模型接入后会用到 PyTorch、Torchvision。

```powershell
python -m pip install -r requirements.txt
python app.py --port 8501 --no-open
# 浏览器打开 http://127.0.0.1:8501
```

没有 A 的模型时，页面会正常打开并显示“联调占位”，用于验证界面链路；这不是最终 AI 效果。测试普通填充版可以打开 `http://127.0.0.1:8501/?mode=zeros`，切换循环填充可打开 `?mode=circular`。

## A 的对接：生成函数

A 最终在 **`src/a_model.py`** 提供以下函数：

```python
MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"

def generate_texture(material: str, seed: int, mode: str = "circular"):
    """返回 128×128 RGB 图像。"""
```

接口要求：

- `material` 目前为 `"gravel"`；
- `seed` 为 0～4294967295 的整数，同种子可复现，不同种子应有差异；
- `mode` 为 `"circular"`（循环填充，改进版）或 `"zeros"`（普通零填充，对照版）；
- 返回 `PIL.Image`、`numpy.ndarray`（H×W×3）或 `{"image": ...}`；
- 输出固定为 **128×128 RGB**；尺寸不对时 C 的适配层会直接报错，不会偷偷拉伸；
- `MODEL_LABEL` 和 `MODEL_VERSION` 建议提供，用于页面状态显示和缓存刷新。

参考实现与完整说明见 `models/README.md`、`docs/model_integration.md`。只需把 `src/a_model.py` 放好并重启 `python app.py`，页面上的“当前使用联调占位”会自动变成“A 模型已接入”，不需要改前端。

**权重处理**：权重文件不入库。建议 A 将检查点放到本地 `models/` 目录（已被 `.gitignore` 忽略），通过组内网盘等方式发给 B/C，或由 A 的 `src/a_model.py` 自行管理加载路径。仓库里只保留 `models/README.md`。

**A 的交付清单**：

1. `training/` 下的训练脚本，至少能复现普通填充基线；
2. 训练后的基线权重（单独分发，不入库）；
3. `src/a_model.py`，支持 `mode="zeros"`；
4. 训练记录、损失曲线或模型说明，方便写报告；
5. 与 B 对齐 `circular` 版本如何接入同一个 `generate_texture` 接口。

## B 的对接：循环填充与实验

B 不新增第二个前端接口。B 的循环填充版必须通过同一个 `generate_texture(material, seed, mode="circular")` 被界面调用；`mode="zeros"` 与 `mode="circular"` 使用同一材质、网络规模、训练轮数和同一组种子做对照。

B 可以新增/修改：

- 训练代码中的 `padding_mode` 开关（循环填充与普通零填充），与 A 共用的训练脚本只改一个参数最便于保证公平对照；
- `experiments/` 下的三组对照脚本：A 直接裁剪、B 普通生成器、C 改进生成器；
- `src/seam_metrics.py` 或 `experiments/metrics.py`：计算跨接缝相邻像素色差、内部色差、图像相似性和多样性等指标；不要只报告边界色差，否则纯灰图的边界差为零会被误判为最好；
- 增加/修改界面检查视图时与 C 协调；现有 `src/texture_ops.py::rotate_half()` 已实现“半张循环平移”，可作为接缝居中和指标计算的基础。

**B 的交付清单**：

1. `mode="circular"` 的训练/推理实现和权重（单独分发）；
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

C 的最近一次结果：**自动化 21/21 通过**，覆盖数据质检、平铺、循环平移、导出、生成适配、非法输入和路径穿越。

浏览器按钮自测：

```text
启动 app.py 后打开
http://127.0.0.1:8501/static/browser_selftest.html
```

该页面会在同源 iframe 中加载真实界面并实际点击按钮，C 最近一次为 **11/11 通过**。浏览器自测结果会显示在页面顶部；测试记录见 `tests/functional_test_records.xlsx`。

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

报告封面的姓名、学号和“提交前可删除”的交付说明需要在合稿时处理。报告中的生成区截图是**联调占位**；A 的真实模型接入后，请重跑测试、用真实权重重新截图，并同步更新报告和 PPT。

## 不纳入版本控制的内容

- `.venv/`、`venv/` 等虚拟环境；
- `__pycache__/`、`*.pyc`、测试和编辑器缓存；
- `models/` 下的模型权重（`.pth`、`.pt`、`.ckpt` 等）；
- `results/` 下的运行输出、生成图片和截图；
- `*.zip`、`*.tar.gz` 等打包压缩包；
- 本地 `.env` 等保密配置。

`.gitignore` 已覆盖以上内容。若 A/B 在训练中产生权重、日志或实验图片，请不要强行加入仓库；实验表格和必要的小型说明可以放到 `experiments/`，但应避免把大文件提交。

## 建议的协作流程

1. 所有者将 A、B 添加为 Collaborator（需要 push 时给 Write 权限），或在 Public 设置下由 A/B fork 后提交 Pull Request；
2. A 在 `feature/model-a` 分支提交训练代码和 `src/a_model.py`，B 在 `feature/seamless-b` 分支实现循环填充与实验；
3. 两者都完成后，先跑 `python tests/run_tests.py`，再由 B/C 用同一组种子检查 `zeros` 与 `circular` 的并排结果；
4. 确认最新模型并替换自拍参考图后，重新截图、更新报告和 PPT，最后合并到 `main`。

当前尚缺 A、B 的代码和权重；本仓库是 C 提供的起点，不是一个已经完成全部三个成员内容的最终项目。

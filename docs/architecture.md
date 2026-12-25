# 项目结构与维护说明

本文记录目录职责、运行时调用关系，以及整理时对“重复代码和文件”的判定。目标是在不改变默认模型、接缝实验结论和历史证据的前提下，让入口与边界更容易理解。

## 1. 目录职责

| 路径 | 职责 | 是否参与默认运行 |
|---|---|---|
| `app.py`、`src/server.py` | 本地 HTTP 服务、静态资源、生成与导出接口 | 是 |
| `web/` | 原生浏览器界面与按钮自测页 | 是 |
| `src/expansion_jobs.py`、`src/expansion.py`、`training/expand.py` | 管理地图扩充任务、保护原图、训练和复用单图纹理模型 | 地图扩充时 |
| `src/structure.py`、`src/road.py` | 依次检测平铺周期、带噪直路、正交路口、平缓弯道和整数平移，失败时由任务管理器调用纹理模型 | 结构延续时 |
| `src/expansion_validation.py` | 留出外围，按相同区域给平铺、镜像和本次扩图评分 | 自我验证时 |
| `src/inference.py` | 统一生成接口、缓存、默认后端状态与占位回退 | 是 |
| `src/a_model.py`、`src/generator.py` | 当前界面默认的 B 整合版碎石灰度生成器 | 是 |
| `src/texture_ops.py`、`src/seam_metrics.py` | 平铺、接缝居中、保存 PNG、接缝指标 | 是 |
| `src/data_prep.py`、`data/` | 参考图质检、预处理、来源和许可记录 | 数据处理与界面展示 |
| `training/train.py`、`training/loss.py` | 默认两版模型训练（VGG16 Gram + 矩统计） | 仅重训时 |
| `experiments/` | 32 种子配对评估、汇总图、静态样本、盲评材料 | 仅复现实验时 |
| `src/a_model_texturenet.py`、`training/a_texturenet/` | 成员 A 的独立参考生成器、训练与推理 | 否，单独调用 |
| `training/records/` | A 参考实现的静态训练记录和对照图 | 否，证据材料 |
| `tests/` | 数据、图像操作、适配层、HTTP 与模型的自动化测试 | 验证时 |
| `tools/` | 历史报告材料生成器与当前交付包打包器 | 否，按需 |
| `report/`、`presentation/` | 小组最终材料与 C 的原始独立版本 | 否，文档交付 |

`src/config.py` 集中定义路径、默认请求参数、图片尺寸、种子范围和材质/模式选项。数据预处理、训练脚本、服务端与界面共用这些约定。`models/*.pt`、`results/`、虚拟环境和缓存均不入库。

## 2. 调用与数据流

默认应用的数据流：

```text
浏览器 web/
  └─ /api/generate、/api/export
       └─ src/server.py
            ├─ src/inference.py ──> src/a_model.py ──> src/generator.py
            │        └─ 权重缺失/不匹配时，仅界面允许回退到 src/procedural.py
            ├─ src/texture_ops.py（3×3 平铺、循环平移、PNG）
            └─ src/seam_metrics.py（跨缝/内部色差、偏差）
                         └─ results/outputs/（不入库，运行时写入）
```

默认训练与评估：

```text
data/reference/gravel_reference.jpg
  └─ src/data_prep.py ──> data/processed/gravel_128.png
                                ├─ training/train.py ──> models/gravel_{zeros,circular}.pt
                                └─ experiments/evaluate.py ──> metrics / summary / samples / survey
                                           └─ experiments/figures.py ──> loss.png、paired.png
```

成员 A 的参考实现是另一条独立链路：

```text
src/a_model_texturenet.py
  └─ training/a_texturenet/inference.py ──> model.py（独立结构与 [-1, 1] 输出）
       └─ weights：models/gravel/{zeros,circular}.pt（不入库）
训练：training/a_texturenet/train.py ──> losses.py、data.py、image_utils.py
```

`src/a_model.py` 的 `a_` 是合并前的历史名称。当前默认界面调用它，不代表它实现了成员 A 的 `TextureGenerator` 结构。两套后端的输入噪声尺度、通道数、归一化方式、损失和 checkpoint 格式都不同，不能直接互换权重。

## 3. 重复项的判定与处理

| 项目 | 现象 | 处理 |
|---|---|---|
| SHA-256 文件摘要 | 预处理、默认权重加载和默认训练各自写了一遍 | 合并到 `src/hashing.py`，保留 `src.data_prep.sha256_file` 的导入兼容；A 的独立训练仍保留自己的局部函数，避免参考实现依赖默认整合版 |
| 运行时默认值 | `app.py`、`src/server.py` 各写主机、端口、默认材质/种子/模式 | 集中到 `src/config.py`，接口返回与命令行默认值统一 |
| 预处理路径 | `src/data_prep.py` 自行重算项目根目录，报告写入本机绝对路径 | 改用 `src/config.py` 的目录常量；仓库内输入输出在报告中写为 POSIX 相对路径，外部路径仍保留绝对路径 |
| 两套生成器及训练、推理代码 | 都有卷积生成器、Gram 损失、推理入口 | **不合并**：模型架构、参数量、输出范围、权重格式与实验目的不同；保留隔离比强行抽象更可验证、更可复现 |
| `src/texture_ops.py::tile_texture` 与 `training/a_texturenet/image_utils.py::tile_image` | 都是重复拼图 | **不合并**：A 的代码在合并前可独立运行，且其证据图生成依赖自己的 helper；为共享十几行代码引入跨包耦合没有必要 |
| `experiments/samples/*.png` 与 `experiments/survey/Txx*.png` | 部分图片逐字节相同 | **必须保留**：`survey/` 是随机编号后的独立盲评副本，评分者只拿该目录；删文件或改成软链接会破坏盲评与可移植性 |
| `experiments/training/*_2000.png` 与最终样本 | 相同种子/权重下内容一致 | **保留为证据**：一个是训练结束快照，一个是独立评估输出，用于核对复现 |
| `report/`、`presentation/` 的 C 原始文件与小组最终文件 | 名称相近、版式阶段不同 | **保留追溯**：README 已标明 C 原稿来自占位阶段；不把历史材料混入默认入口 |
| `tools/build_report.py`、`build_ppt.py`、`build_test_records.py` | 文档中的测试数量和占位说明是当时快照 | **保留为历史生成器**，说明见 `tools/README.md`；不重写已提交的 C 原稿或二进制报告 |

盲评副本、训练证据与历史报告不是冗余源码，不应按“相同文件”自动去重。判断标准是：删除后是否破坏原有功能、可复现性或证据链。

## 4. 修改边界与回归重点

- 默认生成器仍是 `gravel-v1`：三尺度、8 通道噪声、70,249 个参数，两版本仅卷积边界处理不同；不改网络结构、随机数顺序、训练超参数或权重校验版本。
- A 的参考模型仍是 4 个尺度的独立 `TextureGenerator`、61,571 个参数、`tanh` 输出与自身 checkpoint 结构；只补安全性、原子保存和无权重测试，不把它接入默认界面。
- 实验数值来自已提交的权重和原始记录，整理不重跑或覆写 `experiments/metrics.csv`、`summary.*`、训练记录、小组报告或演示文稿。
- 路径、引用和文档变动后，需运行 `python tests/run_tests.py`，并至少检查默认权重验证、真实模型 API、独立参考 checkpoint 和打包清单。

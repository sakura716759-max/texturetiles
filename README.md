# TextureTiles

**基于卷积神经网络的可平铺游戏地表纹理生成系统**  
人工智能导论自主实验第 4 题，支持灰色碎石、彩色草地和单图地图扩充。

## 项目信息

| 项目 | 说明 |
|---|---|
| 题目 | 可平铺游戏地表纹理生成系统 |
| 课程 | 人工智能导论 · 自主实验 |
| 已发布版本 | `1.0.0`；`v1.0.0` 标签和 Release 保存的是早期课程交付快照 |
| 参与分工 | 三人课程小组，按成员 A / B / C 分工；仓库由项目维护者统一维护 |
| 核心能力 | 按种子生成 128 × 128 或 512 × 512 贴图，也可上传地面样本扩充地图。两种功能均支持三组对照与 PNG 导出 |
| 当前边界 | 固定材质各使用一张 CC0 参考图。可扩充连续地面、延续规则直路和砖缝，无法推断弯道、岔路或房间布局。人工盲评尚未收集 |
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
│   ├── expansion.py      # 地面纹理扩充与接缝修复
│   ├── structure.py      # 检测并延续直线和周期排列
│   ├── expansion_jobs.py # 本地扩图任务、进度与模型缓存
│   ├── expansion_validation.py # 中心裁剪和外围还原评估
│   ├── super_resolution.py # 4 倍超分辨率
│   ├── texture_ops.py    # 平铺、循环平移、PNG 保存
│   ├── seam_metrics.py   # 接缝偏差指标
│   ├── data_prep.py      # 参考图质检与预处理
│   ├── a_model_texturenet.py # 成员 A 的独立参考入口
│   └── ...               # procedural.py、hashing.py、__init__.py
├── training/             # 贴图、超分辨率和单图扩充训练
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

只试用地图扩充时，按下方手动启动步骤安装依赖并运行 `python app.py`，然后打开[地图扩充三组对照](http://127.0.0.1:8501/expand?compare=1)。v1.0.0 权重包只含碎石基础模型，草地和高清贴图需要按下文训练或另备对应权重。

### Windows 现场演示

在本机双击 [启动演示.cmd](启动演示.cmd)。脚本会优先寻找项目和上级目录的虚拟环境，先核对默认两套权重及参考图哈希，再打开 [本地界面](http://127.0.0.1:8501/)。关闭终端或按 `Ctrl+C` 停止服务。权重缺失时启动器会直接提示并退出；若直接运行 `python app.py`，缺少权重的贴图预览会显示“联调占位”，不能作为 AI 结果展示。

1. 在“生成预览”中选择循环填充，输入 `2026`，查看参考图、AI 单图和 3 × 3 平铺预览。点击“换一个”可改变随机种子。
2. 选择“三组对照”，同时查看裁剪、普通版、循环版。切换“接缝居中”检查十字位置；再试[种子 2030 的反例](http://127.0.0.1:8501/?compare=1&seed=2030)。
3. “导出 PNG”保存当前选中的填充版本，尺寸由预览选择决定，原版为 128 × 128，高清版为 512 × 512。平移检查不改变导出的单图。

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

## 从一张地面图片扩充地图

安装依赖后，在项目根目录运行 `python app.py`。地图扩充无需预训练权重。点击首页的「地图扩充」，也可以直接打开[本机扩图页](http://127.0.0.1:8501/expand)。页面默认展示一次真实的草地扩充结果。

1. 上传或拖入一张俯视地面图，也可点「碎石」试用。支持静态、不透明的 PNG、JPEG、WebP，文件最多 12 MB，宽和高各为 64 至 2048 像素。尽量裁掉人物、物品、墙壁和阴影。
2. 选择「四周」或单个方向。四周 2× 会把 384 × 256 变为 768 × 512，向右 4× 会变为 1536 × 256。输出最长边至多 4096 像素，面积至多 4,194,304 像素。斜线表示待填区域。
3. 草地或碎石保留默认的「自然纹理」，点「开始训练并扩图」。直路或砖墙可选「结构延续」，点「检测结构并扩图」。每次最多运行一个任务，可取消或刷新任务页恢复进度。使用纹理模型时能查看训练曲线，换方向、倍数或种子可复用权重。
4. 用「仅原图」「标出原图」「完成图」检查边界，再点「导出 PNG」。虚线、阴影和标签只在预览中显示。程序会核对原始区域与按 EXIF 方向解码的 RGB 样本逐像素一致。导出不保留原文件的 EXIF 和压缩格式。

![扩充示例，草地四周 2 倍](data/expansion_demo/map.png)

### 直路、砖缝与像素风

在[自我验证页](http://127.0.0.1:8501/expand?validate=1)点「道路」或「砖墙」，页面会选中「结构延续」和「像素风保色」。点「开始自我验证」，再打开「三组对照」检查道路中线和砖缝能否跨过原图边界。也可在常规扩图中试用这两个示例。

- 「结构延续」先查找横纵两个方向的重复周期，再尝试检测直线的整数步长。检测成功时按原图坐标延续图案，显示周期或步长。几何算法无需训练，不显示损失曲线，换种子也不会改变结果。未检测到规则时自动使用自然纹理模型。
- 「像素风保色」在两种模式下都可使用。纹理模型仍会预测边缘并帮助选块，随后跳过混色和接缝修复，新增像素只取自已知区域的 RGB 颜色。这样能保留色板，也可能使块与块之间的拼接更明显。几何算法本身就只取样本原色。
- 两张内置图均为 320 × 224 的程序绘图。用中心 160 × 112 做验证，道路检测到步长 (8, 4)，砖墙检测到周期 36 × 36，两图的外围像素误差均为 0。这个结果只验证了两种规则的对齐。透视、弯道、岔路、遮挡及非周期图案可能导致误判或回退。

### 地图扩充的三组对照

在「扩充预览」右上角点「三组对照」，或打开[草地扩充对照示例](http://127.0.0.1:8501/expand?compare=1)。三张图使用同一原图、相同原图坐标和相同输出尺寸。A 组直接重复原图，B 组交替镜像相邻块，C 组显示本次任务实际采用的 AI 扩充或结构延续。已有任务可直接对照，不会重新训练。更换样本或设置后，需先生成对应的地图。

- 「完整地图」可以同步显示或隐藏原图框。「接缝特写」可以选择交界边，拖动滑块在三个视图里查看同一位置。
- 跨缝色差取交界两侧相邻像素的 RGB 绝对差均值，内部色差取原图同方向相邻像素的 RGB 绝对差均值。每条边的偏差为 `|跨缝色差 / 内部色差 − 1|`。完整地图按扩充的各条边等权平均，特写按所选整条边统计。内部差为零时无法计算该比值。指标仅反映原图与新增区域的交界变化，观察重复图案和镜像对称仍需看图。
- 「导出对照图」保存当前视图及指标。每组的 PNG 按钮单独导出没有标记的完整地图。点「返回扩充预览」可继续调整原任务。

### 自我验证

在「地图扩充」左侧切换到「自我验证」，或直接打开[草地验证示例](http://127.0.0.1:8501/expand?validate=1)。点击「碎石」或上传完整地面图，确认中心训练区和种子后，点「开始自我验证」。宽和高分别需在 128 到 2048 像素之间。

1. 程序按原始分辨率截取中心，宽和高各减半并向下取整。结构检测、训练、模型缓存键、选块和接缝修复只使用中心像素。三种方法都从该区域还原到原图尺寸，奇数边长也不裁掉外围。
2. 完成还原后才读取留出的答案进行评分。已知中心保持逐像素一致。可以在「滑动对比」中拖动滑块，左侧为真实原图，右侧为还原结果。切到「误差图」可以定位差异较大的区域。
3. 「三组对照」展示直接平铺、镜像扩充和本次还原结果。回到验证页，点「导出 CSV」保存种子、尺寸、参与评估的像素数及三组结果。

下表各项越低，代表这一项越接近原图。草地示例使用种子 2026，完整尺寸 384 × 256，训练区 192 × 128，外围共 73,728 个像素。

| 方法 | 像素误差 | 颜色分布差 | 梯度误差 | 接缝差 | 重复率差（百分点） |
|---|---:|---:|---:|---:|---:|
| 直接平铺 | 25.9296 | 0.3002 | 17.9793 | 18.0597 | 63.6163 |
| 镜像扩充 | 25.4796 | 0.3002 | 17.7774 | 11.7763 | 63.1805 |
| AI 扩充 | 25.5248 | 0.7383 | 17.6378 | 0.9225 | 3.4608 |

- 像素误差取外围对应像素 RGB 绝对差的均值。颜色分布差逐通道求 256 个灰度级累计概率差的绝对值之和，再对三通道取平均。
- 梯度误差对比两张图的水平和竖直一阶差分，取绝对误差均值，只计算两端均在外围的像素对。
- 接缝差使用中心四条边，各自计算跨边 RGB 平均绝对差，再与真实原图同一边的值做绝对差，最后四边等权平均。三组对照页里的「接缝偏差」另以中心内部色差为参照。
- 重复率采用 8 × 8 滑窗，步长为 1，保留完全处于外围的窗口。用 64 位指纹合并相同及水平、垂直翻转的块，按行分带控制内存。重复率等于 1 减去不同块数与总块数之比。表中列出它与真实外围重复率的绝对差。极少数指纹冲突及轻微变色都可能影响结果。旧任务使用固定网格，网页和 CSV 标注了检测方法。不同方法的分数不能直接比较。

自然纹理可以有多种合理延伸方式。这里的单张图结果不能代表所有材质。比较模型版本时应固定同一批原图和种子，保留所有结果，并用未参与调参的素材复验。

运行 `python tools/build_expansion_demo.py --validate` 可使用现有公开草地样本重新生成验证示例。若更新了常规扩图示例的原图，也应重新生成验证示例。

### 多尺度扩图复测

在同一台机器上，各取草地示例和碎石参考图一张。每版每张图独立训练一次，每次 500 步，用 2026 到 2057 的 32 个种子还原外围。两版均按新版逐像素滑窗评分。原始数据见[单尺度](experiments/expansion_v1.csv)和[多尺度](experiments/expansion_v2.csv)。

| 样本 | 接缝差均值（旧 → 新） | 重复率差均值，百分点（旧 → 新） | 像素误差均值（旧 → 新） |
|---|---:|---:|---:|
| 草地 | 2.2926 → 0.9405 | 12.9791 → 4.1998 | 25.2209 → 25.1875 |
| 碎石 | 5.3525 → 0.9282 | 37.4855 → 19.1303 | 42.7960 → 42.6515 |

两张图的接缝差与精确重复都减少，但梯度误差略升，碎石颜色分布差从 1.1090 升至 1.1814。该实验同时改变了训练、选块和边界处理方式，无法单独归因于其中一项。运行 `python -m experiments.evaluate_expansion` 可复测当前版本，输出至 `results/expansion_metrics.csv`。复现旧版时，使用提交 `cd603d9` 的代码，另从当前版本复制 `src/expansion_validation.py` 与 `experiments/evaluate_expansion.py`，以统一评分方式。

### 模型和限制

单图扩充独立于下方两种固定材质的随机生成器。首次使用一张新图时，`training/expand.py` 交替抽取原始分辨率下边长 32、48、64 的小块和半分辨率下边长最多 64 的小块，最大覆盖原图 128 × 128 的区域。训练输入采用遮挡和轻度模糊。六层卷积网络学习还原 RGB 像素，损失为加权绝对误差，缺口附近权重更高。Adam 训练 500 步，每批 8 块。曲线显示相邻采样点之间的平均训练损失。支持 CUDA 或 CPU，无需联网下载 VGG 或为新材质预置权重。模型版本更新为 `ground-fill-v2`，旧任务仍可查看，首次用新版扩图时重新训练。

扩图时将四个方向的选块记录映射回同一张来源图。每次在匹配最好的 32 个候选块中，优先选择较少使用的内部区域。接缝色差超过输入同方向平均色差时，只对外侧最多 3 行或列做逐渐减弱的过渡。自我验证始终只使用中心样本决定这些参数。

`src/expansion.py` 逐条向外扩展。模型先预测紧邻边缘的未知像素，用预测和已有区域共同筛选原图中的候选纹理块，在重叠区沿误差较小的路径拼接，最后用网络修复接缝和细节。随机种子影响选块。适合连续且相对均匀的地面。大范围扩充可能重复局部图案，无法可靠推断道路、墙壁、房间布局，也不保证新画布的对边可以循环平铺。

本机默认只监听 `127.0.0.1`。上传后解码的图片、任务状态和输出保存在 `results/expansions/<任务编号>/`，专属权重缓存在 `results/expansions/models/`。任务记录保留到本地手动清理，取消不会删除已保存的样本或已训练好的权重。含任务编号的地址可重新打开结果。打包工具不会收录这些私人文件。

通过 `python tests/run_tests.py` 运行测试。可用 `python tools/build_expansion_demo.py` 重新生成公开草地示例，备齐[六份权重](models/README.md)后，运行 `python tools/package_project.py --expand` 在本地生成 `TextureTiles-地图扩充版.zip`。原有实验报告、对照表和答辩材料仍对应碎石实验。

## 草地演示

准备好草地权重后重启服务。在“材质”中切换到“草地”，或打开[草地高清预览](http://127.0.0.1:8501/?material=grass&seed=2026&size=512)。也可直接查看[草地三组对照](http://127.0.0.1:8501/?material=grass&seed=2026&compare=1)。切换材质会同步切换参考图、两种填充的生成器、超分模型和导出文件名。公开的 v1.0.0 包仅包含碎石生成器。

草地参考图来自 [ambientCG Grass 004](https://ambientcg.com/view?id=Grass004)，详见[素材来源与裁剪方法](data/reference/CREDITS.md)。两版生成器独立训练 2,000 步，输出三个颜色通道。彩色超分模型另外训练 3,000 步。用 2026–2057 共 32 个种子测量相同尺寸下的接缝偏差，越低表示边界色差越接近内部色差。

| 草地输出 | 普通零填充 | 循环填充 | 循环填充偏差更低的次数 |
|---|---:|---:|---:|
| 128 × 128 | 0.0893 | 0.0571 | 21 / 32 |
| 512 × 512 | 0.1046 | 0.0357 | 31 / 32 |

两组高清图使用相同的草地超分权重与周期扩边。结果仅覆盖这一份草地样本和当前权重。下方原有实验报告、答辩材料和三组汇总表均针对碎石。

首次训练或重新训练时，请在项目根目录使用装好依赖的 Python 执行下列命令。前两条会更新草地权重，已有权重时可跳过。训练日志和快照位于 `experiments/training/grass/`，评估明细写入 `results/sr/grass/metrics.json`。训练使用 VGG16 缓存，配置见下文。

```powershell
python -m training.train --material grass --mode both --steps 2000 --batch 4 --seed 716
python -m training.train_sr --material grass --steps 3000 --batch 4 --seed 716
python -m experiments.evaluate_sr --material grass
```

## 高清预览与导出

本地高清演示包额外包含 `models/gravel_sr4.pt`。在“生成预览”右侧切换“原版 128”和“高清 512”，可对照[同一个种子的高清图](http://127.0.0.1:8501/?seed=865460411&size=512)和[原版](http://127.0.0.1:8501/?seed=865460411&size=128)。有可用高清权重时，预览默认选择高清。v1.0.0 发布包仅提供原版所需的两套生成器权重。

高清版先由原生成器合成 128 × 128 碎石布局，再用单独训练的残差网络补充边缘和表面纹理。网络在同一张 512 × 512 照片的随机裁块上训练，细节是模型推测的。推理时对输入和噪声一起循环扩边，裁掉额外区域，避免在四周引入补零边框。每个种子都能重复生成，支持 CPU 离线运行。导出的文件名带 `_sr512`，原版文件名保持不变。

调用 `/api/generate` 或 `/api/export` 时传入 `size=512` 即可请求高清单图，省略时仍输出 128 × 128。高清请求不返回三组对照数据。缺少高清权重时网页自动使用原版，明确请求高清的接口返回 503。

以下命令在项目根目录运行。已有高清权重时可跳过训练，重新训练会覆盖 `models/gravel_sr4.pt`。训练使用本项目已有的 VGG16 缓存，环境设置见下文。

```powershell
python -m training.train_sr --steps 3000 --batch 4 --seed 716
python -m experiments.evaluate_sr
python tools/package_project.py --hd
```

独立评估记录位于 `results/sr/metrics.json`。对种子 2026–2057 的循环填充样本，高清图缩回 128 × 128 后与原版的平均绝对差为 3.60（像素范围 0–255）。两种尺寸下接缝偏差均值分别为原版 0.0797、高清 0.0695。两个尺寸的像素间距不同，不能单靠这项数字判定画质。原报告的三组对照、32 种子表和答辩材料仍对应原版。

## 两套模型不要混淆

以下对比针对碎石基础模型。仓库保留成员 A 的独立纹理生成器作为参考实现；它与当前界面默认模型是**两套并行实现**，没有合并网络或权重：

| 项目 | 当前界面默认（B 整合版） | A 的独立参考实现 |
|---|---|---|
| 入口 | `src/a_model.py`（历史文件名，保留兼容） | `src/a_model_texturenet.py` |
| 生成器 | `src/generator.py`，70,249 个参数 | `training/a_texturenet/`，61,571 个参数 |
| 训练 | `training/train.py`，2,000 步 | `training/a_texturenet/train.py`，600 步 |
| 权重 | `models/gravel_{zeros,circular}.pt`，从 v1.0.0 权重 Release 获取 | `models/gravel/{zeros,circular}.pt`，不随仓库提交 |
| 作用 | 界面、三组对照、32 种子实验与小组报告 | 保留 A 的训练流程、训练记录、答辩材料和并行参考 |

A 的训练记录在 `training/records/`，答辩提纲在 `docs/member_a_defense.md`，完整技术说明在 `training/README.md`。A 的参考入口需要先训练或从 A 处取得两份 `.pt` 权重；普通克隆默认只运行不依赖 A 权重的检查，不会把跳过算作通过。A 不参与当前界面默认推理，也不替代 B 的接缝实验结论。

## 重现实验与验证

原碎石实验的实现基于仓库提交 `9cf6f7b`。记录中的训练环境为 Windows、Python 3.13.0、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 2.4.4、Pillow 12.2.0 和 RTX 4060 Laptop GPU；切换设备或底层库时浮点结果可能略有不同。整理后的 `main` 另在 Python 3.12.10、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu、NumPy 2.5.5、Pillow 13.0.0、Matplotlib 3.10.5 下复验。`requirements.txt` 固定记录时的 PyTorch / torchvision 版本；如使用 CPU 或更新版本，请保持二者兼容并重新跑测试。

以下命令在项目根目录执行，`python` 指安装好核心依赖的解释器：

```powershell
# 1. 核对默认权重、参考图哈希与模型配对
python -c "from src.a_model import validate_models; validate_models()"
# 2. 运行全部自动化测试；完整日志写入不入库的 results/test_run_output.txt
python tests/run_tests.py
# 3. 可选：按当前仓库内容重新打交付包（需本地默认权重，输出包不入库）
python tools/package_project.py
```

本次在备齐碎石与草地共六份权重的环境中运行 **71 项**测试，**66 项通过、5 项跳过**。提供 A 的 `models/gravel/{zeros,circular}.pt` 后，5 项真实权重测试会运行。另有 2 项不依赖预训练权重的检查始终验证 A 的网络规模、checkpoint 加载与同种子复现。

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

方法参考 [Texture Networks, ICML 2016](https://proceedings.mlr.press/v48/ulyanov16.html) 与 [Texture Synthesis Using Convolutional Neural Networks, NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/a5e00132373a7031000fd987a3c9f87b-Abstract.html)。碎石数据来自 [scikit-image gravel](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel)，原始来源 CC0Textures Gravel04，详见[来源与许可](data/reference/CREDITS.md)。未使用组内自拍照片。

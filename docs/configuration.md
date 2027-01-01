# 配置与运行说明

项目没有 `.env` 或必须修改的本地配置文件。可调参数集中在 `src/config.py`、命令行选项和网页请求参数中；路径均从源码位置推导，不需要手工写死盘符。

## 1. Python 与依赖

| 文件 | 用途 | 主要依赖 |
|---|---|---|
| `requirements.txt` | 应用、模型推理、训练、评估和绘图 | NumPy、Pillow、PyTorch 2.8.0、torchvision 0.23.0、Matplotlib |
| `requirements-tools.txt` | 仅重生成历史 Word / PPT / Excel 材料 | python-docx 1.2.0、python-pptx 1.0.2、openpyxl 3.1.5 |

推荐 64 位 Python 3.11–3.13。贴图生成、4 倍超分和自然纹理扩充会优先使用 CUDA，没有可用的 CUDA 设备时自动使用 CPU。结构延续的几何计算、图像拼接与 PNG 编码仍在 CPU 上执行。

### Windows 与 NVIDIA 显卡

本机配置使用 Python 3.12、PyTorch 2.8.0 和 torchvision 0.23.0 的 CUDA 12.8 构建。已经配置好时直接双击「启动演示.cmd」。重新配置时请先关闭项目的运行进程，在项目根目录用 PowerShell 执行以下命令。已有 `.venv` 时跳过第一行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
.\.venv\Scripts\python.exe app.py
```

首页右上角显示「GPU · CUDA」或「CPU」。绿色提示条会标明实际加载生成器的显卡型号，也可查看 `/api/health` 中的 `model.device` 和 `model.device_name`。在不同设备上使用同一个种子时，生成器沿用相同的输入噪声，浮点运算仍可能造成少量像素差异。扩图已训练的权重也可以直接加载到显卡上，首次上传新图才需要训练。

### 常规安装

```powershell
# 在仓库根目录；完整说明见 README.md 的“本地运行”
python -m pip install -r requirements.txt
python app.py --no-open --port 8501
```

## 2. 启动参数与默认值

`app.py` 的参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 只监听本机回环地址；改为 `0.0.0.0` 会把无鉴权的本地演示服务暴露给其他主机，不建议 |
| `--port` | `8501` | 本地端口；占用时可用例如 `--port 8510` |
| `--no-open` | 关闭（即默认自动打开浏览器） | 不自动启动浏览器，适合远程终端和自动化 |

`src/config.py` 中的共享默认值：`SERVER_HOST=127.0.0.1`、`SERVER_PORT=8501`、`DEFAULT_MATERIAL=gravel`、`DEFAULT_SEED=2026`、`DEFAULT_MODE=circular`。接口返回的 `defaults` 与服务端解析缺省请求参数都读取这里，避免命令行和网页不一致。

网页查询参数：`seed`（0–4294967295 的整数）、`mode`（`circular`/`zeros`）、`material`（`gravel` 或 `grass`，需对应权重）、`size`（128 或 512，高清需要超分权重）、`compare=1`（打开三组对照）、`seam=1`（打开接缝居中）。实际生成仍受服务端白名单与范围校验约束。

地图扩充入口为 `/expand`，可用 `/expand?compare=1` 查看示例对照。单图训练不依赖预训练权重，任务与缓存保存在 `results/expansions/`。草地与高清贴图的权重文件见[模型说明](../models/README.md)。

自我验证入口为 `/expand?validate=1`。向 `POST /api/expand?validate=1&seed=2026` 提交原始图片字节，宽高均需至少 128 像素。保留默认方向和倍数。通过 `GET /api/expand/<id>` 查询进度，完成后读取 `scores.methods` 下的 `tile`、`mirror` 和 `ai`。其中 `size` 是训练区尺寸，`plan` 记录完整画布和中心坐标，`original.png` 为完整原图。评分定义见[自我验证](../README.md#自我验证)。

## 3. 模型与路径配置

所有路径定义在 `src/config.py`：

| 常量 | 位置/值 | 说明 |
|---|---|---|
| `PROJECT_ROOT` | 仓库根目录 | 从 `src/config.py` 位置推导，不依赖启动目录 |
| `REFERENCE_DIR` | `data/reference/` | 公开 CC0 原始参考图与来源说明 |
| `PROCESSED_DIR` | `data/processed/` | 预处理后的 128 × 128 RGB PNG |
| `MODEL_DIR` | `models/` | 默认整合版权重目录，同时保留 A 的 `gravel/` 子目录约定 |
| `RESULT_DIR` / `OUTPUT_DIR` | `results/`、`results/outputs/` | 运行时图像、测试日志，整个目录被 Git 忽略 |
| `IMAGE_SIZE` / `TILE_GRID` | `128` / `3` | 单图尺寸、展示与平铺网格 |
| `SEED_MIN` / `SEED_MAX` | `0` / `4294967295` | 32 位无符号整数种子范围；布尔值会被拒绝 |

默认整合版权重：

- 普通零填充：`models/gravel_zeros.pt`，输出与填充模式 `zeros` 绑定；
- 循环填充：`models/gravel_circular.pt`，输出与填充模式 `circular` 绑定；
- 由 `training/train.py` 训练，checkpoint 只保存网络状态、模式、版本和训练设置；加载使用 `weights_only=True`，并校验 `gravel-v1`、填充模式、参考图 SHA-256 与两版训练设置一致；
- 文件按 `.gitignore` 不提交，从 [v1.0.0 权重 Release](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip) 获取；当前权重哈希与 `experiments/summary.json` 的 `hashes` 一致。

成员 A 参考权重：`models/gravel/zeros.pt`、`models/gravel/circular.pt`。由 `training.a_texturenet.train` 生成，默认也不入库；`src/a_model_texturenet.py` 缺权重时抛出 `FileNotFoundError`。该加载器只读取自身 checkpoint，现同样使用 `weights_only=True`；不要加载来源不明的 `.pt`。

替换权重、参考图或模型代码后需重启服务。默认后端状态、占位标记与缓存依赖进程启动时的加载结果；不能只重命名权重文件，也不能只替换一版而保持另一版训练设置不一致。

## 4. 数据预处理配置

`src/data_prep.py` 的质量阈值在 `QUALITY_THRESHOLDS` 中：短边 ≥ 512、亮度均值 30–225、灰度标准差 ≥ 22、拉普拉斯方差 ≥ 60、阴影指数 ≤ 0.35、过曝/欠曝比例 ≤ 0.05。阈值是工程初值，针对一张公开碎石联调图；换材质必须重新校准。

```powershell
# 默认输入/输出与报告；--fixtures 还会重建 tests/fixtures 下两张退化测试图
python -m src.data_prep --fixtures
# 使用新参考图时显式指定；仓库内路径在报告中写为相对路径
python -m src.data_prep --input data/reference/你的新图.jpg --output data/processed/gravel_128.png --report data/preprocessing_report.json
```

只做中心正方形裁剪、LANCZOS 缩放、转 RGB，不加锐化/调色滤镜。更换参考图后默认两版必须重训；A 的参考实现也读取原始照片，需按自己的训练说明重训或说明其与默认参考图不同的边界。

## 5. 训练、评估与缓存

- VGG16 默认缓存位于 `%USERPROFILE%\.cache\torch\hub\checkpoints\`（Linux/macOS 为 `~/.cache/torch/hub/checkpoints/`）。非默认位置可设 `TORCH_HOME`，例如 `$env:TORCH_HOME = (Resolve-Path ..\torch-home).Path`（按实际缓存位置替换）。
- 默认训练日志：`experiments/training/{zeros,circular}.{csv,json,png}` 与 `experiments/samples/`、`experiments/survey/`，属于已提交证据；重跑会覆盖。
- A 参考训练默认写权重到 `models/gravel/{mode}.pt`，日志到不入库的 `results/training/`；固定证据在 `training/records/`。A 的 `--weights`、`--run-dir`、`--device`、`--steps` 等选项可用 `python -m training.a_texturenet.train --help` 查看。训练先写 `.pt.tmp` 再原子替换目标权重。
- 默认生成过程的运行时缓存键为 `(material, mode, seed, 指纹)`；条数超过约 128 条后在下一次未命中时整体清空，并非严格的 LRU，重启即清空。A 参考加载器按 `(权重路径, 修改时间, 设备)` 缓存已加载网络。
- `启动演示.cmd` 设置 `PYTHONUTF8=1`；A 的包初始化设置 `KMP_DUPLICATE_LIB_OK=TRUE` 作为部分 Windows 环境的 OpenMP 兼容开关，不覆盖外部已有值，不建议作为全局环境配置。

## 6. 可选历史报告工具

`requirements-tools.txt` 仅用于 `tools/` 中重新生成旧版 Word / PPT / Excel 材料；不安装也不影响应用、训练和自动化测试。历史快照的数字、占位说明与当前整合版不同，具体输入输出与覆盖风险见 [tools/README.md](../tools/README.md)。`tools/package_project.py` 只用标准库，但打包前要求本地默认权重与评估哈希匹配。

## 7. 地图扩充参数

将图像文件作为二进制请求体发送至 `POST /api/expand?direction=all&scale=2&seed=2026&mode=structure&pixel=1`，设置 `Content-Type: application/octet-stream`。追加 `&validate=1` 可留出外围进行验证，程序只用中心区域复原到原图尺寸。用响应中的 `id` 查询 `GET /api/expand/{id}`，完成后用 `GET /api/expand/{id}/export` 下载 PNG。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `mode` | `texture` | 上传界面发送 `auto` 启用智能优选。省略参数时沿用 `texture`。`structure` 优先检测规则，匹配失败后使用纹理模型。`pretrained` 指定预训练微调，需要 `models/ground_prior_v1.pt`。 |
| `pixel` | `0` | 设为 `1` 时跳过纹理模型的混色修复，保证新增像素颜色来自解码后的已知 RGB 样本。 |
| `validate` | `0` | 设为 `1` 时，三种方法都只使用中心区域。留出的外围只用于评分。 |

任务记录中的 `mode` 表示请求选项，`strategy` 表示实际执行的方法。结构模式先尝试周期、道路和整数平移，再检查带噪重复和透视砖缝。几何和沿纹路方法正式生成时无需训练。

| `strategy` | 含义 | 结果字段 |
|---|---|---|
| `periodic` | 双向重复图案 | `period=[横向周期, 纵向周期]` |
| `road` | 单条带噪直路 | 方向 `vector`、垂直于道路方向的宽度 `band_width`（像素）和已知区拟合交并比 `fit_iou` |
| `junction` | 水平与竖直道路交汇 | `arms` 为 3 或 4，`widths` 为竖路与横路的宽度，`fit_iou` 为已知区拟合交并比 |
| `curve` | 平缓弯道 | `axis` 为延伸轴 x 或 y，`band_width` 为另一轴方向的截面宽度，另有 `fit_iou` |
| `wave` | S 形弯道 | 延伸轴 `axis`、截面宽度 `band_width`、估计波长 `wavelength` 和 `fit_iou` |
| `crossing` | 两条斜交道路 | `arms=4`、两条路的截面宽度 `widths` 和 `fit_iou` |
| `tracks` | 沿斜向道路或轨道选取图块 | `selection.tracks` 记录是否转置、斜率和沿线匹配置信度 |
| `lanes` | 沿植被间的道路出口引导拼接并对齐路肩 | 和 `tracks` 一样使用 64 步微调或单图训练 |
| `linear` | 直线整数平移 | `vector=[水平步长, 垂直步长]` |
| `pattern` / `grid` | 重复图案或带噪格纹 | `period` 为横、纵估计周期 |
| `skew` | 斜向重复 | `vectors` 为两个独立平移向量 |
| `paving` | 透视砖缝与整砖取样 | `pitch` 为矫正后两个方向的间隔 |
| `directional` | 沿局部切线延伸，独立拟合光照 | `axis` 为 x 或 y |
| `multiscale` | 同时匹配原像素和 4 × 4 邻域均值 | 与自然纹理共用正式模型 |
| `compact` | 从当前样本学习，小块拼接 | 64 步训练记录或缓存信息 |
| `pretrained` | 从预训练模型微调，小块拼接 | 64 步微调记录或缓存信息 |
| `texture` | 单图纹理模型 | 训练记录或缓存信息 |

### 智能优选的试扩评分

`mode=auto` 在 `probe` 阶段取已知区域的中心窗口，保留原分辨率，宽高各不超过 1024 像素。每个方向的留边宽度为该边长整除 18，至少 8 像素。试扩算法看不到留边。自然纹理、多尺度和小块拼接共用 16 步 CPU 临时模型。预训练候选另行微调 16 步，缺少权重时自动跳过。临时模型不写入正式缓存。正式生成用全部可见样本，按所选方法训练或复用 64 步或 500 步模型。若同时启用 `validate=1`，上述流程只接收验证中心。

完成后 `selection` 包含内部试扩的 `size`、`center`、留出像素数 `pixels`、外观分类 `kind`、候选列表 `candidates` 和最终选择 `chosen`。外观分类依据亮度变化方向、颜色和对比度估计，不能识别场景语义。

候选先按归一化综合误差 `error` 从小到大排序。若几何道路在内部试扩留边上的路面交并比 `road_iou` 达到 0.93，则优先保留。其次考虑 `error` 不超过最低值 1.15 倍的道路出口或斜线引导候选。每组内仍按误差排序。几何或引导候选在全部可见区域复核失败时标记 `rejected`，再尝试下一名。

图案结构误差占 30%，对比去除光照和细噪声后的中尺度亮度变化。余下 70% 由像素误差、颜色分布差、梯度误差、接缝差、多距离跨边连续性误差、精确重复率差按 25、15、10、15、25、10 加权。权重是启发式设置。试扩误差与正式验证分数 `scores` 使用不同区域，不能直接比较。程序会对每次输出逐像素校验已知矩形。

`src/road.py` 按颜色分出路面和背景，用完整横截面估计直线方向，以分母不超过 16 的分数近似斜率。陡斜线交换坐标轴重试。拟合必须与已知区域的路面掩码达到至少 0.96 的交并比，且路面接触至少两条边。两类颜色分别按原样取样，固定随机源与请求种子无关。自我验证时拟合和取色仅使用中心，`fit_iou` 不涉及留出的外围。

路口根据四边内侧各三列或三行像素检测出口，要求相对的出口对齐。弯道要求两端的截面完整且至少 95% 的截面只有一个连续色带，沿中心线拟合二次曲线。向外走到已知跨度的一半后转为切线，限制远处的偏移。两种规则均要求已知区拟合交并比不低于 0.96。

以上规则不匹配时，`src/road_shapes.py` 尝试按对边出口拟合斜交道路，或用完整截面的宽度补足被裁切的截面，再拟合正弦弯道。通过已知区交并比检查后，路面和背景分别取样，优先使用完整的 8 × 8 或 4 × 4 图块。直路还会沿走向复用相同横向位置的材质。

实拍图中，`src/tracks.py` 比较两个跨度的灰度匹配结果，确认斜向纹路的方向。`src/verges.py` 在植被较多的场景中追踪画面边缘的路面色带，用可见路肩估计延伸方向，再通过掩码约束图块选择。汇入车道只有一侧路肩稳定时，沿稳定侧的切线延伸。远处的路网、田块边界和标线未必符合真实场景。

为兼容旧客户端，验证结果的第三组仍使用 `scores.methods.ai`，请结合 `strategy` 解读。旧任务缺少这些字段时按 `texture` 和未开启保色处理。

`src/structure.py` 在每个轴上最多检查 256 像素的周期，且已知区域每个轴至少要有两个完整周期。直线检测使用各分量绝对值不超过 8 的整数位移，并复核更远处的匹配。阈值随样本对比度变化，RGB 平均绝对差上限为 8（0–255）。大周期、低对比度、透视或曲线图案不一定能匹配。

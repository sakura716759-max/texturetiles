# 参考图来源与许可

## grass_reference.png

草地使用 ambientCG 的 [Grass 004](https://ambientcg.com/view?id=Grass004)，按 [CC0 1.0](https://docs.ambientcg.com/license/) 发布。2026-12-21 获取 [1K JPG 材质包](https://ambientcg.com/get?file=Grass004_1K-JPG.zip)。只使用其中的 `Grass004_1K-JPG_Color.jpg`。从 1024 × 1024 的 RGB 图中取右上角 512 × 512 区域，坐标范围 x 为 [512, 1024)，y 为 [0, 512)，保存为 PNG。该区域通过原项目六项质量检查，详见 [预处理记录](../grass_preprocessing.json)。两版草地生成器使用其 128 × 128 缩图，超分模型使用该区域的随机裁块。

扩充页内置样例 `data/expansion_demo/original.png` 从上述参考图裁出 x 为 [64, 448)、y 为 [128, 384) 的地面区域。`map.png` 为同一张样本四周扩充 2 倍的结果，种子为 2026。训练记录见同目录 `status.json`。

## gravel_reference.jpg

- **文件**：`data/reference/gravel_reference.jpg`
- **尺寸**：512 × 512
- **颜色**：RGB（由灰度图转存，三个通道数值相同）
- **来源**：scikit-image 数据模块的 `skimage.data.gravel()`
- **原始来源**：CC0Textures, *Gravel04*（<https://cc0textures.com/view.php?tex=Gravel04>）
- **许可**：CC0 1.0 Universal（公共领域贡献）
- **处理方式**：scikit-image 提供的 512 × 512 灰度图 → 转存为 RGB JPEG，用于本项目开发联调的参考图和界面演示。
- **获取日期**：2026-12-15
- **说明**：这是**公开 CC0 参考图**，不是组员自行拍摄的照片。课程要求组内拍摄时，请按 `docs/photo_capture_checklist.md` 重新拍摄，并把新文件替换到本目录，同时保留原始照片、更新 `data_sources.csv` 和本文件。

## 独立扩图测试素材

本轮采用 ambientCG 的 [Grass 001](https://ambientcg.com/view?id=Grass001)、[Grass 005](https://ambientcg.com/view?id=Grass005)、[Gravel 001](https://ambientcg.com/view?id=Gravel001)、[Ground 037](https://ambientcg.com/view?id=Ground037)，均来自各自的 1K JPG 包，按 [CC0 1.0](https://docs.ambientcg.com/license/) 发布。取每份包内的 `*_1K-JPG_Color.jpg`，按原始像素截取中心 320 × 224。Gravel 001 原始尺寸为 1024 × 728，其他三份为 1024 × 1024。这里按独立材质计数，不假设它们都是实拍照片。

裁剪结果位于 `web/holdout/*_truth.png`。同目录的 `index.json` 记录原始 RGB 像素的 SHA-256 和三组指标。可将四份原始包按素材编号命名（例如 `Grass001.zip`），运行 `python -m experiments.evaluate_holdout --archives 素材目录` 复现裁剪和训练。无需下载即可从仓库内裁剪好的样本复测。

## 人工退化测试图

`tests/fixtures/gravel_blurred.jpg` 和 `tests/fixtures/gravel_shadowed.jpg` 由上述参考图人工退化得到，仅用于验证质量筛选规则，不参与训练：

- 模糊：高斯模糊，radius = 3；
- 强阴影：从左到右叠加 1.0 → 0.45 的亮度梯度。

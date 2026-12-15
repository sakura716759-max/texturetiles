# 参考图来源与许可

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

## 人工退化测试图

`tests/fixtures/gravel_blurred.jpg` 和 `tests/fixtures/gravel_shadowed.jpg` 由上述参考图人工退化得到，仅用于验证质量筛选规则，不参与训练：

- 模糊：高斯模糊，radius = 3；
- 强阴影：从左到右叠加 1.0 → 0.45 的亮度梯度。

# 数据目录说明

```
data/
├── reference/                 原始参考照片（保留，不覆盖）
│   └── gravel_reference.jpg
├── processed/                 预处理后、固定 128×128 RGB 的参考/展示图
│   └── gravel_128.png
├── data_sources.csv           来源、作者、许可、日期和用途清单
├── preprocessing_report.json  程序生成的质量指标与阈值检查
└── preprocessing_report.md    人可读的数据处理记录
```

## 当前版本

第一版只支持**灰色碎石**一种材质。参考图为公开 CC0 数据，用于让 C 的界面和功能测试先跑通；组内正式拍摄后，应：

1. 原始照片另存到 `reference/`，不要覆盖旧文件，文件名包含日期和场景，如 `gravel_20261220_outdoor_01.jpg`；
2. 在 `data_sources.csv` 增加一行，填写拍摄者、日期、地点/场景、设备和许可（自拍图一般填“组内原创”）；
3. 运行 `python -m src.data_prep --input <新图> --output data/processed/gravel_128.png --report data/preprocessing_report.json`；
4. 如果质量检查失败，按输出的 `failed` 项重拍，而不是用滤镜“救图”；
5. 让成员 A 用新图重新训练并替换权重，C 再重新跑功能测试。

## 输出规格

- 单张贴图：128 × 128、RGB、PNG；
- 平铺预览：3 × 3 拼接，即 384 × 384；
- 预处理只做中心正方形裁剪、LANCZOS 缩放到 128 × 128、转 RGB；不做锐化、调色或美颜，避免改变纹理统计。

## 数据与模型的关系

本项目没有分类标签，也不做训练/验证/测试集划分。参考图的作用是提供目标纹理的统计特征；训练完成后，模型输入是新的随机噪声，不需要为每组噪声准备“标准答案”。

成员 A 的训练脚本默认从 `data/reference/gravel_reference.jpg`（512×512）中随机裁 128×128 小块作为每一步的纹理目标，并可选做水平/垂直翻转；这属于训练阶段的增强，不是 C 对参考图的预处理。`data/processed/gravel_128.png` 仍用于质检、展示和固定尺寸参考。两个填充模式使用同一份参考图和同一组 seed；如果换用了 `processed/gravel_128.png` 作为唯一训练图，翻转带来的样本多样性会减少，并且两种模式仍必须保持相同设置。

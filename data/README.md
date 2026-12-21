# 数据目录说明

```
data/
├── reference/                 原始参考照片（保留，不覆盖）
│   ├── gravel_reference.jpg
│   └── grass_reference.png
├── processed/                 预处理后、固定 128×128 RGB 的训练输入
│   ├── gravel_128.png
│   └── grass_128.png
├── expansion_demo/            公开草地扩图示例与任务信息
├── validation_demo/           草地还原图和验证成绩，原图与 expansion_demo 共用
├── grass_preprocessing.json   草地预处理记录
├── data_sources.csv           来源、作者、许可、日期和用途清单
├── preprocessing_report.json  程序生成的质量指标与阈值检查
└── preprocessing_report.md    人可读的数据处理记录
```

## 当前版本

灰色碎石与彩色草地使用仓库中的公开 CC0 数据训练。地图扩充示例使用同一份草地素材，详见[来源与许可](reference/CREDITS.md)。

如果课程要求自行拍摄，请在项目副本中按以下流程替换并重做实验。

1. 原始照片另存到 `reference/`，不要覆盖旧文件，文件名包含日期和场景，如 `gravel_20261220_outdoor_01.jpg`；
2. 在 `data_sources.csv` 增加一行，填写拍摄者、日期、地点/场景、设备和许可（自拍图一般填“组内原创”）；
3. 运行 `python -m src.data_prep --input <新图> --output data/processed/gravel_128.png --report data/preprocessing_report.json`；
4. 如果质量检查失败，按输出的 `failed` 项重拍，而不是用滤镜“救图”；
5. 默认整合版用 `python -m training.train --mode both --steps 2000 --seed 716 --batch 4 --lr 0.002` 重训并替换两版权重；成员 A 的独立参考实现通过 `python -m training.a_texturenet.train` 单独重训，两套权重路径不同；
6. 重新运行 `python -m experiments.evaluate --vgg`、`python -m experiments.figures` 和 `python tests/run_tests.py`，按结果更新报告、演示、截图和发布材料；重跑前先备份原有实验记录。

## 输出规格

- 单张贴图：128 × 128、RGB、PNG；
- 平铺预览：3 × 3 拼接，即 384 × 384；
- 预处理只做中心正方形裁剪、LANCZOS 缩放到 128 × 128、转 RGB；不做锐化、调色或美颜，避免改变纹理统计。

## 数据与模型的关系

本项目没有分类标签，也不做训练/验证/测试集划分。参考图的作用是提供目标纹理的统计特征；训练完成后，模型输入是新的随机噪声，不需要为每组噪声准备“标准答案”。

默认整合版按材质读取 `processed/gravel_128.png` 或 `processed/grass_128.png`；成员 A 的参考训练脚本读取 `reference/gravel_reference.jpg` 并随机裁 128×128 小块。`tests/fixtures/` 中两张人工退化图只用于质量筛选测试，不进入训练。

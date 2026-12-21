# 训练记录与实验证据

本目录是成员 A 模型交付时固定的静态记录，全部使用仓库中的真实权重生成，不是联调占位图。

> **权重不随仓库提交**：这里记录的 A 权重是 `feature/model-a` 分支/本地训练产物；main 只保留
> 训练代码和这些证据图。需要复跑时，先用 `python -m training.a_texturenet.train` 训练，
> 或从 A 处获取两个 `.pt` 文件放到 `models/gravel/`。当前界面默认使用 B 的整合模型。

## 子目录

| 路径 | 内容 |
|---|---|
| `gravel_zeros/` | 普通零填充：训练前/中/后过程图、loss 曲线、`history.json`、训练配置和结果 |
| `gravel_circular/` | 循环填充：同上 |
| `training_evolution_zeros.png` / `training_evolution_circular.png` | 把 0 / 300 / 600 步过程图拼成一张长图 |
| `singles_zeros.png` / `singles_circular.png` | 用最终权重、种子 0–3 生成的 128×128 单图（2 倍显示） |
| `tiled_zeros.png` / `tiled_circular.png` | 上述单图的 3×3 平铺预览 |
| `comparison_zeros_vs_circular.png` | 同一参考裁剪、同一种子的普通版/循环版对照 |
| `gravel_reference_crop_128.png` | 从当前参考图中心裁出的 128×128 对照块 |
| `training_pipeline.png` | 训练与推理流程图 |

## 复现信息

- 参考图：`data/reference/gravel_reference.jpg`（512×512，CC0 联调图）；
- 训练步数 600、batch size 4、Adam 初始学习率 1e-3、余弦退火到 1e-4；
- 随机种子 1234；两个模式除 `--padding-mode` 外设置相同；
- 权重：`models/gravel/zeros.pt`、`models/gravel/circular.pt`；
- 训练代码：`training/a_texturenet/`；
- 说明文档：`training/README.md`。

`results/` 下的运行输出不会入库；本目录中的图片是最终实验证据。重新运行训练或报告图脚本时，
请有意决定是否覆盖本目录中的已提交记录。

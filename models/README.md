# 草地与碎石模型及权重约定

本目录保存两套并行模型的文件约定，**权重文件全部按 `.gitignore` 约定不入库**；单独克隆或下载自动生成的 Source code 压缩包时，需要另取权重或重新训练。

## 默认整合版（B）

- 文件：`gravel_zeros.pt`（普通零填充）、`gravel_circular.pt`（循环填充），各约 284 KiB。
- 入口：`src/a_model.py`（历史文件名）→ `src/generator.py`；界面、三组对照与 `experiments/` 使用这两份权重。
- 生成：两版各训练 2,000 步，由 `training/train.py` 写出；仅包含 `state_dict`、填充模式、网络版本与训练设置，不执行 pickled 代码，加载器使用 `weights_only=True`。
- 获取：只有源码时，可将 [v1.0.0 权重包](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip) 解压到项目根目录，使两个 `.pt` 位于本目录；或在已有 VGG 缓存的训练环境中运行 `python -m training.train --mode both --steps 2000 --seed 716 --batch 4 --lr 0.002`。
- 校验：加载时核对 `gravel-v1`、填充方式、当前 `data/processed/gravel_128.png` 的 SHA-256，并检查两版训练设置与参考图一致。当前权重 SHA-256 见 [实验汇总](../experiments/summary.json) 的 `hashes` 字段；也可以通过 `python tools/package_project.py` 打包前自动校验。
- 替换任意一份权重、参考图或模型代码后请重启服务；不能只重命名权重文件，也不能只改一版。

## 彩色草地

草地版包含 `grass_zeros.pt`、`grass_circular.pt` 两个 RGB 生成器（各 70,299 个参数）和 `grass_sr4.pt` 高清权重（260,115 个参数）。这三份权重与碎石模型分开加载。若缺少草地生成器，网页禁用草地选项。缺少草地高清权重时，草地仍可按 128 × 128 预览和导出。训练命令见[项目说明](../README.md)。

## 碎石高清增强

高清演示包另含 `gravel_sr4.pt`（258,961 个参数）。它在原有生成器之后运行，输出 512 × 512 RGB 贴图。训练入口为 `python -m training.train_sr`，训练 3,000 步。加载时验证版本和 512 × 512 参考照片的 SHA-256。v1.0.0 发布包不含此文件，缺少时仍可使用原版。更换权重后重启服务。

## 单图扩充

地图扩充使用独立的自监督卷积网络，直接从输入图像训练。缓存位于 `results/expansions/models/`，和固定材质的生成器、超分权重分别保存。无需下载任何预训练权重即可使用扩图页。

「预训练微调」另需 `models/ground_prior_v1.pt`，可以从预训练扩图版的权重包提取，也可以按[预训练说明](../docs/pretraining.md)复现。缺少时智能优选会跳过这一项。本次实验权重的 SHA-256 为 `14918fe710d537ceb73e5d7d23e5dda561d3a6ce52b12d801ca166364c73b9a4`。

## 可选的扩图接缝修复

将 `ground_seams_v1.pt` 放在 `models/` 下。智能优选和预训练微调会按需处理新增区域的接缝。单步 PPO 策略在保留原样、调色、GAN 修复和减半修复之间选择。像素风保色模式跳过这一步。缺少该权重时，扩图仍可运行。

复现时先运行 `python -m training.train_seam --download` 校验和补齐素材，再运行 `python -m training.train_seam` 训练。训练脚本在[原有清单](../docs/pretraining.md)基础上加入[额外纹理](../data/seam_textures.json)，按原图划分为 320 张训练图、20 张验证图和 28 张测试图。发布包中的接缝权重 SHA-256 为 `2810c668c0099407cabebc21c596b5371b9d2a031dcf993792d60d6e8463da24`。

## 课程包的八份权重

课程包保留六份贴图与超分权重，并按原训练配置重新生成了两份独立参考权重。核对值见 [PR9 记录](../experiments/validation_pr9.json)。这两份复现文件用于测试独立实现，历史训练记录仍对应原提交。运行 `python tools/package_project.py --course` 会先实际加载模型并推理。

## 成员 A 的独立参考实现

- 文件：`gravel/zeros.pt`、`gravel/circular.pt`；按小组约定这两份权重也不随仓库提交。
- 入口：`src/a_model_texturenet.py` → `training/a_texturenet/`；独立 `TextureGenerator`，61,571 个参数、4 个噪声尺度、600 步训练，不参与默认界面推理。
- 要复现成员 A 的原始训练记录，可从 [原始提交 bfa253d](https://github.com/sakura716759-max/texturetiles/tree/bfa253da2ee21b031a1895cd3ca8138f871b4ead/models/gravel) 下载 `zeros.pt` 和 `circular.pt`，放入本地 `models/gravel/`。主分支继续忽略这两个文件。
- 也可以用 `python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600` 与对应的 `--padding-mode circular` 重训。该加载器只读取自身 checkpoint，使用 `weights_only=True`。
- 说明：两套权重目录不同、结构不同，**不能互换或混用**；对比见根目录 [README](../README.md) 和 [训练说明](../training/README.md)。

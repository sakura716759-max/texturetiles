# 灰色碎石模型与权重约定

本目录保存两套并行模型的文件约定，**权重文件全部按 `.gitignore` 约定不入库**；单独克隆或下载自动生成的 Source code 压缩包时，需要另取权重或重新训练。

## 默认整合版（B）

- 文件：`gravel_zeros.pt`（普通零填充）、`gravel_circular.pt`（循环填充），各约 284 KiB。
- 入口：`src/a_model.py`（历史文件名）→ `src/generator.py`；界面、三组对照与 `experiments/` 使用这两份权重。
- 生成：两版各训练 2,000 步，由 `training/train.py` 写出；仅包含 `state_dict`、填充模式、网络版本与训练设置，不执行 pickled 代码，加载器使用 `weights_only=True`。
- 获取：只有源码时，可将 [v1.0.0 权重包](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip) 解压到项目根目录，使两个 `.pt` 位于本目录；或在已有 VGG 缓存的训练环境中运行 `python -m training.train --mode both --steps 2000 --seed 716 --batch 4 --lr 0.002`。
- 校验：加载时核对 `gravel-v1`、填充方式、当前 `data/processed/gravel_128.png` 的 SHA-256，并检查两版训练设置与参考图一致。当前权重 SHA-256 见 [实验汇总](../experiments/summary.json) 的 `hashes` 字段；也可以通过 `python tools/package_project.py` 打包前自动校验。
- 替换任意一份权重、参考图或模型代码后请重启服务；不能只重命名权重文件，也不能只改一版。

## 成员 A 的独立参考实现

- 文件：`gravel/zeros.pt`、`gravel/circular.pt`；按小组约定这两份权重也不随仓库提交。
- 入口：`src/a_model_texturenet.py` → `training/a_texturenet/`；独立 `TextureGenerator`，61,571 个参数、4 个噪声尺度、600 步训练，不参与默认界面推理。
- 获取：用 `python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600` 与对应的 `--padding-mode circular` 重训，或从成员 A 处获取后放入 `models/gravel/`。该加载器只读取自身 checkpoint，现同样使用 `weights_only=True`，不加载来源不明的文件。
- 说明：两套权重目录不同、结构不同，**不能互换或混用**；对比见根目录 [README](../README.md) 和 [训练说明](../training/README.md)。

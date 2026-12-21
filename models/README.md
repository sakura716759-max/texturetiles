# 灰色碎石模型

本地提交包在此目录包含 gravel_zeros.pt 和 gravel_circular.pt，每份约 284 KiB。两者均由 training/train.py 生成，仅包含 state_dict、填充方式、训练设置和预处理图的 SHA-256。两版各自训练，不可只改权重文件名。加载器使用 weights_only=True。

Git 按原有协作约定忽略权重。若只获取了源码，可将 [v1.0.0 权重包](https://github.com/sakura716759-max/texturetiles/releases/download/v1.0.0/TextureTiles-models-v1.0.0.zip) 解压到项目根目录，或运行 `python -m training.train`。更换权重后请重启服务。文件哈希见 [实验汇总](../experiments/summary.json) 的 hashes 字段。

成员 A 的独立参考实现使用另一套权重路径 `models/gravel/zeros.pt`、`models/gravel/circular.pt`（61,571 参数，600 步）。按小组约定这两份权重**不随仓库提交**；如需运行 `src/a_model_texturenet.py`，请用 `python -m training.a_texturenet.train` 训练，或从 A 处获取后放入该目录。当前主界面默认仍使用上文的 `gravel_zeros.pt` / `gravel_circular.pt` 整合版权重。

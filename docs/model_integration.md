# 模型与应用接口

```python
from src.a_model import validate_models, generate_texture
validate_models()
image = generate_texture("gravel", 2026, "circular")
image.save("sample.png")
```

材质可选 `gravel` 或 `grass`，种子取 0 至 4294967295 的整数，mode 取 zeros 或 circular。两种材质都在 CPU 上用独立随机数生成器采样。推理优先使用 CUDA，未检测到可用显卡时使用 CPU。默认输出 PIL RGB，128 × 128。网页接口 `/api/generate` 和 `/api/export` 支持 `size=512`，需要对应材质的超分权重。贴图三组对照使用 128 × 128。

`src/a_model.py` 是合并前遗留的文件名，当前是默认的 B 整合版入口；默认权重 `models/gravel_{zeros,circular}.pt` 使用 `torch.load(..., weights_only=True)`。加载时由 `src.a_model.validate_models` 核验权重版本/填充标记、参考图 SHA-256、训练参数和网络形状。`src.inference.generate_texture` 包装模型并提供进程内缓存。缺依赖、缺权重或权重不匹配时，只允许界面联调使用明确标注的占位图；启动器 `启动演示.cmd` 会先校验并阻止无权重启动。`experiments.evaluate` 直接调用真实模型，禁止占位。

POST /api/generate 的 JSON 入参为 material、seed、mode。结果保留单图、平铺图、移位单图和移位平铺图的 URL，并添加 comparison 数组，按 crop、zeros、circular 顺序给出三视图和各自的 metrics。GET /api/export 只导出选择的模式，始终保留原像素。换模型请重启应用。

成员 A 的独立参考实现位于 `src/a_model_texturenet.py`，使用 `training/a_texturenet/` 和 `models/gravel/{zeros,circular}.pt`。它不是当前界面的默认入口，权重也不随仓库提交，加载器同样使用 `weights_only=True`；当前默认仍为 `src/a_model.py`（B 整合版，历史文件名保留兼容）。A 的训练与答辩材料见 `training/README.md`、`docs/member_a_defense.md`。完整配置与目录职责见 `docs/configuration.md`、`docs/architecture.md`。

# 模型与应用接口

```python
from src.a_model import validate_models, generate_texture
validate_models()
image = generate_texture("gravel", 2026, "circular")
image.save("sample.png")
```

材质固定为 gravel，种子取 0 至 4294967295 的整数，mode 取 zeros 或 circular。两种推理均在 CPU 上通过独立随机数生成器采样，不改变其他请求的噪声。输出 PIL RGB，128 × 128。

加载时由 src.a_model.validate_models 核验权重标记、参考图哈希、训练参数和网络形状。src.inference.generate_texture 包装模型并提供缓存。缺依赖或缺少匹配的模型时，只允许界面联调使用明确标注的占位图。experiments.evaluate 直接调用真实模型，禁止占位。

POST /api/generate 的 JSON 入参为 material、seed、mode。结果保留单图、平铺图、移位单图和移位平铺图的 URL，并添加 comparison 数组，按 crop、zeros、circular 顺序给出三视图和各自的 metrics。GET /api/export 只导出选择的模式，始终保留原像素。换模型请重启应用。

成员 A 的独立参考实现位于 `src/a_model_texturenet.py`，使用 `training/a_texturenet/` 和 `models/gravel/{zeros,circular}.pt`。它不是当前界面的默认入口，权重也不随仓库提交；当前默认仍为 `src/a_model.py`（B 整合版）。A 的训练与答辩材料见 `training/README.md`、`docs/member_a_defense.md`。

# 模型对接约定（C ↔ A）

**状态：已接通。** `src/a_model.py` 已提供，两个权重随仓库放在
`models/gravel/`，界面适配层不需要改动。

## 1. 最小接口

成员 A 在 `src/a_model.py` 暴露：

```python
MODEL_LABEL = "多尺度纹理生成器（成员 A）"
MODEL_VERSION = "a-v1"


def generate_texture(material: str, seed: int, mode: str = "circular"):
    """返回 128×128 RGB 的 PIL.Image。"""
```

只要这个函数可用，C 的页面、3×3 平铺、接缝检查和 PNG 导出都不需要改动。

## 2. 调用链

```
浏览器
  └─ POST /api/generate {material, seed, mode}
       └─ src/inference.py::generate_texture()
            └─ src/a_model.py::generate_texture(material, seed, mode)
                 └─ training/a_texturenet/model.py + models/gravel/{mode}.pt
       └─ src/texture_ops.py::tile_texture() / rotate_half()
            └─ 单图、3×3 平铺、接缝居中图
```

## 3. 返回类型兼容

适配层接受：

- `PIL.Image.Image`（本实现使用这种）；
- `numpy.ndarray`，形状 `(128, 128, 3)`，`uint8` 或 0~1 浮点；
- `{"image": ...}` 字典。

尺寸不是 128×128、通道不是 3、类型不支持时，接口会返回错误，不会悄悄拉伸或改成别的尺寸。A 的模块自己也会检查材质、种子范围和模式；适配层和 A 做过双重校验。

## 4. 当前实现与文件位置

| 内容 | 位置 |
|---|---|
| 生成入口 | `src/a_model.py` |
| 生成器 / Gram 损失 / 训练 | `training/a_texturenet/` |
| 权重 | `models/gravel/zeros.pt`、`models/gravel/circular.pt` |
| 训练说明 | `training/README.md` |
| 训练过程记录 | `training/records/` |

- 生成器是 61,571 个参数的小型卷积网络，输出固定为 128×128 RGB；
- 推理用同一个随机种子可复现，不同种子输出不同；
- `zeros` 是普通零填充基线，`circular` 是循环填充参考版；
- `MODEL_VERSION = "a-v1"` 会进入页面状态和缓存短指纹；
- A 的模型内部有线程锁，适配层会缓存生成图片。

**权重处理**：两个权重（约 0.25 MB/个）已通过 `.gitignore` 例外纳入仓库。它们让页面在克隆后可以直接显示真实模型输出；其余大权重、运行输出和缓存仍不入库。权重训练所用的参考图是当前仓库的 `data/reference/gravel_reference.jpg`；参考图一旦替换，旧权重不再对应当前界面里的参考照片，必须重新训练。

## 5. 联调检查清单

- [x] 同一种子连续生成两次，逐像素一致；
- [x] 相邻种子输出有变化；
- [x] `zeros` 和 `circular` 都能生成；
- [x] 返回 128×128 RGB；
- [x] 页面状态显示“A 模型已接入”；
- [x] 3×3 平铺与 PNG 导出正常；
- [x] 模型版本号写入 `MODEL_VERSION`。

## 6. 重新训练

在仓库根目录执行。首次训练需要 torchvision 下载约 528 MB 的 VGG16 预训练权重；
如果只是使用现有权重做界面演示，不需要 VGG16。

```powershell
# 普通零填充基线
python -m training.a_texturenet.train --material gravel --padding-mode zeros --steps 600

# 循环填充参考版（除 padding-mode 外保持同样设置）
python -m training.a_texturenet.train --material gravel --padding-mode circular --steps 600
```

默认会写入 `models/gravel/{mode}.pt` 和 `results/training/`。仓库中的训练记录保存在
`training/records/`；要重新生成同位置的记录，可加：

```powershell
--run-dir training/records/gravel_zeros
```

循环填充的接缝指标、三组对照和最终结论仍由成员 B 独立完成；A 提供的
`circular` 权重仅是对照条件和参考实现。

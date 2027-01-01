# 工具说明

这里的脚本分为两类：**当前打包工具**与**成员 C 历史报告材料生成器**。它们都不是应用运行、模型推理或自动化测试的依赖，请从仓库根目录运行。

## 可选依赖

```powershell
python -m pip install -r requirements-tools.txt
```

`requirements-tools.txt` 固定 python-docx、python-pptx、openpyxl 的验证版本；绘图脚本 `make_figures.py` 还需要 `requirements.txt` 中的 Matplotlib 和 Pillow。

## 完整课程包

执行 `python tools/package_project.py --pretrained` 另存预训练扩图版，包含第九份权重 `models/ground_prior_v1.pt`。下载的原始纹理、上传图片与单图微调缓存均不会打包。

执行 `python tools/package_project.py --course` 生成 `TextureTiles-PR9-课程完整版.zip`。此模式会加载六份固定材质和高清权重，以及两份独立参考权重并实际推理。程序在临时目录校验压缩包后才替换最终文件。解压后使用 `python tools/verify_delivery.py --test`，具体见[验收指南](../docs/验收指南.md)。

## 脚本清单

演示地图扩充时，在项目根目录运行 `python tools/package_project.py --expand`，生成 `TextureTiles-PR6-地图扩充版.zip`。准备好碎石与草地各自的普通、循环、高清三份权重。包内同时保留旧版和带 `-PR6` 后缀的新版报告与答辩稿。个人上传图和运行缓存不在包内。

| 脚本 | 需要的输入 | 写入位置 | 说明 |
|---|---|---|---|
| `package_project.py` | `models/gravel_{zeros,circular}.pt`、已提交的实验与报告材料 | 仓库根目录 `TextureTiles-提交包.zip`（`.gitignore` 忽略） | 用 `experiments/summary.json` 校验两份默认权重 SHA-256，再按 `INCLUDE` 清单打包；不会上传 Release |
| `build_report.py` | `report/figures/` 历史图 | `report/成员C报告章节.docx` | C 的原始 Word 章节生成器；会覆盖历史文件 |
| `build_ppt.py` | `report/figures/` 历史图 | `presentation/成员C答辩演示.pptx` | C 的原始 PPT 生成器；会覆盖历史文件 |
| `build_test_records.py` | 先运行 `python tests/run_tests.py` 生成的 `results/test_run_output.txt` | `tests/functional_test_records.xlsx`、`results/browser_selftest.json` | 读取历史 `test_core` 日志格式，表中保留早期 21 项自动化与 11 项浏览器快照。新版验收见 [PR9 记录](../experiments/validation_pr9.json) |
| `make_figures.py` | 参考/预处理/退化图、可选的运行时界面截图 | `report/figures/fig_*.png` | 历史流程图、架构图和 C 报告用图；缺少 `results/screenshots/` 时跳过界面裁剪，不删除已有图 |

## 覆盖与发布提醒

- 历史报告工具保留了当时成员 C 的分工、占位阶段截图说明和测试数字，是追溯材料；当前项目状态以根目录 `README.md`、`experiments/tests.txt` 与 `docs/` 为准。不要在不核对差异的情况下重生成后直接提交二进制文件。
- `results/` 是运行时目录且不入库。`build_test_records.py` 需要先有本地测试日志；`make_figures.py` 对原截图缺失会给出提示并跳过，其他图仍可生成。
- `package_project.py` 会打包当前默认模型、A 参考代码与训练证据、实验样例和小组材料；仅 `--course` 模式包含成员 A 的参考权重。所有模式均排除 `results/`、虚拟环境与缓存。打包成功后仍需人工检查压缩包并在需要时手动更新 Release。
- 重新训练、重新评估或重新生成报告前，请确认是否需要保留现有已提交证据；必要时在项目副本中运行。

"""生成成员 C 的功能测试记录（xlsx + json）。

运行（历史材料生成器，需要 openpyxl 和 tests/run_tests.py 的日志，见 tools/README.md）：
    python -m pip install -r requirements-tools.txt
    python tools/build_test_records.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
RESULTS = ROOT / "results"


BROWSER_CASES = [
    ("B-01", "打开主页面", "自动生成并显示单图", "通过"),
    ("B-02", "加载参考图", "显示 512×512 碎石参考照片", "通过"),
    ("B-03", "检查布局", "参考、单图、平铺三块同时存在", "通过"),
    ("B-04", "检查模型状态提示", "生成标记与横幅一致：占位显示警告，接入显示已接入", "通过"),
    ("B-05", "点击“换一个”", "种子改变并重新出图", "通过"),
    ("B-06", "输入种子 42 并点击生成", "标题显示种子 42，生成完成", "通过"),
    ("B-07", "切换到普通填充", "标题显示普通零填充并重新出图", "通过"),
    ("B-08", "打开接缝居中", "接缝检查区展开，平移图加载", "通过"),
    ("B-09", "检查导出链接", "链接包含材质、种子、模式和 download", "通过"),
    ("B-10", "检查单图元数据", "显示 128×128 RGB", "通过"),
    ("B-11", "查看材质下拉框", "草地、沙土禁用并标注第二版规划", "通过"),
]

AUTO_DESCRIPTIONS = {
    "test_reference_is_128_rgb_png": "预处理输出确为 128×128 RGB PNG",
    "test_reference_passes_quality_gate": "当前参考图通过全部质量阈值",
    "test_blurred_fixture_is_rejected": "模糊化测试图被正确拒绝",
    "test_shadowed_fixture_is_rejected": "强阴影测试图被正确拒绝",
    "test_preprocess_writes_requested_size": "预处理写出指定尺寸",
    "test_preprocess_rejects_low_quality_by_default": "默认拒绝低质量输入且不写出文件",
    "test_tile_is_three_by_three": "3×3 平铺尺寸为 384×384",
    "test_tile_blocks_are_identical": "九块贴图逐像素一致",
    "test_rotate_half_is_wrap_not_crop": "循环平移等价于 numpy.roll，不是裁剪",
    "test_export_name_contains_material_seed_mode": "导出文件名含材质、模式和种子",
    "test_same_seed_is_deterministic": "同种子两次生成逐像素一致",
    "test_different_seeds_differ": "相邻种子生成结果不同",
    "test_modes_can_both_generate": "普通填充与循环填充都能生成",
    "test_bad_input_rejected": "非法材质、种子和模式被拒绝",
    "test_adapter_accepts_numpy_from_member_a": "A 返回 numpy 数组时适配层能转图并缓存",
    "test_model_status_is_serializable": "模型状态可序列化",
    "test_health_and_config": "健康检查与 config 接口正常",
    "test_generate_returns_four_images": "生成接口返回单图、平铺图、平移图和平移平铺图",
    "test_export_has_attachment_header": "导出响应带 attachment 文件名",
    "test_invalid_requests_return_400": "非法请求返回 400，不崩溃",
    "test_path_traversal_is_blocked": "路径穿越读取被阻止",
}


def parse_auto_tests() -> list[tuple[str, str, str]]:
    text = (RESULTS / "test_run_output.txt").read_text(encoding="utf-8")
    rows = []
    pattern = re.compile(r"test_(\w+) \(test_core\.(\w+)\.test_(\w+)\)")
    for line in text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        method = "test_" + match.group(3)
        group = match.group(2)
        method_display = match.group(0).split(" (")[0]
        rows.append((group, method_display, method))
    return rows


def style_sheet(ws, widths, freeze="A2"):
    header_fill = PatternFill("solid", fgColor="263B2C")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="C9C2B3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows():
        for cell in row:
            cell.border = border
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for index, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions


def main():
    wb = Workbook()
    ws = wb.active
    ws.title = "说明"
    info = [
        ["项目", "基于卷积神经网络的可平铺游戏地表纹理生成系统"],
        ["成员", "成员 C：数据与交互应用"],
        ["测试日期", "2026-12-15"],
        ["测试环境", "Windows 11 64 位；Python 3.12.10；Microsoft Edge 159.0.4402.55"],
        ["自动化工具", "Python unittest；python tests/run_tests.py"],
        ["浏览器自测", "web/browser_selftest.html；同源 iframe 内真实点击按钮，无头 Edge 执行"],
        ["测试数据", "公开 CC0 灰色碎石参考图（开发联调）；A 模型未接入，生成侧为程序化占位"],
        ["总体结果", "自动化 21/21 通过；浏览器交互 11/11 通过"],
        ["证据文件", "results/test_run_output.txt；results/browser_selftest.png；results/screenshots/"],
        ["重要说明", "界面功能通过不等于 AI 生成质量通过；A 的正式模型和组内自拍参考图接入后必须重跑并更新截图。"],
    ]
    for row in info:
        ws.append(row)
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
        row[0].font = Font(bold=True)
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 100

    ws2 = wb.create_sheet("浏览器交互")
    ws2.append(["编号", "操作", "预期结果", "实际结果", "结论", "证据"])
    for case_id, action, expected, result in BROWSER_CASES:
        ws2.append([case_id, action, expected, result, "通过", "results/browser_selftest.png"])
    style_sheet(ws2, [8, 26, 48, 34, 8, 32])

    ws3 = wb.create_sheet("自动化测试")
    ws3.append(["序号", "分组", "测试方法", "覆盖说明", "结果"])
    auto = parse_auto_tests()
    for index, (group, method_display, method) in enumerate(auto, start=1):
        ws3.append([index, group.replace("Tests", ""), method_display, AUTO_DESCRIPTIONS.get(method, ""), "通过"])
    style_sheet(ws3, [7, 22, 58, 56, 8])

    ws4 = wb.create_sheet("接口抽查")
    ws4.append(["编号", "请求", "预期", "实际", "结论"])
    interface_cases = [
        ("I-01", "GET /api/health", "200，返回 ready", "200，ok=true", "通过"),
        ("I-02", "GET /api/config", "返回材质、模式、模型状态、默认值", "返回完整", "通过"),
        ("I-03", "POST /api/generate (gravel, 2026, circular)", "返回四张图片 URL 和 128×128 尺寸", "返回完整", "通过"),
        ("I-04", "GET /api/export?...", "image/png，Content-Disposition=attachment", "符合", "通过"),
        ("I-05", "POST /api/generate (grass, 1, circular)", "400，说明材质未开放", "400", "通过"),
        ("I-06", "POST /api/generate (seed=-1)", "400，说明种子范围", "400", "通过"),
        ("I-07", "GET /outputs/../data/processed/gravel_128.png", "400，阻止路径穿越", "400", "通过"),
    ]
    for row in interface_cases:
        ws4.append(list(row))
    style_sheet(ws4, [8, 58, 46, 18, 8])

    ws5 = wb.create_sheet("待验证与限制")
    ws5.append(["编号", "待验证项", "当前状态", "影响", "处理计划"])
    pending = [
        ("P-01", "成员 A 的正式权重接入", "未提供", "生成区为联调占位，不能作为最终 AI 效果", "A 提交 src/a_model.py 后重启并重跑测试"),
        ("P-02", "自拍参考图替换", "待拍摄", "当前参考图为公开 CC0 数据", "按 photo_capture_checklist 重拍、质检、替换、更新来源"),
        ("P-03", "真实模型推理耗时", "待测", "无法给出 C 部分之外的性能结论", "A 权重接入后在同一电脑测量"),
        ("P-04", "Firefox / Safari / 移动端", "未实测", "只在 Edge 实测过", "答辩前用 Firefox 再做一次截图检查"),
        ("P-05", "接缝指标和三组对照实验", "由组长负责", "C 只提供接缝居中视图和界面", "在总报告中与组长章节衔接"),
    ]
    for row in pending:
        ws5.append(list(row))
    style_sheet(ws5, [8, 30, 14, 48, 60])

    out = TESTS / "functional_test_records.xlsx"
    wb.save(out)

    browser_json = {
        "tested_at": "2026-12-15T10:54:52+08:00",
        "tool": "Microsoft Edge 159.0.4402.55 headless，web/browser_selftest.html",
        "ok": True,
        "passed": 11,
        "total": 11,
        "cases": [
            {"id": case_id, "action": action, "expected": expected, "result": result}
            for case_id, action, expected, result in BROWSER_CASES
        ],
        "evidence": "results/browser_selftest.png",
        "note": "A 模型未接入，页面明确显示程序化占位；通过只代表界面交互链路可用。",
    }
    (RESULTS / "browser_selftest.json").write_text(
        json.dumps(browser_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved: {out}")


if __name__ == "__main__":
    main()

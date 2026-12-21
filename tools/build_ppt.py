"""生成成员 C 的答辩 PPT。

运行（历史材料生成器，需要 python-pptx，见 tools/README.md）：
    python -m pip install -r requirements-tools.txt
    python tools/build_ppt.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
OUT = ROOT / "presentation" / "成员C答辩演示.pptx"

W, H = 13.333, 7.5
INK = RGBColor(0x1F, 0x29, 0x22)
INK_SOFT = RGBColor(0x4D, 0x5A, 0x51)
PAPER = RGBColor(0xF3, 0xEF, 0xE6)
CARD = RGBColor(0xFF, 0xFD, 0xF8)
MOSS = RGBColor(0x3D, 0x5A, 0x43)
MOSS_DARK = RGBColor(0x26, 0x3B, 0x2C)
MOSS_SOFT = RGBColor(0xDB, 0xE3, 0xD4)
CLAY = RGBColor(0xB3, 0x5B, 0x39)
GOLD = RGBColor(0xC6, 0x9B, 0x51)
LINE = RGBColor(0xD9, 0xD1, 0xC1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, x, y, w, h, text, *, size=18, bold=False, color=INK,
             font="Microsoft YaHei", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.15, margin=0.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = anchor
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = line_spacing
        run = paragraph.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def add_rich(slide, x, y, w, h, lines, *, size=18, color=INK, font="Microsoft YaHei",
             line_spacing=1.2, bullet_gap=True):
    """lines: list of (text, bold, color, font_size) or (text, bold)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(8 if bullet_gap else 2)
        text, bold = line[0], line[1]
        run_color = line[2] if len(line) > 2 and line[2] is not None else color
        run_size = line[3] if len(line) > 3 else size
        run = paragraph.add_run()
        run.text = text
        run.font.name = font
        run.font.size = Pt(run_size)
        run.font.bold = bold
        run.font.color.rgb = run_color
    return box


def add_rect(slide, x, y, w, h, fill, line=None, radius=False, transparency=0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if transparency:
        shape.fill.transparency = transparency
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.8)
    if radius:
        shape.adjustments[0] = 0.12
    return shape


def add_picture(slide, path, x, y, w=None, h=None):
    kwargs = {}
    if w:
        kwargs["width"] = Inches(w)
    if h:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def title_block(slide, kicker, title, number):
    add_text(slide, 0.65, 0.45, 12.0, 0.3, kicker, size=10, bold=True, color=CLAY, line_spacing=1.0)
    add_text(slide, 0.65, 0.78, 12.0, 0.65, title, size=27, bold=True, color=INK, font="Microsoft YaHei")
    add_text(slide, 11.95, 7.08, 0.8, 0.25, f"C · {number}", size=9, color=INK_SOFT, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.65, 7.08, 5.0, 0.25, "人工智能导论自主实验 · 成员 C", size=9, color=INK_SOFT)


def new_slide(prs, number, kicker, title, bg=PAPER):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, bg)
    title_block(slide, kicker, title, number)
    return slide


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "成员 C：数据与交互应用"
    prs.core_properties.author = "成员 C"

    # 1. cover
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, MOSS_DARK)
    add_rect(slide, 0, 0, 7.55, H, MOSS_DARK)
    add_picture(slide, ROOT / "data/reference/gravel_reference.jpg", 7.55, 0, w=5.783, h=7.5)
    # 给右侧参考图一道深色渐隐边，避免生硬切割
    add_rect(slide, 7.55, 0, 0.35, H, MOSS_DARK, transparency=25)
    add_text(slide, 0.7, 0.75, 5.8, 0.3, "人工智能导论 · 自主实验 · 第 4 题", size=11, bold=True, color=GOLD)
    add_text(slide, 0.7, 1.65, 6.5, 0.4, "成员 C：数据与交互应用", size=17, color=RGBColor(0xD8, 0xC8, 0xA2))
    add_text(slide, 0.7, 2.25, 6.4, 1.75, "可平铺游戏地表\n纹理生成系统", size=39, bold=True, color=WHITE, line_spacing=1.12)
    add_text(slide, 0.7, 4.38, 6.2, 0.9, "从一张真实地表照片，到游戏里能反复铺设的 128×128 贴图。", size=15, color=RGBColor(0xDB, 0xE3, 0xD4), line_spacing=1.35)
    add_text(slide, 0.7, 6.25, 6.3, 0.45, "思路参考：Ulyanov et al., Texture Networks, ICML 2016", size=9.5, color=RGBColor(0xB9, 0xC6, 0xB5))

    # 2. data
    slide = new_slide(prs, 2, "DATA / 数据", "先过质量关，再进模型")
    add_picture(slide, FIG / "fig_data_quality.png", 0.6, 1.62, w=12.1)
    # three facts
    add_rect(slide, 0.65, 5.78, 3.75, 0.82, CARD, LINE, radius=True)
    add_text(slide, 0.88, 5.93, 0.65, 0.35, "仅几何", size=15, bold=True, color=MOSS)
    add_text(slide, 1.58, 5.96, 2.6, 0.4, "不做锐化 / 调色 / 美颜", size=10.5, color=INK_SOFT)
    add_rect(slide, 4.65, 5.78, 3.75, 0.82, CARD, LINE, radius=True)
    add_text(slide, 4.88, 5.93, 0.65, 0.35, "6 项", size=15, bold=True, color=MOSS)
    add_text(slide, 5.55, 5.96, 2.65, 0.4, "亮度/对比度/清晰度/阴影/曝光/尺寸", size=10.5, color=INK_SOFT)
    add_rect(slide, 8.65, 5.78, 4.05, 0.82, CARD, LINE, radius=True)
    add_text(slide, 8.88, 5.93, 0.9, 0.35, "可追溯", size=15, bold=True, color=CLAY)
    add_text(slide, 9.72, 5.96, 2.8, 0.4, "来源 / 许可 / 哈希 / 实测值", size=10.5, color=INK_SOFT)
    add_text(slide, 0.65, 6.8, 12.0, 0.35, "当前参考图为公开 CC0 碎石图（开发联调）；提交前按拍摄清单换组内自拍。", size=10.5, color=INK_SOFT)
    slide.notes_slide.notes_text_frame.text = (
        "数据不是把照片丢给模型。先检查亮度、对比度、清晰度、阴影和曝光；合格才中心裁剪、缩放到128×128。"
        "不做锐化调色美颜。模糊和强阴影样本会被质量门禁拒绝。当前参考图是CC0联调图，正式提交前换自拍。"
    )

    # 3. UI
    slide = new_slide(prs, 3, "INTERACTION / 界面", "选材质 → 换种子 → 看平铺 → 导出")
    add_rich(slide, 0.65, 1.75, 4.1, 4.9, [
        ("① 材质与种子", True, MOSS, 16),
        ("第一版只开放灰色碎石；草地、沙土禁用。输入种子或点“换一个”。", False, INK_SOFT, 12),
        ("② 填充模式", True, MOSS, 16),
        ("普通填充 / 循环填充一键切换，同一种子便于比较。", False, INK_SOFT, 12),
        ("③ 三块画面", True, MOSS, 16),
        ("参考照片、单图、3×3 平铺同时看；接缝居中是检查视图，不是导出图。", False, INK_SOFT, 12),
        ("④ 导出 PNG", True, MOSS, 16),
        ("128×128 RGB，文件名带材质、模式、种子。", False, INK_SOFT, 12),
    ], size=12, line_spacing=1.15)
    add_picture(slide, FIG / "fig_interface_main.png", 4.85, 1.72, w=8.0)
    add_text(slide, 4.85, 6.2, 8.0, 0.3, "界面截图：灰色碎石 / 种子 2026 / 联调占位（A 模型尚未接入）", size=9.5, color=INK_SOFT)
    add_rect(slide, 4.85, 6.58, 7.95, 0.45, MOSS_SOFT, None, radius=True)
    add_text(slide, 5.0, 6.67, 7.65, 0.25, "generate_texture(material, seed, mode) → 128×128 RGB", size=10, bold=True, color=MOSS_DARK)
    slide.notes_slide.notes_text_frame.text = (
        "演示顺序：先选碎石和种子2026，生成；看参考、单图、3×3平铺同时出现。点换一个，看种子和石子位置变化。"
        "再切普通填充/循环填充。接缝居中只是检查视图。最后导出PNG。当前截图是联调占位，A模型接入后替换。"
    )

    # 4. seam
    slide = new_slide(prs, 4, "TILING / 平铺", "把藏在边缘的接缝，移到画面中间")
    add_picture(slide, FIG / "fig_seam_center.png", 3.95, 1.62, w=8.85)
    add_rich(slide, 0.65, 1.8, 3.05, 4.8, [
        ("3×3 平铺", True, INK, 20),
        ("同一张图重复九次，边界是否出现直线或亮度跳变一眼可见。", False, INK_SOFT, 12),
        ("半张循环平移", True, INK, 20),
        ("np.roll 把原外边缘的接缝移到画面中央；移出的像素从对侧回来，不产生黑边。", False, INK_SOFT, 12),
        ("为什么分开显示", True, INK, 20),
        ("平移后的图不是要导出的贴图；只作为检查视图，避免误操作。", False, INK_SOFT, 12),
    ], size=12, line_spacing=1.15)
    add_text(slide, 3.95, 6.22, 8.8, 0.35, "C 提供可视化检查；定量接缝指标与三组对照实验由组长负责衔接。", size=10, color=CLAY)
    slide.notes_slide.notes_text_frame.text = (
        "平铺预览用同一张图重复九次，不缩放不插值，看到的就是实际接缝。半张循环平移用np.roll，"
        "把外边缘的接缝移到中间。检查区和最终导出图分开显示，避免用户误以为导出的图错位。"
        "接缝指标和对照组实验是组长负责部分。"
    )

    # 5. tests + handoff
    slide = new_slide(prs, 5, "VERIFY / 验证", "21 项自动化 + 11 项浏览器点击全过")
    add_picture(slide, FIG / "fig_test_summary.png", 0.55, 1.62, w=7.1)
    add_text(slide, 0.65, 5.8, 7.1, 0.35, "自动化：21/21 通过 · 浏览器按钮：11/11 通过 · 日志与截图在 results/", size=9.5, color=INK_SOFT)
    add_rect(slide, 7.95, 1.7, 4.72, 2.0, CARD, LINE, radius=True)
    add_text(slide, 8.18, 1.86, 4.2, 0.35, "C 的交付", size=15, bold=True, color=MOSS)
    add_text(slide, 8.18, 2.25, 4.2, 1.3,
             "数据质检与来源清单 · 可运行界面\n平铺/接缝视图 · PNG 导出\n自动化测试与证据 · 报告与 PPT",
             size=11, color=INK_SOFT, line_spacing=1.35)
    add_rect(slide, 7.95, 3.95, 4.72, 2.18, RGBColor(0xFB, 0xF1, 0xE5), RGBColor(0xE4, 0xC2, 0x7A), radius=True)
    add_text(slide, 8.18, 4.1, 4.2, 0.35, "必须如实说明", size=15, bold=True, color=CLAY)
    add_text(slide, 8.18, 4.5, 4.2, 1.45,
             "A 的正式权重尚未接入；当前生成区是联调占位。\n参考图是公开 CC0 联调图，非组内自拍。",
             size=10.5, color=INK_SOFT, line_spacing=1.35)
    add_rect(slide, 0.65, 6.45, 12.02, 0.42, MOSS_SOFT, None, radius=True)
    add_text(slide, 0.82, 6.53, 11.7, 0.25,
             "下一步：A 交付 src/a_model.py → 重跑测试 → 替换自拍图 → 重截图；再与组长的接缝指标和对照实验合稿。",
             size=9.5, bold=True, color=MOSS_DARK)
    slide.notes_slide.notes_text_frame.text = (
        "自动化21项：数据6、图像操作4、生成适配6、HTTP5；浏览器11项真实点击。"
        "这里必须说明：通过的是界面链路，AI生成质量还没验收，因为A模型未接入；参考图也还是CC0联调图。"
        "下一步是A交付、自拍图、重跑测试、重截图，然后和组长的接缝指标、三组对照合稿。"
    )

    prs.save(OUT)
    print(f"saved: {OUT}")


if __name__ == "__main__":
    build()

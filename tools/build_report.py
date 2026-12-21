"""生成成员 C 的 Word 报告章节。

运行（历史材料生成器，需要 python-docx，见 tools/README.md）：
    python -m pip install -r requirements-tools.txt
    python tools/build_report.py
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "成员C报告章节.docx"


def set_run_font(run, size=12, bold=False, east_asia="宋体", latin="Times New Roman"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = None
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def add_body(doc, text, *, indent=True):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    if indent:
        paragraph.paragraph_format.first_line_indent = Pt(24)
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    return paragraph


def add_caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    set_run_font(run, 10.5)
    return paragraph


def add_figure(doc, filename, caption, width_cm=15.2):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(FIG / filename), width=Cm(width_cm))
    add_caption(doc, caption)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    shading.set(qn("w:val"), "clear")
    tc_pr.append(shading)


def add_table(doc, caption, headers, rows, widths_cm=None):
    if caption:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_before = Pt(6)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(caption)
        set_run_font(run, 10.5, bold=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    header_row = table.rows[0]
    tr_pr = header_row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for index, text in enumerate(headers):
        cell = header_row.cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        set_run_font(run, 10.5, bold=True)
        shade_cell(cell, "E9E5DC")
    for row in rows:
        cells = table.add_row().cells
        for index, text in enumerate(row):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            paragraph.paragraph_format.line_spacing = 1.15
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if index != 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = paragraph.add_run(str(text))
            set_run_font(run, 10.5)
    if widths_cm:
        for row in table.rows:
            for index, width in enumerate(widths_cm):
                row.cells[index].width = Cm(width)
    # 尽量让一张表完整留在同一页：每行不跨页，除最后一行外与下一行保持在一起。
    for row_index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if row_index < len(table.rows) - 1:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    return table


def add_code(doc, code):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.1
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.left_indent = Cm(0.5)
    p_pr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), "F4F1EA")
    shading.set(qn("w:val"), "clear")
    p_pr.append(shading)
    run = paragraph.add_run(code)
    set_run_font(run, 9, east_asia="宋体", latin="Consolas")
    return paragraph


def add_page_number_footer(section):
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_run_font(run, 9)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, 9)


def add_header(section):
    header = section.header
    paragraph = header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("人工智能导论自主实验 · 成员 C：数据与交互应用")
    set_run_font(run, 9)
    # 页眉下边线
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "999999")
    borders.append(bottom)
    p_pr.append(borders)


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    for name, size in [("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 12)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = None
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
        style.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.keep_with_next = True

    add_header(section)
    add_page_number_footer(section)


def build_cover(doc):
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("人工智能导论 · 自主实验")
    set_run_font(run, 14, east_asia="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(36)
    run = p.add_run("基于卷积神经网络的可平铺游戏地表纹理生成系统")
    set_run_font(run, 24, bold=True, east_asia="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    run = p.add_run("自主实验报告")
    set_run_font(run, 18, east_asia="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run("成员 C：数据与交互应用")
    set_run_font(run, 15, east_asia="宋体")

    for _ in range(3):
        doc.add_paragraph()
    fields = [
        ("课程名称", "人工智能导论"),
        ("实验题目", "第 4 题  基于卷积神经网络的可平铺游戏地表纹理生成系统"),
        ("成员 C", "____________    学号：____________"),
        ("小组成员", "____________________________________"),
        ("完成日期", "2026 年 12 月"),
    ]
    for label, value in fields:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run(f"{label}：{value}")
        set_run_font(run, 12)
    doc.add_page_break()


def build_delivery_note(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run("交付说明（提交前可删除）")
    set_run_font(run, 15, bold=True, east_asia="黑体")
    add_body(doc, "本文件只包含成员 C 负责的“数据与交互应用”部分，不包含成员 A 的模型训练和组长负责的无缝改进、对照实验。建议融入总报告时对应以下位置：", indent=False)
    for text in [
        "（1）第 1 章 → 总报告的数据集与数据预处理部分；",
        "（2）第 2 章 → 总报告的“程序运行环境”；",
        "（3）第 3 章 → 总报告的“系统总体设计”和“程序实现”；",
        "（4）第 4 章 → 总报告的“系统运行与测试”；",
        "（5）第 5 章 → 总报告的“总结与展望”中 C 负责的部分。",
    ]:
        add_body(doc, text, indent=False)
    add_body(doc, "交付状态说明：截至本文件生成时，成员 A 的生成函数尚未放入 src/a_model.py，界面为了跑通交互测试使用带醒目警告的程序化占位图，因此截图中的生成区不是最终 AI 效果。A 交付后，只需放入 src/a_model.py 并重启服务，所有测试仍可从同一入口执行；届时请用真实权重重新截图并替换第 3、4 章图片。", indent=False)
    add_body(doc, "测试状态：自动化测试 21 项全部通过；浏览器按钮交互自测 11 项全部通过。测试日志见 results/test_run_output.txt，浏览器自测截图见 results/browser_selftest.png。", indent=False)
    add_body(doc, "数据状态：当前参考碎石图是公开 CC0 数据（来源已记录），用于开发联调；正式提交前应按 docs/photo_capture_checklist.md 由组内重拍并替换，同时更新数据来源清单和参考图许可说明。", indent=False)
    add_body(doc, "随附文件：数据与来源清单、预处理脚本、参考图及预处理结果、可运行界面、自动化测试、功能测试记录、演示脚本与答辩 PPT。目录和页码由组长合并全组内容后统一生成。", indent=False)

    add_body(doc, "成员 C 的主要交付物包括：data/ 下的来源清单与预处理记录、src/ 下的数据与交互代码、web/ 下的界面、tests/ 下的自动化测试、results/ 下的测试证据，以及 presentation/ 与 docs/ 下的演示材料。逐项清单见附录 A 表 A-1。", indent=False)
    doc.add_page_break()


def build_chapter_1(doc):
    doc.add_heading("第 1 章  数据来源与预处理", level=1)
    add_body(doc, "成员 C 负责把真实地表纹理整理成模型可以读取、来源可以追溯、质量可以复核的数据。与分类任务不同，本任务不需要给每张图贴类别标签，也不把数据划分为训练集、验证集和测试集：模型从参考照片中学习纹理统计特征，训练完成后输入新的随机噪声生成贴图，因此同一材质只需要一张合格的参考纹理。第一版只实现灰色碎石一种材质，先把数据流程跑通，再扩展到草地和沙土。")

    doc.add_heading("1.1 任务对数据的要求", level=2)
    add_body(doc, "碎石参考图要同时满足“看起来像碎石”和“可以被模型学习”两个条件。前者要求画面中只有目标材质、没有明显透视或杂物；后者要求光照均匀、边缘清晰、对比度足够。若参考图本身带有大面积阴影，生成器就可能把阴影误当成材质特征，平铺后出现重复的明暗块。若照片虚焦，石子边缘的细节会消失，生成结果容易变成一团糊状纹理。因此，数据质量筛选不是形式步骤，而是决定后续训练上限的前置条件。")
    add_body(doc, "成员 C 在数据阶段只做几何和格式处理，不做锐化、调色、HDR 或美颜滤镜。原因是这些处理会改变颜色分布、边缘强度和局部对比度，使参考图不再代表真实游戏地图中的地表；一旦模型把这些后期效果学进去，铺到地图上会显得不自然。")

    doc.add_heading("1.2 数据来源与许可", level=2)
    add_body(doc, "开发联调阶段使用 scikit-image 提供的 512×512 灰度碎石图，其原始来源为 CC0Textures 的 Gravel04，按 CC0 1.0 公共领域许可使用。该图转存为 RGB JPG 后作为参考图，三个颜色通道数值相同。需要明确的是：这是公开的 CC0 参考图，不是组员自行拍摄的照片；它的作用是让 C 的预处理、界面和测试在 A 的模型尚未交付时先运行起来。正式提交前，应按拍摄清单由组内重新拍摄并替换。")
    add_table(
        doc,
        "表 1-1  参考数据来源与用途",
        ["材质", "文件", "来源与许可", "用途"],
        [
            ["灰色碎石", "data/reference/gravel_reference.jpg", "scikit-image data.gravel()；原图 CC0Textures Gravel04；CC0 1.0", "第一版训练参考图（开发联调）"],
            ["草地", "—", "待组内采集", "第二版规划，当前不开放"],
            ["沙土", "—", "待组内采集", "第二版规划，当前不开放"],
        ],
        widths_cm=[1.9, 4.7, 5.5, 3.1],
    )
    add_body(doc, "数据来源清单位于 data/data_sources.csv，除当前参考图外，还记录了由它人工退化得到的两张测试样本。参考图的详细许可说明位于 data/reference/CREDITS.md。每一行都写明是否参与训练，避免把测试图片混入参考数据。")

    doc.add_heading("1.3 采集与筛选规范", level=2)
    add_body(doc, "正式拍摄时，C 按以下规范采集和初筛：")
    for text in [
        "（1）纹理铺满画面，只出现目标地表；不拍入脚、鞋、工具、落叶、草叶和路沿。",
        "（2）镜头尽量正对地面俯拍，避免明显透视；光照均匀，优先阴天或室内散射光。",
        "（3）对焦在石子上、手要稳；短边不低于 512 px，建议保留 1024 px 以上的原图。",
        "（4）保存未经压缩或压缩程度较低的原图，不覆盖旧文件；文件名带日期和场景。",
        "（5）记录拍摄者、时间、地点或场景、设备、光照条件和许可；自拍图在来源清单中标注“组内原创”。",
        "（6）同一场景至少拍 3 张候选，先让程序自动质检，再由人眼复核是否存在程序没有识别的局部遮挡或杂物。",
    ]:
        add_body(doc, text, indent=False)
    add_body(doc, "程序质检不能完全代替人眼。阴影指数按四个象限的亮度均值计算，能识别一侧明显压暗，但对一块小阴影、反光或颜色不均匀不一定敏感。因此最终的采用决定由“程序指标 + 人工复核”共同完成，并在数据卡中保留原始记录。")

    doc.add_heading("1.4 预处理流程与实现", level=2)
    add_figure(doc, "fig_data_pipeline.png", "图 1-1  参考纹理预处理流水线", 15.5)
    add_body(doc, "预处理入口是 src/data_prep.py。程序读取参考照片后先转 RGB，再计算亮度、对比度、清晰度、阴影指数和过曝/欠曝比例；只有全部检查通过才进行中心正方形裁剪和 LANCZOS 缩放到 128×128，最后写成 PNG。质量指标必须在缩放前计算，因为缩放本身会降低拉普拉斯响应的绝对数值，若先缩小再测清晰度，阈值会失去可比性。")
    add_code(
        doc,
        'image = Image.open(input_path).convert("RGB")            # 统一三通道\n'
        'before = quality_metrics(image)                           # 缩放前质检\n'
        'quality = evaluate_quality(before)\n'
        'if reject_low_quality and not quality["passed"]:\n'
        '    raise ValueError("参考图未通过质量筛选: " + ", ".join(quality["failed"]))\n'
        'cropped = center_square_crop(image)                       # 避免拉伸颗粒\n'
        'processed = cropped.resize((size, size), Image.Resampling.LANCZOS)\n'
        'processed.save(output_path, format="PNG")                # 128×128 RGB',
    )
    add_body(doc, "中央正方形裁剪只保留原图中心，避免直接把长方形照片拉伸成正方形造成石子变形；LANCZOS 重采样在缩小图像时对纹理细节保留较好。预处理不改变颜色、不做随机翻转或旋转：翻转旋转也可能适合碎石，但在光照方向、颗粒分布存在方向性的材质上会改变目标统计；第一版的策略是尽量保留参考图本身，随机性交给生成器的噪声输入。")
    add_body(doc, "处理后写出两个文件：data/processed/gravel_128.png（训练实际读取的输入）和 data/preprocessing_report.json（程序自动生成的质量记录）。后者记录输入输出路径、尺寸、哈希、各指标实测值、阈值与逐项结果，便于复现和写报告。")

    doc.add_heading("1.5 质量检查结果", level=2)
    add_table(
        doc,
        "表 1-2  参考图质量阈值、实测值与结果",
        ["检查项", "阈值", "当前参考图实测", "结果"],
        [
            ["分辨率", "短边 ≥ 512 px", "512 × 512", "通过"],
            ["亮度均值", "30 ～ 225", "126.544", "通过"],
            ["灰度标准差", "≥ 22", "38.788", "通过"],
            ["清晰度（拉普拉斯方差）", "≥ 60", "1744.727", "通过"],
            ["阴影指数", "≤ 0.35", "0.0452", "通过"],
            ["过曝 / 欠曝比例", "≤ 0.05", "0.00005", "通过"],
        ],
        widths_cm=[4.7, 3.3, 4.5, 2.7],
    )
    add_figure(doc, "fig_data_quality.png", "图 1-2  参考图与人工退化样本（后两张不参与训练）", 15.6)
    add_body(doc, "为了验证筛选规则真的能挡住坏图，而不是只在合格图上“全部通过”，C 用同一张参考图人工构造了两张测试样本：一张做高斯模糊，一张叠加从左到右变暗的强阴影。结果如表 1-3。模糊图的清晰度为 7.472、灰度标准差为 20.848，分别低于阈值，因此同时触发 sharpness 和 contrast 两项失败；强阴影图的阴影指数为 0.4167，超过 0.35，触发 shadow 失败。这说明质检规则不是“看起来像那么回事”，而是可以给出可复现的数值和失败原因。")
    add_table(
        doc,
        "表 1-3  人工退化测试样本的筛选结果",
        ["样本", "构造方式", "关键实测值", "失败项"],
        [
            ["gravel_blurred.jpg", "高斯模糊 radius = 3", "清晰度 7.472；标准差 20.848", "sharpness、contrast"],
            ["gravel_shadowed.jpg", "亮度从左到右 1.0 → 0.45", "阴影指数 0.4167", "shadow"],
        ],
        widths_cm=[4.0, 4.2, 4.5, 2.7],
    )
    add_body(doc, "这些阈值是面向碎石材质和当前拍摄条件的工程初值，不是普遍适用的物理指标。例如沙土天然对比度更低，直接套用碎石的“灰度标准差 ≥ 22”可能会把合格沙土误拒。扩展到第二版材质时，应把各材质的合格与不合格样本放在一起重新校准，并将校准依据写入数据卡。")

    doc.add_heading("1.6 本章小结", level=2)
    add_body(doc, "本章完成了第一版灰色碎石的数据准备：记录了参考图来源与许可，明确了拍摄与筛选规范，实现了可重复运行的质检、裁剪和缩放流程，并用两张人工退化样本验证了质量门禁。当前数据卡可以支持 A 的训练和 C 的界面联调；正式提交前需要把公开 CC0 联调图替换为组内拍摄照片，并保留同样的来源记录与质检报告。")


def build_chapter_2(doc):
    doc.add_heading("第 2 章  程序运行环境", level=1)
    add_body(doc, "C 负责的交互应用运行在本地电脑上，不依赖外部云服务，也不要求答辩现场联网。为了让评委评阅时能直接启动，界面使用 Python 标准库的 http.server 提供本地服务，前端使用原生 HTML/CSS/JavaScript；这样不需要额外安装 Node.js 或 Streamlit，减少答辩电脑环境差异带来的风险。生成模型由成员 A 以 Python 模块接入，缺模型时页面仍能打开并明确显示占位状态。")

    doc.add_heading("2.1 软硬件环境", level=2)
    add_table(
        doc,
        "表 2-1  开发与测试环境",
        ["类别", "配置"],
        [
            ["操作系统", "Windows 11 64 位（NT 10.0.26300）"],
            ["处理器", "Intel Core Ultra 9 185H，16 核 22 线程"],
            ["内存", "约 16 GB"],
            ["显卡", "NVIDIA GeForce RTX 4060 Laptop GPU；本次 C 的界面与测试未启用 CUDA"],
            ["Python", "3.12.10"],
            ["PyTorch / Torchvision", "PyTorch 2.15.0+cpu；Torchvision 0.29.2+cpu（供 A 的模型使用）"],
            ["NumPy / Pillow", "NumPy 2.3.5；Pillow 12.3.0"],
            ["浏览器", "Microsoft Edge 159.0.4402.55（无头模式用于截图与按钮自测）"],
            ["Web 服务", "Python 标准库 http.server / ThreadingHTTPServer，无第三方 Web 框架"],
            ["数据采集", "scikit-image data.gravel()（仅用于获取开发联调参考图，已随包提供）"],
        ],
        widths_cm=[4.0, 11.5],
    )
    add_body(doc, "本次测试实际使用 CPU，PyTorch 为 CPU 版。A 的模型如果在训练时使用了 GPU，不影响 C 的界面；只要 A 的 generate_texture 函数能返回 128×128 RGB 图像，C 的接口就能工作。C 不在报告中给出最终模型的推理耗时，因为该数据只有在 A 的正式权重接入后才有意义；当前只能确认界面与图像操作本身的开销很小。")

    doc.add_heading("2.2 安装与启动", level=2)
    add_body(doc, "在项目根目录执行以下命令安装依赖并启动：")
    add_code(
        doc,
        "python -m pip install -r requirements.txt\n"
        "python app.py --port 8501 --no-open\n"
        "# 浏览器打开 http://127.0.0.1:8501",
    )
    add_body(doc, "正式答辩时通常直接运行 python app.py，程序会自动打开浏览器。如果 8501 端口被占用，可以改用 --port 8502 等端口。如果当前没有 A 的模型，页面会显示 amber 警告，生成区标记为“联调占位”；这不会影响界面功能测试，但不能作为最终 AI 效果截图。")
    add_body(doc, "自动化测试的命令为 python tests/run_tests.py，或使用 python -m unittest discover -s tests -v。测试会在本机临时启动一个服务实例，检查 HTTP 接口、PNG 导出和平铺函数；不需要预先手动启动 app.py。")

    doc.add_heading("2.3 环境相关注意点", level=2)
    add_body(doc, "（1）字体：页面使用系统“微软雅黑”和宋体作为中文字体回退，报告中的图使用“微软雅黑”生成。若答辩电脑没有这些字体，浏览器会使用系统中文字体回退，不影响功能。")
    add_body(doc, "（2）浏览器：测试使用 Edge 的 Chromium 内核；Chrome、新版 Edge 与 Firefox 都可以运行。界面不依赖浏览器扩展或本地文件系统权限。")
    add_body(doc, "（3）网络：页面不加载 CDN 字体、图标库或在线图片，因此答辩现场断网也能运行。")
    add_body(doc, "（4）模型模块：A 的模块第一次被调用时才导入，因此没有模型时页面启动很快；如果 A 的模块导入失败，错误会写入模型状态并在页面提示，不会悄悄改成随机图。")

    doc.add_heading("2.4 本章小结", level=2)
    add_body(doc, "本章给出了 C 部分可复现的运行环境和启动方法。选择标准库 Web 服务与本地静态资源是为了适应答辩场景；模型与界面通过函数接口解耦，使两边可以并行开发，也方便最终合并。")


def build_chapter_3(doc):
    doc.add_heading("第 3 章  交互系统设计与实现", level=1)
    add_body(doc, "本章说明 C 负责的交互应用从需求、架构到关键代码的实现。系统的使用场景很具体：游戏开发者选择一种地表材质，换随机种子直到满意，立即看 3×3 平铺效果，最后导出一张贴图。界面需要把“参考图、生成单图、平铺效果”同时放在眼前，让用户能分清“像不像材质”和“铺起来有没有缝”这两个问题。")

    doc.add_heading("3.1 功能需求", level=2)
    add_table(
        doc,
        "表 3-1  交互功能需求与验收方式",
        ["功能", "输入 / 操作", "输出 / 行为", "优先级"],
        [
            ["材质选择", "下拉选择材质", "第一版仅灰色碎石；草地、沙土显示为第二版规划且禁用", "必须"],
            ["随机种子", "输入整数或点击“换一个”", "同一种子可复现；换种子后生成新贴图", "必须"],
            ["填充模式", "单选循环填充 / 普通填充", "同一界面切换两版模型输出", "必须"],
            ["单图生成", "点击“生成贴图”或回车", "显示 128×128 RGB 单图及种子、模式、尺寸", "必须"],
            ["3×3 平铺", "随生成结果自动更新", "同一图横竖各重复 3 次，显示 384×384 预览", "必须"],
            ["接缝居中", "打开“接缝居中”开关", "展示半张循环平移后的单图和再次 3×3 平铺图", "建议"],
            ["PNG 导出", "点击“导出 PNG”", "下载当前单图，文件名包含材质、模式和种子", "必须"],
            ["错误提示", "非法种子、未开放材质、接口异常", "页面提示具体原因，不产生空白结果", "必须"],
        ],
        widths_cm=[2.5, 4.8, 6.6, 1.6],
    )
    add_body(doc, "这些功能中，“换一个”与“生成”共用同一条生成接口；模式切换也会自动重新生成，方便用同一种子比较普通版与改进版。接缝居中视图放在主显示区下方，避免用户把它当成最终贴图；它的作用是让原本藏在四条外边缘的接缝移动到画面中央，便于肉眼检查。")

    doc.add_heading("3.2 总体架构", level=2)
    add_figure(doc, "fig_architecture.png", "图 3-1  系统分层与数据流（成员 C 负责部分）", 15.6)
    add_body(doc, "系统分为展示层、接口/服务层和模型与数据层。展示层只负责收集输入、展示图片和处理按钮状态；接口层负责参数校验、调用适配器、保存图片和返回 URL；模型与数据层包含 A 的生成函数、C 的图像处理函数和参考数据。浏览器不直接接触模型权重，也不拼接本地绝对路径，所有图片都通过本机 HTTP 地址访问。")
    add_body(doc, "使用本地服务而不是在页面里运行模型，有三个好处：第一，模型由 A 用 PyTorch 实现，与浏览器隔离；第二，文件读写和路径安全由 Python 集中控制；第三，页面只需要一个固定地址，答辩时可直接用浏览器刷新验证。")

    doc.add_heading("3.3 模型接口约定", level=2)
    add_body(doc, "C 与 A 的接口收敛为一个函数：generate_texture(material, seed, mode) → 128×128 RGB 图像。A 负责在 src/a_model.py 中提供这个函数，模型结构、权重文件名和内部实现由 A 决定；C 负责调用、转换、缓存和展示。适配层接受 PIL.Image、numpy.ndarray（H×W×3，uint8 或 0～1 浮点）以及带 image 键的字典三种返回形式，并在尺寸不对时直接报错，不会悄悄拉伸或悄悄换成别的内容。")
    add_code(
        doc,
        "# src/inference.py（C）中的适配逻辑（节选）\n"
        "module = _load_a_module()\n"
        "if module is not None:\n"
        "    raw_result = module.generate_texture(material, seed, mode)\n"
        "    image = _to_pil_image(raw_result)       # 类型与 128×128 RGB 校验\n"
        "# 没有 A 模块时，只有 allow_placeholder=True 才返回带明确标记的占位图",
    )
    add_body(doc, "这种设计使两边可以并行：A 训练模型时，C 用程序化占位图验证材质、种子、平铺、导出和错误处理；A 交付后，C 只需确认函数签名和图像尺寸，不必修改前端。页面右上角的模型状态会显示“A 模型已接入”或“当前使用联调占位”，后端也会在警告条里说明原因；占位图不会被伪装成 AI 结果。")
    add_body(doc, "适配层对模型返回结果做短指纹缓存，同一材质、模式、种子在一次运行中复用已计算图像。模型版本号由 A 在模块中用 MODEL_VERSION 提供；如果模型更新，C 把版本号与文件修改时间合成短指纹，用于刷新浏览器缓存，避免旧图残留。")

    doc.add_heading("3.4 平铺、接缝检查与导出", level=2)
    add_body(doc, "平铺函数 tile_texture(image, rows, cols) 先把输入统一为 RGB，再按原尺寸创建 3×3 画布并逐块粘贴，不缩放、不插值。这样预览中的每一块都与导出的单图完全一致，看到的接缝就是游戏地图中实际会出现的接缝。")
    add_code(
        doc,
        "def tile_texture(image, rows=3, cols=3):\n"
        "    rgb = as_rgb_image(image)\n"
        "    width, height = rgb.size\n"
        "    canvas = Image.new(\"RGB\", (width * cols, height * rows))\n"
        "    for row in range(rows):\n"
        "        for col in range(cols):\n"
        "            canvas.paste(rgb, (col * width, row * height))\n"
        "    return canvas",
    )
    add_body(doc, "接缝居中函数 rotate_half(image) 用 numpy.roll 对两个方向各平移半张图。roll 是真正的循环平移：从右边移出的列会从左边重新进入，不会产生黑边，也不会插值。把平移后的单图再次平铺，原本位于四条外边缘的接缝就移动到每个格子的中央，便于检查跨边界的亮度跳变和结构断裂。")
    add_code(
        doc,
        "def rotate_half(image):\n"
        "    array = np.asarray(as_rgb_image(image))\n"
        "    shifted = np.roll(array,\n"
        "                      shift=(array.shape[0] // 2, array.shape[1] // 2),\n"
        "                      axis=(0, 1))\n"
        "    return Image.fromarray(shifted, mode=\"RGB\")",
    )
    add_body(doc, "PNG 导出接口 /api/export 重新生成当前材质、种子和模式的单图，用 Content-Disposition 附件响应下载；文件名固定为 texture_材质_模式_seed种子.png。服务端同时把单图、3×3 平铺图、平移单图和平移平铺图写入 results/outputs，页面使用带版本指纹的 URL 显示，便于答辩时回看某一次结果。")

    doc.add_heading("3.5 界面流程与可用性", level=2)
    add_figure(doc, "fig_interface_main.png", "图 3-2  交互界面主视图（A 模型未接入，生成区为联调占位）", 15.6)
    add_body(doc, "主界面从上到下是：标题和项目说明、控制区、三块结果面板、接缝检查区和使用说明。控制区包括材质、随机种子、模式、生成按钮和导出按钮；结果区严格按“参考照片 → AI 生成的单张贴图 → 3×3 平铺预览”排列，三块图使用相同的视觉权重，让用户同时比较。生成区下方显示种子、填充模式、分辨率和实际后端；如果当前是占位，徽标和文字都会改成“联调占位”。")
    add_figure(doc, "fig_seam_center.png", "图 3-3  接缝居中检查视图（联调阶段）", 15.6)
    add_body(doc, "接缝检查区和主显示区分离，是界面上的一个刻意选择。平移后的图不再是用户要导出的贴图；如果把它和最终单图放在同一个位置，容易让用户误以为导出的是“错位”的图。因此接缝居中只作为附加检查视图，默认收起，勾选后才展开。")
    add_body(doc, "界面在 1440 px 宽屏和 500 px 窄屏下都做了布局检查，窄屏时结果面板改为单列；控制区按钮会自动换行。测试截图中 1440 px 主视图和 500 px 窄屏视图分别保存在 results/screenshots/interface_main.png 和 interface_narrow.png。")

    doc.add_heading("3.6 错误处理与安全", level=2)
    add_body(doc, "接口只接受白名单内的材质和模式；材质必须是 ready 状态，种子必须是 0～4294967295 的整数；请求体不是 UTF-8 JSON、字段缺失或类型不对时返回 400 和中文错误信息。前端的种子输入也做了范围检查，非法值不会发起请求。")
    add_body(doc, "静态文件和输出图片都通过白名单目录提供，读取前用 resolve 后的路径检查是否仍在目标目录内，阻止 ../ 路径穿越。导出响应的文件名由程序生成，不直接使用用户输入拼接路径。应用默认只监听 127.0.0.1，不把本机服务暴露到局域网；答辩时不需要开放额外端口。")
    add_body(doc, "模型异常时会保留错误信息并返回 500，不会在没有提示的情况下显示上一张图。A 的模块不存在时，页面进入“联调占位”状态，并提示在 src/a_model.py 提供函数；这种失败状态也是功能测试的一部分（见第 4 章 B-04）。")

    doc.add_heading("3.7 当前集成状态与替换步骤", level=2)
    add_body(doc, "截至本文件完成时，A 的 src/a_model.py 尚未提供，C 的界面以联调占位完成全部交互测试。正式替换步骤如下：A 将包含 generate_texture 的模块放到 src/a_model.py；在模块里声明 MODEL_LABEL 和 MODEL_VERSION；重启 python app.py；确认页面右上角显示“A 模型已接入”；重新运行 tests/run_tests.py；最后用同一个种子分别保存普通填充和循环填充的界面截图，替换本报告中的联调截图。")
    add_body(doc, "因为 C 的测试已经把“接口存在”“返回类型”“128×128 尺寸”“同种子复现”“不同种子变化”“PNG 导出”“路径安全”分别覆盖，A 交付后的集成风险主要集中在模型输出质量本身，而不是界面链路。")


def build_chapter_4(doc):
    doc.add_heading("第 4 章  功能测试与结果", level=1)
    add_body(doc, "C 的测试分两层：一层是用 Python unittest 驱动的自动化测试，覆盖数据、图像操作、生成适配和 HTTP 接口；另一层是浏览器自测页面，实际点击“换一个”“生成贴图”“切换模式”“接缝居中”等按钮，检查页面状态。由于 A 的正式模型尚未接入，自动化测试用假模块验证了适配层，页面测试则验证“缺模型时明确占位”的路径；A 交付后应重跑同一套测试。")

    doc.add_heading("4.1 自动化测试", level=2)
    add_body(doc, "运行 python tests/run_tests.py，共 21 项测试。结果如图 4-1 和表 4-1，全部通过，用时约 0.8 秒。日志完整保存在 results/test_run_output.txt，测试代码在 tests/test_core.py。")
    add_figure(doc, "fig_test_summary.png", "图 4-1  自动化测试分组与通过情况", 13.8)
    add_table(
        doc,
        "表 4-1  自动化测试覆盖",
        ["测试分组", "数量", "覆盖内容", "结果"],
        [
            ["数据预处理", "6", "128×128 RGB PNG、阈值通过/拒绝、模糊与阴影退化、预处理输出", "全部通过"],
            ["平铺与导出操作", "4", "3×3 尺寸、分块一致、循环平移、导出文件名", "全部通过"],
            ["生成与模型适配", "6", "同种子确定性、不同种子差异、双模式生成、非法输入、适配器假模块", "全部通过"],
            ["HTTP 接口与服务", "5", "健康检查、config、四张结果图、导出附件头、非法请求、路径穿越", "全部通过"],
        ],
        widths_cm=[3.7, 1.1, 8.7, 2.0],
    )
    add_body(doc, "测试并不依赖 A 的权重。适配器测试用一个只返回固定 numpy 数组的假模块，验证了“A 返回数组 → C 转成 PIL → 校验 128×128 → 带上模型版本”的链路；同时验证了缺少 A 模块时 generate_texture 会明确返回 placeholder 后端。这样即使 A 还没交付，接口层的问题也能先暴露。")

    doc.add_heading("4.2 浏览器按钮交互测试", level=2)
    add_body(doc, "浏览器自测页面在 web/browser_selftest.html，它在同源 iframe 中加载主界面，并由父页面真正调用按钮的 click()，等待网络请求和 DOM 更新后再检查结果。运行方式是用无头 Edge 打开该页面，等待约 20 秒后截图。本次运行 11 项全部通过；自动化日志在 results/test_run_output.txt，交互结果截图在 results/browser_selftest.png。")
    add_table(
        doc,
        "表 4-2  浏览器交互测试用例",
        ["编号", "操作", "预期", "结果"],
        [
            ["B-01", "打开主页面", "自动生成并显示单图", "通过"],
            ["B-02", "加载参考图", "显示 512×512 碎石参考照片", "通过"],
            ["B-03", "检查布局", "参考、单图、平铺三块同时存在", "通过"],
            ["B-04", "检查模型状态提示", "占位时横幅警告“不是 AI”，接入后显示“已接入”，两者一致", "通过"],
            ["B-05", "点击“换一个”", "种子改变并重新出图", "通过"],
            ["B-06", "输入种子 42 并点击生成", "标题显示种子 42，生成完成", "通过"],
            ["B-07", "切换到普通填充", "标题显示普通零填充并重新出图", "通过"],
            ["B-08", "打开接缝居中", "接缝检查区展开，平移图加载", "通过"],
            ["B-09", "检查导出链接", "链接包含材质、种子、模式和 download", "通过"],
            ["B-10", "检查单图元数据", "显示 128×128 RGB", "通过"],
            ["B-11", "查看材质下拉框", "草地、沙土禁用并标注第二版规划", "通过"],
        ],
        widths_cm=[1.3, 5.2, 7.2, 1.8],
    )
    add_body(doc, "浏览器测试只验证界面交互；它不能替代对 A 模型生成质量的评价。当前页面明确标注占位，因此这 11 项通过只代表“界面在缺模型时能正确提示并继续工作”，不代表“生成图达到了碎石纹理要求”。两者必须在报告和答辩中分开说。")

    doc.add_heading("4.3 发现的问题与处理", level=2)
    add_body(doc, "（1）标题在 1440 px 宽度下换行后最后两个字单独成行，已缩小字号并增加 hero 文案区宽度，重新截图确认不再出现孤行。")
    add_body(doc, "（2）窄屏下种子输入框和“换一个”按钮会撑出横向滚动条，已给输入框增加 min-width: 0 和弹性伸缩，500 px 窗口测试正常。")
    add_body(doc, "（3）测试临时目录在当前 Windows 环境下清理权限异常，改为在 tests/ 下使用固定的临时输出文件并自动删除，避免残留目录影响交付物。")
    add_body(doc, "（4）最初导出的静态图片没有版本参数，替换模型后浏览器可能继续显示缓存旧图；现在每个图片 URL 都带模型版本短指纹，占位和模型结果不会混淆。")
    add_body(doc, "（5）如果直接把模型输出当成图片返回，旧模型或错误输出可能被缓存；适配器先做类型和尺寸校验，再进入缓存，尺寸不符直接报错。")

    doc.add_heading("4.4 当前不足", level=2)
    add_body(doc, "第一，正式模型尚未接入，截图中的生成区是联调占位；最终的单图观感、3×3 平铺接缝以及推理耗时都必须等 A 交付后重新验证。第二，参考图当前来自公开 CC0 数据，不是组内拍摄；虽然后续替换流程已经写成清单，但正式报告应使用自拍照片。第三，质检阈值目前针对碎石设定，扩展到草地、沙土时需要重新校准。第四，浏览器兼容性只实际测试了 Edge，Firefox 和移动端 Safari 未实测；界面不依赖专有 API，理论上可移植。第五，C 的界面只做展示和导出，接缝的定量指标、三组对照实验和失败案例分析由组长负责，两者需要在总报告中衔接，不要重复表述成两个独立实验。")

    doc.add_heading("4.5 本章小结", level=2)
    add_body(doc, "C 的交付链路已经可运行：数据预处理与质检有测试覆盖，界面的换种子、模式切换、平铺、接缝居中和导出均通过浏览器真实点击验证，HTTP 接口对非法请求和路径穿越有防护。剩余的关键依赖是 A 的模型权重和组内自拍参考图；这两项到位后，应按同一入口重跑测试并更新截图。")


def build_chapter_5(doc):
    doc.add_heading("第 5 章  总结与展望", level=1)
    doc.add_heading("5.1 完成情况", level=2)
    add_body(doc, "C 按分工完成了数据来源清单、参考图预处理与质量筛选、可运行交互界面、自动化测试、浏览器交互自测和演示材料。第一版只围绕灰色碎石，但把“选材质 → 换种子 → 看 3×3 平铺 → 接缝居中 → 导出 PNG”这条用户路径走通；界面与 A 的模型用单一函数接口解耦，后续扩展草地、沙土时不需要改界面骨架。")
    doc.add_heading("5.2 问题与解决方法", level=2)
    add_body(doc, "最核心的问题是“如何在没有标准答案的任务里做数据质控”。本任务没有标签，不能用准确率判断参考图好坏；C 改为从亮度、对比度、清晰度、阴影和曝光五个角度设阈值，并用人工退化样本验证规则。这个方法简单、可解释，也有局限：阈值是经验值，必须随材质校准。")
    add_body(doc, "第二个问题是“模型未交付时如何不让界面空转”。C 没有用假结果冒充 AI，而是把缺模型状态做成显式分支：页面显示警告、后端返回 placeholder 标记、自动化测试专门覆盖占位路径。这样界面功能能提前验证，同时不误导使用者。")
    add_body(doc, "第三个问题是“用户看单图还是看平铺”。单图只能说明纹理看起来像不像，平铺才能暴露重复铺设时的边界问题。界面把两者并列，并额外提供接缝居中视图；同时把“接缝检查图”和“最终可导出图”分开，避免误操作。")
    doc.add_heading("5.3 与现有工具的差异", level=2)
    add_body(doc, "专业的材质创作工具（如 Substance Designer、Material Maker 等）通过程序化节点和手工调节生成可平铺材质，控制精细但需要材质美术经验；本项目更轻量，面向课程场景和快速原型：给一张参考照片，用学习到的纹理统计生成新贴图，再立即检查平铺。它不能替代专业工具，也不承诺生成结果达到商业素材质量；其价值在于把“数据、模型、平铺检查、导出”串成一个可以演示和研究的小系统。Texture Networks 等研究展示了单张参考纹理训练前馈生成器的可行性，本项目在这个思路下加入了适合游戏场景的平铺预览和接缝居中检查，但对照实验与定量结论由组长在后续章节给出。")
    doc.add_heading("5.4 不足与后续改进", level=2)
    add_body(doc, "（1）数据：把公开 CC0 联调图替换为组内自拍照片，扩展到草地、沙土时分别记录来源、校准阈值、单独训练权重；进一步可以支持上传参考图并实时质检。")
    add_body(doc, "（2）模型接入：A 交付后重跑全部自动化和浏览器测试，补充同种子普通版/改进版并排图、不同种子多样性图和实际推理耗时；界面可以显示模型版本和当前 GPU/CPU。")
    add_body(doc, "（3）评价：C 的界面目前只辅助肉眼观察；可以接入组长实现的接缝指标、循环平移对比和并排视图，但需要避免“纯灰图边界差为零”一类的指标陷阱，必须和材质相似度一起看。")
    add_body(doc, "（4）交互：增加“下载 3×3 平铺图”“保存当前配置”“历史记录”和键盘快捷键；在移动端实测触控操作。")
    doc.add_heading("5.5 个人体会", level=2)
    add_body(doc, "这次分工让 C 体会到：数据与交互不是“附属工作”。参考图选得好不好，直接决定模型能不能学到东西；界面把单图、平铺和接缝检查放在一起，才能让用户理解模型输出在游戏里到底能不能用。把模型接口约定成一个函数，并在缺模型时保留明确、可测试的占位状态，是这次合作中最值得保留的工程习惯。")


def build_references(doc):
    doc.add_heading("参考文献", level=1)
    references = [
        "[1] Ulyanov D, Lebedev V, Vedaldi A, Lempitsky V. Texture Networks: Feed-forward Synthesis of Textures and Stylized Images[C]. ICML, 2016.",
        "[2] Ulyanov D, Vedaldi A, Lempitsky V. Improved Texture Networks: Maximizing Quality and Diversity in Feed-forward Stylization and Texture Synthesis[C]. ICLR, 2017.",
        "[3] Gatys L A, Ecker A S, Bethge M. Texture Synthesis Using Convolutional Neural Networks[C]. NeurIPS, 2015.",
        "[4] Heitz E, Vanhoey K, Chambon T, Belcour L. Pitfalls of the Gram Loss for Neural Texture Synthesis in Light of Deep Feature Histograms[J]. arXiv, 2020.",
        "[5] scikit-image developers. skimage.data.gravel — Gravel[EB/OL]. https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel.",
        "[6] CC0Textures. Gravel04[EB/OL]. https://cc0textures.com/view.php?tex=Gravel04.",
        "[7] Python Software Foundation. http.server — HTTP servers[EB/OL]. https://docs.python.org/3/library/http.server.html.",
    ]
    for item in references:
        add_body(doc, item, indent=False)


def build_appendix(doc):
    doc.add_heading("附录 A  交付文件与运行入口", level=1)
    add_table(
        doc,
        "表 A-1  成员 C 交付文件",
        ["路径", "说明"],
        [
            ["data/", "参考图、128×128 预处理图、来源清单、预处理报告"],
            ["src/data_prep.py", "质检、裁剪、缩放与测试样本生成"],
            ["src/texture_ops.py", "3×3 平铺、半张循环平移、PNG 保存"],
            ["src/inference.py", "调用 A 的 generate_texture，缺模型时返回占位标记"],
            ["src/server.py / app.py", "HTTP 服务、接口、静态资源和导出"],
            ["web/", "主界面、样式、前端逻辑、浏览器自测页面"],
            ["tests/", "自动化测试、退化样本、运行脚本"],
            ["results/", "测试日志、浏览器自测截图、界面截图、生成结果"],
            ["presentation/", "成员 C 答辩 PPT"],
            ["report/", "本报告与图"],
            ["docs/", "拍摄清单、模型对接说明、演示脚本、答辩问答"],
        ],
        widths_cm=[4.6, 10.8],
    )
    add_body(doc, "复跑测试：python tests/run_tests.py；启动界面：python app.py --port 8501；生成图片和导出路径均在 results/outputs/。")


def main():
    doc = Document()
    configure_document(doc)
    doc.core_properties.title = "基于卷积神经网络的可平铺游戏地表纹理生成系统（成员 C：数据与交互应用）"
    doc.core_properties.author = "成员 C"
    doc.core_properties.subject = "人工智能导论自主实验"
    build_cover(doc)
    build_delivery_note(doc)
    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc)
    build_chapter_4(doc)
    build_chapter_5(doc)
    build_references(doc)
    build_appendix(doc)
    doc.save(OUT)
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()

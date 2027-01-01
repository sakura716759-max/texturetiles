"""生成成员 A 用的训练/推理流程图（training/records/training_pipeline.png）。

运行：
    python -m training.a_texturenet.make_pipeline_diagram
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "training" / "records" / "training_pipeline.png"

FONT_CANDIDATES = [
    ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",) * 2,
    ("/System/Library/Fonts/PingFang.ttc",) * 2,
]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """按字号和粗细选择流程图字体，找不到时使用默认字体。"""
    for paths in FONT_CANDIDATES:
        path = paths[1] if bold and len(paths) > 1 else paths[0]
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def arrow(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[int, int]],
    color: tuple[int, int, int] = (80, 90, 100),
    width: int = 4,
    dashed: bool = False,
) -> None:
    """沿折线画箭头的折线段，箭头放在最后一段的终点。"""
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        if not dashed:
            draw.line((x1, y1, x2, y2), fill=color, width=width)
        else:
            _dashed_line(draw, (x1, y1), (x2, y2), color, width)

    (x1, y1), (x2, y2) = points[-2], points[-1]
    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    px, py = -uy, ux
    head = 16
    half = 9
    p1 = (x2, y2)
    p2 = (x2 - ux * head + px * half, y2 - uy * head + py * half)
    p3 = (x2 - ux * head - px * half, y2 - uy * head - py * half)
    draw.polygon([p1, p2, p3], fill=color)


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    width: int,
    dash: int = 14,
    gap: int = 9,
) -> None:
    """分段绘制虚线，区分流程图中的不同连接关系。"""
    x1, y1 = start
    x2, y2 = end
    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    position = 0.0
    while position < length:
        segment_start = (x1 + ux * position, y1 + uy * position)
        segment_end = (
            x1 + ux * min(position + dash, length),
            y1 + uy * min(position + dash, length),
        )
        draw.line((*segment_start, *segment_end), fill=color, width=width)
        position += dash + gap


def box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    detail: str,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    title_font: ImageFont.ImageFont,
    detail_font: ImageFont.ImageFont,
) -> None:
    """绘制指定位置的流程节点及其中的说明文字。"""
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=20, fill=fill, outline=outline, width=3)
    cx = (x1 + x2) // 2
    if detail:
        draw.multiline_text(
            (cx, y1 + (y2 - y1) * 0.38),
            title,
            fill=(28, 36, 44),
            font=title_font,
            anchor="mm",
            align="center",
            spacing=6,
        )
        draw.multiline_text(
            (cx, y1 + (y2 - y1) * 0.73),
            detail,
            fill=(70, 80, 90),
            font=detail_font,
            anchor="mm",
            align="center",
            spacing=4,
        )
    else:
        draw.multiline_text(
            (cx, (y1 + y2) // 2),
            title,
            fill=(28, 36, 44),
            font=title_font,
            anchor="mm",
            align="center",
            spacing=6,
        )


def main() -> None:
    """排列训练和推理节点，绘制连接线并保存流程图。"""
    width, height = 1600, 980
    background = (255, 255, 255)
    canvas = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(canvas)

    title_font = _font(34, bold=True)
    subtitle_font = _font(19)
    panel_font = _font(24, bold=True)
    box_title_font = _font(22, bold=True)
    box_detail_font = _font(17)
    note_font = _font(17)

    green = ((232, 245, 233), (67, 160, 71))
    blue = ((227, 242, 253), (30, 136, 229))
    grey = ((236, 239, 241), (96, 125, 139))
    orange = ((255, 243, 224), (239, 140, 0))
    purple = ((243, 229, 245), (142, 36, 170))
    ink = (30, 40, 50)

    # 标题
    draw.text((48, 22), "纹理生成器：训练与推理流程", font=title_font, fill=ink)
    draw.text(
        (50, 68),
        "成员 A | 生成器 61,571 个可训练参数 | 输出 128×128 RGB | 参考照片只参与训练损失",
        font=subtitle_font,
        fill=(90, 100, 110),
    )

    # 训练阶段面板
    panel = (30, 108, 1570, 730)
    draw.rounded_rectangle(panel, radius=26, fill=(249, 251, 253), outline=(220, 227, 234), width=2)
    draw.text((54, 120), "训练阶段：只更新生成器", font=panel_font, fill=ink)

    # 目标支路（上方）
    box(
        draw,
        (60, 166, 340, 276),
        "参考纹理照片",
        "随机裁剪 128×128",
        *green,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (400, 166, 700, 276),
        "VGG16（冻结）",
        "取 4 层特征",
        *grey,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (760, 166, 1060, 276),
        "目标 Gram 矩阵",
        "G_ref",
        *orange,
        box_title_font,
        box_detail_font,
    )
    arrow(draw, [(340, 221), (400, 221)])
    arrow(draw, [(700, 221), (760, 221)])

    # 生成支路（下方）
    box(
        draw,
        (60, 410, 300, 520),
        "随机种子 seed",
        "→ 多尺度噪声",
        *purple,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (360, 410, 650, 520),
        "生成器 CNN",
        "61,571 个参数",
        *blue,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (710, 410, 950, 520),
        "生成纹理",
        "128×128 RGB",
        *blue,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (1010, 410, 1300, 520),
        "VGG16（冻结）",
        "同一个特征提取器",
        *grey,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (1320, 410, 1515, 520),
        "生成 Gram",
        "G_gen",
        *orange,
        box_title_font,
        box_detail_font,
    )
    arrow(draw, [(300, 465), (360, 465)])
    arrow(draw, [(650, 465), (710, 465)])
    arrow(draw, [(950, 465), (1010, 465)])
    arrow(draw, [(1300, 465), (1340, 465)])

    # 两路 Gram 汇入损失
    # 目标 Gram 从生成 Gram 右侧绕行进入损失框，避免和生成支路交叉
    arrow(draw, [(1060, 221), (1545, 221), (1545, 570)])
    arrow(draw, [(1417, 520), (1417, 570)])

    # 损失框
    box(
        draw,
        (1000, 570, 1552, 672),
        "纹理损失 L",
        "各层 Gram 均方误差之和 × 1e4",
        *orange,
        box_title_font,
        box_detail_font,
    )

    # 反向传播虚线：损失 -> 生成器
    arrow(
        draw,
        [(1000, 622), (505, 622), (505, 520)],
        color=(30, 100, 200),
        dashed=True,
    )
    draw.text((625, 590), "反向传播：只更新生成器，VGG 参数不变", font=note_font, fill=(30, 100, 200))

    # 推理阶段面板
    inference_panel = (30, 750, 1570, 944)
    draw.rounded_rectangle(
        inference_panel,
        radius=26,
        fill=(249, 251, 253),
        outline=(220, 227, 234),
        width=2,
    )
    draw.text((54, 760), "推理阶段：不再读取参考照片", font=panel_font, fill=ink)

    box(
        draw,
        (60, 808, 250, 900),
        "新的 seed",
        "",
        *purple,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (320, 808, 560, 900),
        "多尺度噪声",
        "",
        *purple,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (630, 808, 950, 900),
        "生成器（权重固定）",
        "",
        *blue,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (1020, 808, 1330, 900),
        "新贴图 128×128",
        "",
        *green,
        box_title_font,
        box_detail_font,
    )
    box(
        draw,
        (1400, 808, 1552, 900),
        "单图 / 平铺",
        "",
        *green,
        box_title_font,
        box_detail_font,
    )
    arrow(draw, [(250, 854), (320, 854)])
    arrow(draw, [(560, 854), (630, 854)])
    arrow(draw, [(950, 854), (1020, 854)])
    arrow(draw, [(1330, 854), (1400, 854)])

    note = "同一种子可复现；不同种子改变石子位置，但保持参考材质风格。"
    draw.text((56, 956), note, font=subtitle_font, fill=(80, 90, 100))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT_PATH)
    print(f"流程图已保存：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()

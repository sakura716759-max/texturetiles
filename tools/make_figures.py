"""生成成员 C 报告中的流程图、架构图和图片裁剪。

运行：
    python tools/make_figures.py

需要 Pillow 和 Matplotlib。输出到 report/figures/。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, subtitle="", face="#f5f2ea", edge="#7b837a", title_size=12, sub_size=9):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.08",
        linewidth=1.2,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2 + (0.09 if subtitle else 0), title, ha="center", va="center", fontsize=title_size)
    if subtitle:
        ax.text(x + w / 2, y + h / 2 - 0.13, subtitle, ha="center", va="center", fontsize=sub_size, color="#4d5a51")
    return patch


def arrow(ax, start, end, color="#465148", style="-|>", dashed=False, rad=0.0):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=13,
        linewidth=1.2,
        color=color,
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)


def data_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    nodes = [
        (0.25, 2.25, 1.75, 1.0, "原始照片", "reference/*.jpg"),
        (2.4, 2.25, 1.85, 1.0, "质量检查", "亮度/对比度/清晰度/阴影"),
        (4.65, 2.25, 1.65, 1.0, "中心裁剪", "保留原始纹理"),
        (6.7, 2.25, 1.85, 1.0, "缩放到 128×128", "LANCZOS · RGB"),
        (8.95, 2.25, 1.95, 1.0, "PNG + 数据卡", "processed/ · JSON/CSV"),
    ]
    for x, y, w, h, title, sub in nodes:
        box(ax, x, y, w, h, title, sub)
    for i in range(len(nodes) - 1):
        x1 = nodes[i][0] + nodes[i][2]
        x2 = nodes[i + 1][0]
        arrow(ax, (x1 + 0.03, 2.75), (x2 - 0.03, 2.75))
    box(ax, 2.4, 0.45, 1.85, 0.82, "拒绝并重拍", "按失败项处理", face="#f6e7df", edge="#b35b39", sub_size=9)
    arrow(ax, (3.32, 2.2), (3.32, 1.32), color="#b35b39", dashed=True)
    ax.text(3.48, 1.82, "任一项不通过", fontsize=9, color="#8b4a33")
    ax.text(0.25, 3.78, "参考纹理预处理流水线", fontsize=15, weight="bold")
    ax.text(0.25, 0.06, "只做几何处理，不做会改变纹理统计的滤镜；阈值与实测值写入 preprocessing_report.json。", fontsize=9.5, color="#4d5a51")
    fig.savefig(FIG_DIR / "fig_data_pipeline.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(11.8, 6.6))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.text(0.25, 6.2, "系统分层与数据流（成员 C 负责部分）", fontsize=15, weight="bold")

    # layers
    for y, label in [(4.75, "展示层"), (3.0, "接口 / 服务层"), (1.25, "模型与数据层")]:
        ax.text(0.22, y + 0.45, label, fontsize=11, weight="bold", color="#4d5a51", rotation=90, va="center")

    box(ax, 0.75, 4.55, 3.05, 1.15, "浏览器界面（HTML / CSS / JS）", "材质 · 种子 · 模式 · 平铺 · 接缝 · 导出", face="#eef3ea", edge="#5b715f")
    box(ax, 4.25, 4.55, 3.1, 1.15, "静态资源与结果展示", "参考图 · 单图 · 3×3 · 平移图", face="#eef3ea", edge="#5b715f")
    box(ax, 7.85, 4.55, 3.25, 1.15, "浏览器自测页面", "真实点击按钮并输出通过/失败", face="#f5f2ea", edge="#7b837a")
    arrow(ax, (3.82, 5.12), (4.2, 5.12), style="<|-|>")
    arrow(ax, (7.38, 5.12), (7.8, 5.12), style="<|-|>")

    box(ax, 0.75, 2.75, 3.05, 1.15, "Python 本地服务", "http.server · 127.0.0.1", face="#f5f2ea")
    box(ax, 4.25, 2.75, 3.1, 1.15, "接口", "/api/config · generate · export", face="#f5f2ea")
    box(ax, 7.85, 2.75, 3.25, 1.15, "校验与导出", "白名单 · 种子范围 · Content-Disposition", face="#f5f2ea")
    arrow(ax, (2.25, 4.5), (2.25, 3.93))
    arrow(ax, (3.82, 3.32), (4.2, 3.32))
    arrow(ax, (7.38, 3.32), (7.8, 3.32))

    box(ax, 0.75, 0.95, 3.05, 1.35, "src/a_model.py（成员 A）", "generate_texture(material, seed, mode)", face="#fbf1e5", edge="#b35b39")
    box(ax, 4.25, 0.95, 3.1, 1.35, "src/inference.py（C）", "统一返回 128×128 RGB；缺模型时标记占位", face="#eef3ea", edge="#5b715f")
    box(ax, 7.85, 0.95, 3.25, 1.35, "src/texture_ops.py（C）", "tile_texture · rotate_half · save_png", face="#eef3ea", edge="#5b715f")
    arrow(ax, (2.25, 2.7), (2.25, 2.35))
    arrow(ax, (3.82, 1.62), (4.2, 1.62), style="<|-|>")
    arrow(ax, (7.38, 1.62), (7.8, 1.62))
    ax.text(2.25, 2.5, "调用生成函数", ha="center", fontsize=8.5, color="#4d5a51")
    ax.text(4.0, 1.82, "适配/缓存", ha="center", fontsize=8.5, color="#4d5a51")
    ax.text(0.75, 0.28, "数据资产：data/reference/ · data/processed/ · data/data_sources.csv · results/outputs/", fontsize=9.5, color="#4d5a51")

    fig.savefig(FIG_DIR / "fig_architecture.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def quality_panel():
    items = [
        (ROOT / "data/reference/gravel_reference.jpg", "合格参考图\n512×512 · CC0 联调"),
        (ROOT / "data/processed/gravel_128.png", "预处理输出\n128×128 · RGB"),
        (ROOT / "tests/fixtures/gravel_blurred.jpg", "人工退化：模糊\n拒绝（sharpness/contrast）"),
        (ROOT / "tests/fixtures/gravel_shadowed.jpg", "人工退化：强阴影\n拒绝（shadow）"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.75))
    for ax, (path, title) in zip(axes, items):
        image = Image.open(path).convert("RGB")
        ax.imshow(image, cmap=None)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#b9ae9a")
            spine.set_linewidth(0.8)
    fig.text(0.5, 0.005, "参考图及其质量筛选示例（后两张为同一参考图的人工退化测试样本，不参与训练）",
             ha="center", fontsize=9.5, color="#4d5a51")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "fig_data_quality.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def crop_screenshots():
    main_path = ROOT / "results/screenshots/interface_main.png"
    seam_path = ROOT / "results/screenshots/interface_seam.png"
    missing = [path for path in (main_path, seam_path) if not path.is_file()]
    if missing:
        print("[跳过] 缺少运行时界面截图，保留已有报告图：" + ", ".join(str(path) for path in missing))
        return
    main = Image.open(main_path).convert("RGB")
    # 控制区和三块画面
    main.crop((0, 470, main.width, main.height)).save(FIG_DIR / "fig_interface_main.png")
    seam = Image.open(seam_path).convert("RGB")
    seam.crop((0, 1235, seam.width, 1935)).save(FIG_DIR / "fig_seam_center.png")


def test_summary():
    categories = ["数据预处理", "平铺与导出操作", "生成与模型适配", "HTTP 接口与服务"]
    counts = [6, 4, 6, 5]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    colors = ["#6f846f", "#91a08b", "#c3ad7a", "#b67755"]
    bars = ax.barh(categories[::-1], counts[::-1], color=colors[::-1], height=0.52)
    ax.set_xlim(0, 7.2)
    ax.set_xlabel("自动化用例数", fontsize=10)
    ax.set_title("自动化测试覆盖：21 项全部通过", fontsize=14, weight="bold", loc="left")
    for bar, value in zip(bars, counts[::-1]):
        ax.text(value + 0.12, bar.get_y() + bar.get_height() / 2, f"{value}", va="center", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.text(0.0, -0.28, "另有浏览器按钮交互自测 11 项全部通过；测试日志见 results/test_run_output.txt。",
            transform=ax.transAxes, fontsize=9, color="#4d5a51")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_test_summary.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data_pipeline()
    architecture()
    quality_panel()
    crop_screenshots()
    test_summary()
    print("figures written:", FIG_DIR)

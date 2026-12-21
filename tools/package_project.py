"""从项目根目录运行 python tools/package_project.py，打包当前可交付项目。

本地需有默认整合版两份权重；打包只写仓库根目录的忽略文件，不上传 Release。
"""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = (
    "app.py", "README.md", "requirements.txt", "requirements-tools.txt", "启动演示.cmd",
    "src/*.py", "web/*", "training/*.py", "tests/*.py", "tests/fixtures/*.jpg",
    "data/*.md", "data/*.json", "data/*.csv", "data/reference/*.md",
    "data/reference/gravel_reference.jpg", "data/processed/gravel_128.png",
    "docs/*.md", "models/README.md", "models/gravel_zeros.pt", "models/gravel_circular.pt",
    "experiments/*.py", "experiments/*.json", "experiments/*.csv", "experiments/*.png",
    "experiments/tests.txt", "experiments/training/*", "experiments/samples/*.png",
    "experiments/survey/*.png", "experiments/survey/评分表.csv", "tools/package_project.py",
    "report/小组实验报告.docx", "report/figures/model_*.png", "presentation/小组答辩.pptx",
    "training/*.md", "training/a_texturenet/*.py",
    "training/records/*", "training/records/gravel_zeros/*", "training/records/gravel_circular/*",
    "tools/*.py", "tools/*.md",
)


def main():
    summary = json.loads((ROOT / "experiments/summary.json").read_text(encoding="utf-8"))
    for mode, expected in summary["hashes"].items():
        path = ROOT / "models" / f"gravel_{mode}.pt"
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{mode} 权重与评估记录不符")
    files = set()
    for pattern in INCLUDE:
        found = [f for f in ROOT.glob(pattern) if f.is_file() and not f.name.startswith(".")]
        if not found:
            raise FileNotFoundError(pattern)
        files.update(found)
    dest = ROOT / "TextureTiles-提交包.zip"
    with ZipFile(dest, "w", ZIP_DEFLATED) as archive:
        for f in sorted(files):
            archive.write(f, Path("TextureTiles") / f.relative_to(ROOT))
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("压缩包校验失败")
    print(f"{len(files)} files, {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()

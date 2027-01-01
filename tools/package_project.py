"""从项目根目录运行 python tools/package_project.py，打包当前可交付项目。

本地需有默认整合版两份权重。--expand 另存包含草地和碎石高清权重的地图扩充版。打包只写本地文件，不上传 Release。
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from .verify_delivery import COURSE, MANIFEST, MATERIALS, PRIOR_FILE, REQUIRED, WEIGHTS, check_models
else:
    from verify_delivery import COURSE, MANIFEST, MATERIALS, PRIOR_FILE, REQUIRED, WEIGHTS, check_models

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = (
    "app.py", "README.md", "requirements.txt", "requirements-tools.txt", "启动演示.cmd",
    "src/*.py", "web/*", "web/holdout/*.png", "web/holdout/index.json",
    "training/*.py", "tests/*.py", "tests/fixtures/*.jpg",
    "data/expansion_samples/README.md", "data/expansion_samples/additional/[0-9][0-9]-*.png",
    "data/expansion_samples/basic/*/[0-9][0-9]-*.png", "data/expansion_samples/basic/*/[0-9][0-9]-*.jpg",
    "data/expansion_samples/basic/*/[0-9][0-9]-*.webp", "data/expansion_samples/photos/*/[0-9][0-9]-*.jpg",
    "data/expansion_samples/basic/测试图一览.png", "data/expansion_samples/basic/使用说明.txt",
    "data/expansion_samples/photos/实拍一览.png", "data/expansion_samples/photos/使用说明与图片来源.txt",
    "data/*.md", "data/*.json", "data/*.csv", "data/reference/*.md",
    "data/reference/gravel_reference.jpg", "data/processed/gravel_128.png",
    "data/reference/grass_reference.png", "data/processed/grass_128.png",
    "data/expansion_demo/original.png", "data/expansion_demo/map.png", "data/expansion_demo/status.json",
    "data/validation_demo/map.png", "data/validation_demo/status.json",
    "docs/*.md", "models/README.md", "models/gravel_zeros.pt", "models/gravel_circular.pt",
    "experiments/*.py", "experiments/*.json", "experiments/*.csv", "experiments/*.png",
    "experiments/tests.txt", "experiments/training/*", "experiments/samples/*.png",
    "experiments/survey/*.png", "experiments/survey/评分表.csv",
    "report/figures/model_*.png",
    "training/*.md", "training/a_texturenet/*.py",
    "training/records/*", "training/records/gravel_zeros/*", "training/records/gravel_circular/*",
    "tools/*.py", "tools/*.md",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hd", action="store_true", help="包含 4 倍超分辨率权重，另存高清演示包")
    parser.add_argument("--grass", action="store_true", help="另存包含碎石和草地两种材质的演示包")
    parser.add_argument("--expand", action="store_true", help="另存地图扩充版，包含草地和碎石高清权重")
    parser.add_argument("--course", action="store_true", help="完整课程版，附八份权重、实验材料和校验清单")
    parser.add_argument("--adaptive", action="store_true", help="另存智能扩图版，保留课程版历史压缩包")
    parser.add_argument("--pretrained", action="store_true", help="另存预训练扩图版，附本地微调所需权重")
    args = parser.parse_args()
    if args.adaptive or args.pretrained:
        args.course = True
    if args.course:
        args.expand = True
    if args.expand:
        args.grass = args.hd = True
    summary = json.loads((ROOT / "experiments/summary.json").read_text(encoding="utf-8"))
    for mode, expected in summary["hashes"].items():
        path = ROOT / "models" / f"gravel_{mode}.pt"
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{mode} 权重与评估记录不符")
    files = set()
    patterns = INCLUDE + (("models/gravel_sr4.pt",) if args.hd else ())
    if args.course:
        patterns += COURSE + WEIGHTS
        if args.pretrained:
            patterns += (PRIOR_FILE,)
            if (ROOT / "models/ground_seams_v1.pt").is_file():
                patterns += ("models/ground_seams_v1.pt",)
    else:
        patterns += MATERIALS
    if args.grass:
        patterns += ("models/grass_zeros.pt", "models/grass_circular.pt", "experiments/training/grass/*")
        if args.hd:
            patterns += ("models/grass_sr4.pt",)
    for pattern in patterns:
        found = [f for f in ROOT.glob(pattern) if f.is_file() and not f.name.startswith(".")]
        if not found:
            raise FileNotFoundError(pattern)
        files.update(found)
    dest = ROOT / ("TextureTiles-高清演示包.zip" if args.hd else "TextureTiles-提交包.zip")
    if args.grass:
        dest = ROOT / ("TextureTiles-草地与碎石高清版.zip" if args.hd else "TextureTiles-草地与碎石原版.zip")
    if args.expand:
        dest = ROOT / "TextureTiles-PR6-地图扩充版.zip"
    if args.course:
        dest = ROOT / ("TextureTiles-智能扩图版.zip" if args.adaptive else "TextureTiles-PR9-课程完整版.zip")
        if args.pretrained:
            dest = ROOT / "TextureTiles-预训练扩图版.zip"
        check_models(args.pretrained)
    # A failed build must not destroy an earlier working package.
    with TemporaryDirectory(dir=ROOT) as tmp:
        candidate = Path(tmp) / dest.name
        hashes = {}
        with ZipFile(candidate, "w", ZIP_DEFLATED) as archive:
            for f in sorted(files):
                name = f.relative_to(ROOT).as_posix()
                if not f.resolve().is_relative_to(ROOT):
                    raise ValueError(f"文件位于项目外 {name}")
                data = f.read_bytes()
                if f.suffix == ".cmd":
                    data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                archive.writestr("TextureTiles/" + name, data)
                hashes[name] = sha256(data).hexdigest()
            if args.course:
                if set(REQUIRED).difference(hashes):
                    raise ValueError("缺少交付所需文件")
                record = json.dumps({"format": 1, "files": hashes}, ensure_ascii=False, indent=2)
                archive.writestr("TextureTiles/" + MANIFEST, record.encode("utf8"))
        with ZipFile(candidate) as archive:
            if archive.testzip() is not None:
                raise ValueError("压缩包校验失败")
            count = len(archive.namelist())
        candidate.replace(dest)
    print(f"{count} files, {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()

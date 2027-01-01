"""Verify the extracted course bundle offline. Run from its project root."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "delivery-manifest.json"
PRIOR_FILE = "models/ground_prior_v1.pt"
WEIGHTS = tuple(f"models/{mat}_{kind}.pt" for mat in ("grass", "gravel")
                for kind in ("zeros", "circular", "sr4")) + (
                    "models/gravel/zeros.pt", "models/gravel/circular.pt")
MATERIALS = ("report/自主实验项目报告-教师模板版.docx", "presentation/小组答辩-PR9.pptx")
COURSE = (*MATERIALS, "docs/验收指南.md", "验证交付.cmd", "experiments/validation_pr9.json")
REQUIRED = (*WEIGHTS, *COURSE, "app.py", "启动演示.cmd", "requirements.txt", "tests/run_tests.py",
            "web/holdout/index.json", "data/validation_demo/map.png", "web/browser_selftest.html")


def check_files(root):
    """Detect missing, modified or out-of-tree entries; ignore run-time additions."""
    manifest = json.loads((root / MANIFEST).read_text("utf8"))
    entries = manifest.get("files")
    if manifest.get("format") != 1 or not isinstance(entries, dict):
        raise ValueError("不支持的交付清单格式")
    missing = set(REQUIRED).difference(entries)
    if missing:
        raise ValueError("清单缺项 " + ", ".join(sorted(missing)))
    bad = []
    for name, expected in entries.items():
        path = (root / name).resolve()
        if (not path.is_relative_to(root.resolve()) or not path.is_file()
                or sha256(path.read_bytes()).hexdigest() != expected):
            bad.append(name)
    if bad:
        raise ValueError("文件缺失或内容变化 " + ", ".join(bad))
    return len(entries)


def check_models(pretrained=False):
    """Require actual inference on all model paths, including the A reference."""
    sys.path.insert(0, str(ROOT))
    from src import a_model, a_model_texturenet
    from src.inference import generate_texture
    for material in ("grass", "gravel"):
        a_model.validate_models(material)
        for mode in ("zeros", "circular"):
            result = generate_texture(material, 2026, mode, size=512, allow_placeholder=False)
            if not result.is_model or result.image.size != (512, 512):
                raise ValueError(f"{material} {mode} 高清推理失败")
    for mode in ("zeros", "circular"):
        if a_model_texturenet.generate_texture("gravel", 2026, mode).size != (128, 128):
            raise ValueError(f"A {mode} 推理失败")
    if pretrained:
        import numpy as np
        from training.expand import GroundFill, read_prior
        model = GroundFill()
        model.body.load_state_dict(read_prior(ROOT / PRIOR_FILE)[0])
        result = model.eval().restore(np.zeros((32, 32, 3), np.uint8), np.eye(32, dtype=bool))
        if result.shape != (32, 32, 3) or not np.isfinite(result).all():
            raise ValueError("扩图预训练权重推理失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files-only", action="store_true", help="只核对文件，不需要安装模型依赖")
    parser.add_argument("--test", action="store_true", help="同时运行完整测试，有跳过项也视为失败")
    args = parser.parse_args()
    if args.test and args.files_only:
        parser.error("不能同时选择 --test 与 --files-only")
    try:
        print(f"清单校验通过，共 {check_files(ROOT)} 个文件。", flush=True)
        if not args.files_only:
            pretrained = (ROOT / PRIOR_FILE).is_file()
            check_models(pretrained)
            print("九份权重推理通过。" if pretrained else "八份权重推理通过。", flush=True)
        if args.test:
            subprocess.run([sys.executable, "tests/run_tests.py", "--strict"], cwd=ROOT, check=True)
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"交付检查未通过。{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

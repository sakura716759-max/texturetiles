"""Rebuild only the public Grass 004 example using the same worker as /expand."""
import argparse
import io
import json
from pathlib import Path
import shutil
import sys
import time

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_DIR, MATERIALS, RESULT_DIR
from src.expansion_jobs import ExpansionJobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="用现有草地样本生成自我验证示例")
    args = parser.parse_args()
    worker = ExpansionJobs(RESULT_DIR / "expansions")
    if args.validate:
        raw = (DATA_DIR / "expansion_demo" / "original.png").read_bytes()
    else:
        with Image.open(MATERIALS["grass"]["reference"]) as ref:
            body = io.BytesIO()
            ref.crop((64, 128, 448, 384)).save(body, format="PNG")
            raw = body.getvalue()
    job = worker.submit(raw, "all", 2, 2026, validate=args.validate)["id"]
    while True:
        record = worker.status(job)
        if record["stage"] in ("done", "failed", "cancelled") and "seconds" in record:
            break
        time.sleep(.2)
    if record["stage"] != "done":
        raise RuntimeError(record.get("message", record["stage"]))
    dest = DATA_DIR / ("validation_demo" if args.validate else "expansion_demo")
    dest.mkdir(exist_ok=True)
    for image in (("map.png",) if args.validate else ("original.png", "map.png")):
        shutil.copyfile(worker.folder(job) / image, dest / image)
    record["id"] = "validation-demo" if args.validate else "demo"
    (dest / "status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print({k: v for k, v in record.items() if k != "loss"})


if __name__ == "__main__":
    main()

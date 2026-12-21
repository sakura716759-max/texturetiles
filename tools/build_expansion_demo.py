"""Rebuild only the public Grass 004 example using the same worker as /expand."""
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
    worker = ExpansionJobs(RESULT_DIR / "expansions")
    with Image.open(MATERIALS["grass"]["reference"]) as ref:
        body = io.BytesIO()
        ref.crop((64, 128, 448, 384)).save(body, format="PNG")
    job = worker.submit(body.getvalue(), "all", 2, 2026)["id"]
    while True:
        record = worker.status(job)
        if record["stage"] in ("done", "failed", "cancelled") and "seconds" in record:
            break
        time.sleep(.2)
    if record["stage"] != "done":
        raise RuntimeError(record)
    dest = DATA_DIR / "expansion_demo"
    dest.mkdir(exist_ok=True)
    for image in ("original.png", "map.png"):
        shutil.copyfile(worker.folder(job) / image, dest / image)
    record["id"] = "demo"
    (dest / "status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print({k: v for k, v in record.items() if k != "loss"})


if __name__ == "__main__":
    main()

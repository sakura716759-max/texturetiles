"""Run the same blind validation as the upload UI on repository examples."""
import argparse
import json
from pathlib import Path
import time

from src.expansion_jobs import ExpansionJobs

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "expansion_samples"


def samples():
    for group in ("basic", "photos", "additional"):
        for file in sorted((SAMPLES/group).rglob("[0-9][0-9]-*.*")):
            if file.suffix.lower() in (".jpg", ".webp", ".png"):
                yield group[0]+file.name[:2], file


def run(out, seed, only, full=False):
    items = dict(samples())
    if not items or set(only or []) - items.keys():
        raise ValueError("Check data/expansion_samples and requested sample IDs.")
    jobs = ExpansionJobs(out)
    for key, path in items.items():
        if only and key not in only:
            continue
        target = out / (key+".json")
        if target.exists():
            raise FileExistsError(f"Choose a new results directory to avoid mixing runs: {target}")
        job = jobs.submit(path.read_bytes(), "all", 2, seed, mode="auto", validate=not full)
        while "seconds" not in job:
            time.sleep(.1)
            job = jobs.status(job["id"])
        if job["stage"] != "done":
            raise RuntimeError((key, job.get("message")))
        job["sample"] = path.relative_to(SAMPLES).as_posix()
        target.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf8")
        if full:
            print(key, job["strategy"], job["seconds"], "preserved", job["preserved"], flush=True)
            continue
        metrics = job["scores"]["methods"]
        print(key, job["strategy"], job["seconds"], *(metrics[m]["mae"] for m in ("ai","mirror","tile")),
              "seam", metrics["ai"]["seam"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--full", action="store_true", help="Extend the complete input without a reference border")
    args = parser.parse_args()
    run(args.out, args.seed, args.only, args.full)

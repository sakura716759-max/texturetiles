"""Summarize completed anonymous rating CSVs without double-counting sessions."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

INDEX = Path(__file__).resolve().parents[1] / "web" / "holdout" / "index.json"
METHODS = ("tile", "mirror", "ai")
COLUMNS = ["session", "sample", "position", "method", "natural", "seamless"]


def summarize(files):
    """校验匿名评分表并排除重复会话，统计会话数、评分数和各组均值。"""
    names = [s["name"] for s in json.loads(INDEX.read_text("utf8"))["samples"]]
    expected = {(name, key) for name in names for key in METHODS}
    positions = {(name, slot) for name in names for slot in "ABC"}
    sessions, ratings = set(), []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                raise ValueError(f"{path.name} 列名与评分模板不符")
            rows = list(reader)
        if (len(rows) != len(expected) or any(None in row for row in rows)
                or {(r["sample"], r["method"]) for r in rows} != expected
                or {(r["sample"], r["position"]) for r in rows} != positions):
            raise ValueError(f"{path.name} 分组不完整或重复")
        token = rows[0]["session"]
        if (not re.fullmatch("[0-9a-f]{24}", token or "") or token in sessions
                or any(r["session"] != token for r in rows)):
            raise ValueError(f"{path.name} 轮次无效或重复")
        if any(r[k] not in ("1", "2", "3", "4", "5") for r in rows for k in COLUMNS[-2:]):
            raise ValueError(f"{path.name} 分值必须为 1 到 5 的整数")
        sessions.add(token)
        ratings.extend(rows)
    if not sessions:
        raise ValueError("没有可汇总的评分")
    scores = {m: {k: round(mean(int(r[k]) for r in ratings if r["method"] == m), 3)
                  for k in COLUMNS[-2:]} for m in METHODS}
    return {"sessions": len(sessions), "ratings": len(ratings), "means": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="仅包含导出评分 CSV 的目录")
    try:
        print(json.dumps(summarize(sorted(parser.parse_args().directory.glob("*.csv"))), indent=2))
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))

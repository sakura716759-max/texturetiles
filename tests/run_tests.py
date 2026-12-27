"""运行全部自动化测试，并把可读日志写到 results/test_run_output.txt。

用法：
    python tests/run_tests.py
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="课程包验收时要求零跳过")
    args = parser.parse_args()
    log_path = PROJECT_ROOT / "results" / "test_run_output.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    with log_path.open("w", encoding="utf-8") as stream:
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        stream.write(
            f"\nTOTAL={result.testsRun} SKIPPED={len(result.skipped)} "
            f"FAILURES={len(result.failures)} ERRORS={len(result.errors)}\n"
        )
    print(
        f"tests={result.testsRun} skipped={len(result.skipped)} "
        f"failures={len(result.failures)} errors={len(result.errors)}"
    )
    print(f"log: {log_path}")
    return 0 if result.wasSuccessful() and not (args.strict and result.skipped) else 1


if __name__ == "__main__":
    raise SystemExit(main())

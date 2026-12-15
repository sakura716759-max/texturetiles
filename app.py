"""TextureTiles 启动脚本。

用法：
    python app.py
    python app.py --port 8501 --no-open
"""
from __future__ import annotations

import argparse

from src.server import run


def main() -> None:
    parser = argparse.ArgumentParser(description="可平铺游戏地表纹理生成系统 - 成员 C 交互应用")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()
    run(args.host, args.port, open_browser=not args.no_open)


if __name__ == "__main__":
    main()

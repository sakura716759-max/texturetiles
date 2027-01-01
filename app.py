"""TextureTiles 启动脚本。

用法：
    python app.py
    python app.py --port 8501 --no-open
"""
from __future__ import annotations

import argparse

from src.config import SERVER_HOST, SERVER_PORT
from src.server import run


def main() -> None:
    """解析服务地址、端口和浏览器选项，启动本地演示服务。"""
    parser = argparse.ArgumentParser(description="可平铺游戏地表纹理生成系统")
    parser.add_argument("--host", default=SERVER_HOST)
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()
    run(args.host, args.port, open_browser=not args.no_open)


if __name__ == "__main__":
    main()

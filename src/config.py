"""项目路径与共享常量。"""
from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULT_DIR / "outputs"
SCREENSHOT_DIR = RESULT_DIR / "screenshots"

# 命令行入口与 HTTP 接口共用的默认值，避免在不同文件中各写一份。
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8501
DEFAULT_MATERIAL = "gravel"
DEFAULT_SEED = 2026
DEFAULT_MODE = "circular"

IMAGE_SIZE = 128
TILE_GRID = 3
MAX_TILES = 5
SEED_MIN = 0
SEED_MAX = 2**32 - 1

MATERIALS = {
    "gravel": {
        "id": "gravel",
        "name": "灰色碎石",
        "english_name": "Grey gravel",
        "status": "ready",
        "reference": REFERENCE_DIR / "gravel_reference.jpg",
        "processed": PROCESSED_DIR / "gravel_128.png",
        "description": "光照均匀、无强阴影的灰色碎石近景，作为第一版唯一训练材质。",
        "photo_tip": "纹理铺满画面、镜头正对地面、避免明显阴影和反光、能看清石子边缘。",
    },
    "grass": {
        "id": "grass",
        "name": "草地",
        "english_name": "Grass",
        "status": "planned",
        "reference": None,
        "processed": None,
        "description": "第二版扩展材质，当前版本不提供。",
        "photo_tip": "俯拍草坪，避免枯黄斑块和大面积阴影。",
    },
    "sand": {
        "id": "sand",
        "name": "沙土",
        "english_name": "Sand",
        "status": "planned",
        "reference": None,
        "processed": None,
        "description": "第二版扩展材质，当前版本不提供。",
        "photo_tip": "均匀铺满的沙面，避免脚印、工具和阴影。",
    },
}

MODES = {
    "circular": {
        "id": "circular",
        "name": "循环填充",
        "short_name": "循环填充",
        "description": "卷积读取对侧边缘像素，用于改进版生成器。",
    },
    "zeros": {
        "id": "zeros",
        "name": "普通零填充",
        "short_name": "普通填充",
        "description": "卷积边界补零，作为对照版生成器。",
    },
}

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
HD_SIZE = IMAGE_SIZE * 4
TILE_GRID = 3
MAX_TILES = 5
SEED_MIN = 0
SEED_MAX = 2**32 - 1

MATERIALS = {
    "gravel": {
        "id": "gravel",
        "name": "灰色碎石",
        "english_name": "Grey gravel",
        "channels": 1,
        "status": "ready",
        "reference": REFERENCE_DIR / "gravel_reference.jpg",
        "processed": PROCESSED_DIR / "gravel_128.png",
        "credit": {
            "title": "Gravel04 参考纹理",
            "source": "scikit-image data.gravel()，原图来自 CC0Textures",
            "license": "CC0 1.0 Universal（公共领域）",
            "note": "生成器使用 128 × 128 灰度碎石图，高清模型使用 512 × 512 原照。",
        },
        "description": "灰色碎石近景，适合岩地和矿道。",
        "photo_tip": "纹理铺满画面、镜头正对地面、避免明显阴影和反光、能看清石子边缘。",
    },
    "grass": {
        "id": "grass",
        "name": "草地",
        "english_name": "Grass",
        "channels": 3,
        "status": "ready",
        "reference": REFERENCE_DIR / "grass_reference.png",
        "processed": PROCESSED_DIR / "grass_128.png",
        "credit": {
            "title": "Grass 004 参考纹理",
            "source": "ambientCG · Grass 004",
            "license": "CC0 1.0 Universal（公共领域）",
            "note": "取 1K 彩色贴图右上角的 512 × 512 区域训练高清模型，缩至 128 × 128 训练两版生成器。",
        },
        "description": "俯视草地，保留草叶的绿色层次与生长方向。",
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

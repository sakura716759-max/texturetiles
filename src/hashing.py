"""文件摘要工具，供数据预处理、训练和权重校验共用。"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    """分块计算文件的 SHA-256，避免一次性把图片或权重读入内存。"""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()

"""在未平移的 8 bit RGB 单图上测量，x 指左右相接，y 指上下相接。"""
import numpy as np


def seam_metrics(image):
    """对比贴图首尾与内部相邻像素的色差，计算双向接缝偏差和对比度。缺少纹理时偏差记为空。"""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3 or min(x.shape[:2]) < 2:
        raise ValueError("至少需要 2×2 RGB 图像")
    result = {}
    deviations = []
    for direction, axis in (("x", 1), ("y", 0)):
        lines = np.moveaxis(x, axis, 0)
        seam = float(np.abs(lines[-1] - lines[0]).mean())
        internal = float(np.abs(np.diff(lines, axis=0)).mean())
        ratio = seam / internal if internal > 0 else None
        result.update({f"seam_{direction}": seam, f"internal_{direction}": internal,
                       f"ratio_{direction}": ratio})
        if ratio is not None:
            deviations.append(abs(ratio - 1))
    # 纯色或单方向无纹理时不能比较，避免把 0/0 算作完美接缝。
    result["deviation"] = sum(deviations) / 2 if len(deviations) == 2 else None
    result["contrast"] = float(x.std(axis=(0, 1)).mean())
    return result

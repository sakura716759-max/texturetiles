"""Blind reconstruction of a held-out border, at the original pixel resolution."""
import numpy as np

from .expansion import Layout


def split_center(photo):
    """复制宽高各取一半的中心区域并记录原位置，使训练阶段无法通过数组视图读取外围。"""
    height, width = photo.shape[:2]
    if min(height, width) < 128:
        raise ValueError("自我验证需要宽和高均至少 128 像素，确保训练区每边至少 64 像素。")
    w, h = width // 2, height // 2
    x, y = (width - w) // 2, (height - h) // 2
    # Detach the training sample. Odd dimensions leave the extra pixel on the far edge.
    return photo[y:y+h, x:x+w].copy(), Layout(width, height, x, y)


def _baseline(center, plan, mirror):
    """以可见中心为原点生成平铺或镜像对照图，翻转时保留边缘像素，与网页对照一致。"""
    def coords(length, offset, side):
        """将画布坐标映射到中心样本，镜像模式对奇数块反向索引。"""
        tile, local = np.divmod(np.arange(length) - offset, side)
        return np.where(tile % 2, side - 1 - local, local) if mirror else local

    y = coords(plan.height, plan.top, len(center))
    x = coords(plan.width, plan.left, center.shape[1])
    return center[y[:, None], x]


def _color_cdf(pixels):
    """分别统计 RGB 三个通道的累计频率分布，供比较整体颜色使用。"""
    return np.array([np.bincount(channel, minlength=256).cumsum() / len(channel)
                     for channel in pixels.T])


def _repeat_percent(image, hidden):
    """逐像素滑动 8×8 窗口，仅统计完全落在隐藏区的重复块比例。

    用分行分列的 64 位指纹合并四种翻转方向，避免复制所有图块。
    """
    windows = np.lib.stride_tricks.sliding_window_view
    wx = np.power(np.uint64(1000003), np.arange(8, dtype=np.uint64))
    wy = np.power(np.uint64(1000033), np.arange(8, dtype=np.uint64))
    codes = []
    for y in range(0, len(image) - 7, 128):
        band = slice(y, y + 128 + 7)
        valid_rows = windows(hidden[band], 8, axis=1).all(axis=-1)
        valid = windows(valid_rows, 8, axis=0).all(axis=-1)
        if not valid.any():
            continue
        pixels = image[band] @ np.array([65536, 256, 1], dtype=np.uint64)
        rows = windows(pixels, 8, axis=1)
        def vertical_min(weights):
            """比较同一行指纹序列正向和上下翻转后的编码，选较小值作为统一标识。"""
            columns = windows(rows @ weights, 8, axis=0)
            return np.minimum(columns @ wy, columns @ wy[::-1])
        codes.append(np.minimum(vertical_min(wx), vertical_min(wx[::-1]))[valid])
    if not codes:
        return 0.0
    values = np.concatenate(codes)
    return 100 * (1 - np.unique(values).size / values.size)


def _seams(image, plan, h, w):
    """计算已知中心四条边各自跨边界的平均 RGB 绝对差。"""
    y, x = plan.top, plan.left
    def jumps(a, start, end):
        """分别测量一段已知区域起始和结束两侧的相邻像素色差。"""
        return [np.abs(a[i].astype(np.int16) - a[i-1]).mean() for i in (start, end)]
    return np.array(jumps(image[:, x:x+w], y, y+h)
                    + jumps(image[y:y+h].swapaxes(0, 1), x, x+w))


def make_scorer(truth, center, plan):
    """为一组相同的留出区域预计算参考统计。内层试扩和最终验证分别调用。"""
    h, w = center.shape[:2]
    hidden = np.ones(truth.shape[:2], dtype=bool)
    hidden[plan.top:plan.top+h, plan.left:plan.left+w] = False
    reference = _color_cdf(truth[hidden])
    seams = _seams(truth, plan, h, w)
    repeats = _repeat_percent(truth, hidden)

    def measure(image):
        """对单个结果计算外围像素、颜色、梯度、边界跳变和重复率相对真图的误差。"""
        # A first difference of the error equals the difference between signed gradients.
        delta = image.astype(np.int16) - truth
        total = count = 0
        for axis in (0, 1):
            mask = hidden.swapaxes(0, axis)
            valid = mask[1:] & mask[:-1]
            total += np.abs(np.diff(delta.swapaxes(0, axis), axis=0))[valid].sum()
            count += valid.sum() * 3
        values = {
            "mae": np.abs(delta[hidden]).mean(),
            "color": np.abs(_color_cdf(image[hidden]) - reference).sum(axis=1).mean(),
            "gradient": total / count,
            "seam": np.abs(_seams(image, plan, h, w) - seams).mean(),
            "repeat": abs(_repeat_percent(image, hidden) - repeats),
        }
        return {key: round(float(value), 4) for key, value in values.items()}

    return measure, {"pixels": int(hidden.sum()), "reference_repeat": round(repeats, 4),
                     "repeat_method": "sliding-8-v2"}


def evaluate(truth, center, plan, prediction):
    """正式输出完成后才用真实外围给平铺、镜像和预测图评分。"""
    measure, report = make_scorer(truth, center, plan)
    report["methods"] = {"tile": measure(_baseline(center, plan, False)),
                         "mirror": measure(_baseline(center, plan, True)),
                         "ai": measure(prediction)}
    return report

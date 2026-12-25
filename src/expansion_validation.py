"""Blind reconstruction of a held-out border, at the original pixel resolution."""
import numpy as np

from .expansion import Layout


def split_center(photo):
    height, width = photo.shape[:2]
    if min(height, width) < 128:
        raise ValueError("自我验证需要宽和高均至少 128 像素，确保训练区每边至少 64 像素。")
    w, h = width // 2, height // 2
    x, y = (width - w) // 2, (height - h) // 2
    # Detach the training sample. Odd dimensions leave the extra pixel on the far edge.
    return photo[y:y+h, x:x+w].copy(), Layout(width, height, x, y)


def _baseline(center, plan, mirror):
    """Same origin and edge-inclusive flips as the browser's three-way comparison."""
    def coords(length, offset, side):
        tile, local = np.divmod(np.arange(length) - offset, side)
        return np.where(tile % 2, side - 1 - local, local) if mirror else local

    y = coords(plan.height, plan.top, len(center))
    x = coords(plan.width, plan.left, center.shape[1])
    return center[y[:, None], x]


def _color_cdf(pixels):
    return np.array([np.bincount(channel, minlength=256).cumsum() / len(channel)
                     for channel in pixels.T])


def _repeat_percent(image, hidden):
    """Count every fully held-out window, including copies at odd offsets.

    Use separable 64-bit fingerprints (modulo 2**64) instead of materializing
    millions of 8x8 RGB patches. Min over four orientations also matches flips.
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
            columns = windows(rows @ weights, 8, axis=0)
            return np.minimum(columns @ wy, columns @ wy[::-1])
        codes.append(np.minimum(vertical_min(wx), vertical_min(wx[::-1]))[valid])
    if not codes:
        return 0.0
    values = np.concatenate(codes)
    return 100 * (1 - np.unique(values).size / values.size)


def _seams(image, plan, h, w):
    """Mean absolute RGB jump per side along the boundary of the known center."""
    y, x = plan.top, plan.left
    def jumps(a, start, end):
        return [np.abs(a[i].astype(np.int16) - a[i-1]).mean() for i in (start, end)]
    return np.array(jumps(image[:, x:x+w], y, y+h)
                    + jumps(image[y:y+h].swapaxes(0, 1), x, x+w))


def evaluate(truth, center, plan, prediction):
    """Only invoked after inference. No metric is used to select a seed or train."""
    h, w = center.shape[:2]
    hidden = np.ones(truth.shape[:2], dtype=bool)
    hidden[plan.top:plan.top+h, plan.left:plan.left+w] = False
    reference = _color_cdf(truth[hidden])
    seams = _seams(truth, plan, h, w)
    repeats = _repeat_percent(truth, hidden)

    def measure(image):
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

    return {"pixels": int(hidden.sum()), "reference_repeat": round(repeats, 4),
            "repeat_method": "sliding-8-v2",
            "methods": {"tile": measure(_baseline(center, plan, False)),
                        "mirror": measure(_baseline(center, plan, True)),
                        "ai": measure(prediction)}}

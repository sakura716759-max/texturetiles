"""Conservative shape fitting on two-tone terrain, using known pixels only."""
from fractions import Fraction

import numpy as np


def _segment(source, sample):
    """沿两个主色簇的连线分离道路和背景，颜色不够分明时放弃分割。"""
    colors = sample.reshape(-1, 3)
    channel = colors[:, colors.var(axis=0).argmax()]
    threshold = channel.mean()
    for _ in range(6):
        group = channel > threshold
        if not .015 <= group.mean() <= .985:
            return None
        threshold = (channel[group].mean() + channel[~group].mean()) / 2
    # The road is the minority class. Reject low contrast, broad gradients
    # and multi-colour textures before trying to extrapolate a boundary.
    if group.mean() > .5:
        group = ~group
    means = [colors[g].mean(axis=0) for g in (group, ~group)]
    axis = means[0] - means[1]
    separation = np.linalg.norm(axis)
    scatter = max(np.linalg.norm(colors[g].std(axis=0)) for g in (group, ~group))
    if separation < max(32, 4 * scatter):
        return None
    return source @ axis > ((means[0] + means[1]) / 2) @ axis, scatter >= 1


def _fit(mask):
    """从完整道路截面估算直线斜率和边界，用整幅掩码的交并比及出口数量验证拟合。"""
    h, w = mask.shape
    counts = mask.sum(axis=0)
    good = (counts >= 3) & ~mask[0] & ~mask[-1]
    if good.sum() < max(20, w // 3):
        return None
    x = np.flatnonzero(good)
    centers = (np.arange(h) @ mask[:, good]) / counts[good]
    # Exclude columns affected by isolated misclassified pixels.
    slope, intercept = np.polyfit(x, centers, 1)
    inliers = np.abs(centers - (slope*x + intercept)) < 1.5
    if inliers.mean() < .85:
        return None
    slope = np.polyfit(x[inliers], centers[inliers], 1)[0]
    if abs(slope) > 1.01:
        return None
    frac = Fraction(float(slope)).limit_denominator(16)
    dx, dy = frac.denominator, frac.numerator
    # Every point on one raster line shares q. Count how much of each
    # line belongs to the road, including partial lines near the corners.
    q = dx*np.arange(h)[:, None] - dy*np.arange(w)
    offset = int(q.min())
    total = np.bincount((q - offset).ravel())
    on = np.bincount(q[mask] - offset, minlength=len(total))
    active = np.flatnonzero((on > total/2) & (total >= max(2, w//(5*dx))))
    if not len(active):
        return None
    lo, hi = int(active[0]) + offset, int(active[-1]) + offset
    predicted = (q >= lo) & (q <= hi)
    iou = (predicted & mask).sum() / (predicted | mask).sum()
    edges = (mask[0], mask[-1], mask[:, 0], mask[:, -1])
    if iou < .96 or sum(edge.sum() >= 2 for edge in edges) < 2:
        return None
    return dx, dy, lo, hi, float(iou)


def _straight(mask):
    """依次尝试横向和纵向直路拟合，返回道路判定函数与方向、宽度等参数。"""
    fit = _fit(mask)
    if fit:
        dx, dy, lo, hi, score = fit
    else:
        fit = _fit(mask.T)
        if not fit:
            return None
        dy, dx, a, b, score = fit
        lo, hi = -b, -a

    def band(x, y):
        """用两条平行边界判断给定坐标是否属于直路。"""
        q = dx*y - dy*x
        return (q >= lo) & (q <= hi)

    return band, dict(strategy="road", vector=[dx, dy], fit_iou=round(score, 4),
                      band_width=round(float((hi-lo+1) / np.hypot(dx, dy)), 2))


def _curve(mask, vertical=False):
    """从连续且宽度稳定的截面拟合二次曲线，拒绝证据不足或弯折过急的道路。"""
    a = mask.T if vertical else mask
    h, w = a.shape
    first = a.argmax(axis=0)
    last = h - 1 - a[::-1].argmax(axis=0)
    widths = last - first + 1
    width = float(np.median(widths))
    if not 4 <= width <= .4*h:
        return None
    good = ((first > 0) & (last < h-1) & (np.abs(widths - width) <= 1)
            & (a.sum(axis=0) == widths))
    if good.mean() < .95 or not (good[0] and good[-1]):
        return None
    # Work in normalized coordinates. A nearly straight road or a sharp
    # corner gives too little evidence for quadratic extrapolation.
    centers = (first + last) / 2
    t = np.linspace(-1., 1., w)
    k, m, b = np.polyfit(t[good], centers[good], 2)
    error = np.abs(centers - (k*t*t + m*t + b))
    if (abs(k) < 2 or (2*abs(k) + abs(m))*2/(w-1) > 1.6
            or error[good].max() > .9 or np.std(error[good]) > .3):
        return None
    # Limit growth outside the observation window. Far beyond either
    # endpoint follow the tangent instead of diverging quadratically.
    def band(x, y):
        """计算坐标到弯道中心线的横向偏移，远处改用切线延伸以限制弯曲幅度。"""
        along, across = (y, x) if vertical else (x, y)
        u = along*2./(w-1) - 1
        v = np.clip(u, -2., 2.)
        center = k*v*v + m*v + b + (u-v)*(2*k*v + m)
        return np.abs(across-center) <= width/2

    return band, dict(strategy="curve", axis="y" if vertical else "x",
                      band_width=width)


def _junction(mask):
    """根据四边可见出口的宽度和位置识别正交丁字或十字路口。"""
    def arm(edge):
        """检查边缘三行中的连续道路出口，返回有效出口的起止位置。"""
        ids = np.flatnonzero(edge.sum(axis=0) >= 2)
        if (not 3 <= len(ids) <= .35*edge.shape[1] or ids[0] < 3
                or ids[-1] >= edge.shape[1]-3 or ids[-1]-ids[0]+1 != len(ids)):
            return None
        return int(ids[0]), int(ids[-1])

    top, bottom = arm(mask[:3]), arm(mask[-3:])
    left, right = arm(mask.T[:3]), arm(mask.T[-3:])
    count = sum(a is not None for a in (top, bottom, left, right))
    if count < 3 or (top and bottom and top != bottom) or (left and right and left != right):
        return None
    x0, x1 = top or bottom
    y0, y1 = left or right

    def band(x, y):
        """根据已检测到的出口合并横纵道路区域，避免给丁字路口多画一条支路。"""
        row = (y >= y0) & (y <= y1)
        col = (x >= x0) & (x <= x1)
        horizontal = row & ((x >= x0) if not left else (x <= x1) if not right else True)
        vertical = col & ((y >= y0) if not top else (y <= y1) if not bottom else True)
        return horizontal | vertical

    return band, dict(strategy="junction", arms=count, widths=[x1-x0+1, y1-y0+1])


def _donors(mask):
    # Only use blocks lying wholly inside one class. Thin markings may
    # require small blocks but should never pick up a piece of the verge.
    integral = np.pad(mask, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    for side in (8, 4):
        count = (integral[side:, side:] - integral[side:, :-side]
                 - integral[:-side, side:] + integral[:-side, :-side])
        valid = np.nonzero(count == side**2)
        if len(valid[0]) >= 24:
            return side, valid
    return 1, np.nonzero(mask)


def continue_road(source, sample, plan):
    """只外推通过已知区域拟合检查的道路，并从道路和背景各自的真实颜色中抽样填充。"""
    segmented = _segment(source, sample)
    if segmented is None:
        from .material_bands import continue_bands
        return continue_bands(source, plan)
    mask, noisy = segmented
    # Preserve integer translation of clean, straight pixel art.
    fit = _straight(mask) if noisy else None
    fit = fit or _junction(mask) or _curve(mask) or _curve(mask, vertical=True)
    if fit is None:
        from .road_shapes import extended_shape
        fit = extended_shape(mask)
    if fit is None:
        return None
    band, metadata = fit
    h, w = mask.shape
    known = band(np.arange(w), np.arange(h)[:, None])
    if metadata["strategy"] != "road":
        iou = float((known & mask).sum() / (known | mask).sum())
        if iou < .96:
            return None
        metadata["fit_iou"] = round(iou, 4)
    # Keep local grain, which independent colour draws turn into white noise.
    pools = [_donors(~known & ~mask), _donors(known & mask)]
    result = np.empty((plan.height, plan.width, 3), np.uint8)
    rng = np.random.default_rng(716)
    x = np.arange(plan.width) - plan.left
    for start in range(0, plan.height, 128):
        block = result[start:start+128]
        y = np.arange(start, start+len(block))[:, None] - plan.top
        road = band(x, y)
        for region, (side, (ys, xs)) in zip((~road, road), pools):
            iy, ix = np.nonzero(region)
            cells = ((len(block)+side-1)//side, (plan.width+side-1)//side)
            choices = rng.integers(len(ys), size=cells)[iy//side, ix//side]
            block[region] = source[ys[choices]+iy%side, xs[choices]+ix%side]
        if metadata["strategy"] == "road":
            # Along a straight road, reuse the same transverse position to
            # preserve the different textures of shoulders and road centre.
            dx, dy = metadata["vector"]
            vertical = abs(dy) > abs(dx)
            u, v, length, slope = ((y, x, h, dx/dy) if vertical else (x, y, w, dy/dx))
            t = length-1-abs(u % (2*length-2)-(length-1))
            across = np.rint(v+(t-u)*slope).astype(int)
            sy, sx = np.broadcast_arrays(t, across) if vertical else np.broadcast_arrays(across, t)
            i, j = np.nonzero(road & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h))
            valid = mask[sy[i, j], sx[i, j]]
            i, j = i[valid], j[valid]
            block[i, j] = source[sy[i, j], sx[i, j]]
    return result, metadata

"""Continue a single, nearly straight band across noisy two-tone terrain."""
from fractions import Fraction

import numpy as np


def _segment(source, sample):
    """Split on the line between two well separated RGB clusters."""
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
    if separation < max(32, 4 * scatter) or scatter < 1:
        return None
    return source @ axis > ((means[0] + means[1]) / 2) @ axis


def _fit(mask):
    """Estimate a raster line from complete cross sections, then check all pixels."""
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


def continue_road(source, sample, plan):
    """Return None for uncertain fits. Use only source colors on both sides."""
    mask = _segment(source, sample)
    if mask is None:
        return None
    fit = _fit(mask)
    if fit:
        dx, dy, lo, hi, score = fit
    else:
        fit = _fit(mask.T)
        if not fit:
            return None
        dy, dx, a, b, score = fit
        lo, hi = -b, -a

    h, w = mask.shape
    signed = dx*np.arange(h)[:, None] - dy*np.arange(w)
    known = (signed >= lo) & (signed <= hi)
    # Sample genuine RGB triplets inside each class. Exclude segmentation
    # outliers so that a stray bright pixel cannot become a new marking.
    pools = [source[~known & ~mask], source[known & mask]]
    result = np.empty((plan.height, plan.width, 3), np.uint8)
    rng = np.random.default_rng(716)
    x = np.arange(plan.width) - plan.left
    for start in range(0, plan.height, 128):
        block = result[start:start+128]
        y = np.arange(start, start+len(block))[:, None] - plan.top
        q = dx*y - dy*x
        band = (q >= lo) & (q <= hi)
        for region, pool in zip((~band, band), pools):
            block[region] = pool[rng.integers(len(pool), size=region.sum())]
    return result, dict(strategy="road", vector=[dx, dy], fit_iou=round(score, 4),
                        band_width=round(float((hi-lo+1) / np.hypot(dx, dy)), 2))

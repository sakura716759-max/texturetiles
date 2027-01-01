"""Continue aligned strips in tile maps, even when one material has noisy decorations."""
import numpy as np
from PIL import Image, ImageFilter


def segment(image, palette):
    data = np.asarray(Image.fromarray(image).filter(ImageFilter.BoxBlur(1)), np.float32)
    a, b = np.asarray(palette, np.float32)
    return data @ (a-b) > .5*(a+b) @ (a-b)


def _exit(strip):
    # Ignore isolated flecks and measure the longest connected edge interval.
    hits = strip[:min(12, len(strip)//8)].mean(0) >= .5
    edges = np.flatnonzero(np.diff(np.r_[0, hits, 0])).reshape(-1, 2)
    if not len(edges):
        return None
    left, right = max(edges, key=lambda p: p[1]-p[0])
    if 5 <= left and right <= len(hits)-5 and 7 <= right-left <= .48*len(hits):
        return int(left), int(right)
    return None


def _fit(mask):
    h, w = mask.shape
    top, bottom, left, right = map(_exit, (mask, mask[::-1], mask.T, mask.T[::-1]))
    if not ((top and bottom and top == bottom) or (left and right and left == right)):
        return None
    if top and bottom and top != bottom or left and right and left != right:
        return None
    x0, x1 = top or bottom or (0, 0)
    y0, y1 = left or right or (0, 0)
    expected = np.zeros_like(mask)
    if top or bottom:
        expected[0 if top else y0:h if bottom else y1, x0:x1] = True
    if left or right:
        expected[y0:y1, 0 if left else x0:w if right else x1] = True
    score = (mask & expected).sum()/max(1, (mask | expected).sum())
    if score < .945:
        return None
    return (x0, x1), (y0, y1), sum(bool(e) for e in (top, bottom, left, right)), float(score)


def _indices(length, offset, total, edges):
    # Keep the coordinate along a band while excluding the next crossing
    # from donors on either side. This prevents repeated parallel roads.
    lo, hi = edges
    if hi == 0:
        lo, hi = length, 0
    t = np.arange(total)-offset

    def reflect(d, span):
        phase = d % (2*span)
        return np.minimum(phase, 2*span-1-phase)

    return np.where(t < 0, reflect(-1-t, lo),
                    np.where(t >= length, length-1-reflect(t-length, length-hi), t))


def continue_bands(source, plan):
    # Cluster at a coarser scale so that flower colours and grass highlights
    # cannot dominate the two ground materials. Try both foreground polarities.
    sample = np.asarray(Image.fromarray(source).filter(ImageFilter.BoxBlur(2)), np.float32)
    data = sample[::max(1, len(source)//128), ::max(1, source.shape[1]//128)].reshape(-1, 3)
    values = data[:, data.var(0).argmax()]
    for _ in range(5):
        selected = values > values.mean()
        if not .04 <= selected.mean() <= .96:
            return None
        first, second = data[selected].mean(0), data[~selected].mean(0)
        values = data @ (first-second)
    if np.linalg.norm(first-second) < 40:
        return None
    mask = segment(source, (first, second))
    match = _fit(mask)
    if match is None:
        first, second = second, first
        match = _fit(~mask)
    if match is None:
        return None
    xe, ye, arms, score = match
    x = _indices(source.shape[1], plan.left, plan.width, xe)
    y = _indices(len(source), plan.top, plan.height, ye)
    info = dict(fit_iou=round(score, 4), materials=[first.tolist(), second.tolist()])
    if arms >= 3:
        info.update(strategy="junction", arms=arms, widths=[xe[1]-xe[0], ye[1]-ye[0]])
    else:
        info.update(strategy="road", vector=[1, 0] if ye[1] else [0, 1],
                    band_width=float(max(xe[1]-xe[0], ye[1]-ye[0])))
    return source[y[:, None], x], info

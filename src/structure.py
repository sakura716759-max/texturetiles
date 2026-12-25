"""Explicit geometric continuation for regular tilework and straight markings.

All estimators operate on the known rectangle only. Reject poor fits so that
unstructured material can go through the ordinary learned texture pipeline.
"""
import numpy as np

from .road import continue_road


def _sample_error(image, dx, dy, *, dense=False):
    """Mean absolute difference on a regular sample of the overlapping area."""
    h, w = image.shape[:2]
    a = image[max(0, -dy):h-max(0, dy), :w-dx]
    b = image[max(0, dy):h-max(0, -dy), dx:]
    if min(a.shape[:2]) <= 0:
        return float("inf")
    step = () if dense else tuple(slice(None, None, max(1, n // 80)) for n in a.shape[:2])
    return np.abs(a[step].astype(np.int16) - b[step]).mean()


def _period(image, tolerance):
    """Require at least two full cycles and check the winning shift densely."""
    w = image.shape[1]
    for p in range(1, min(256, w//2) + 1):
        if _sample_error(image, p, 0) <= tolerance:
            if _sample_error(image, p, 0, dense=True) <= tolerance:
                return p
    return None


def _direction(image, tolerance):
    """Find the shortest reliable integer translation along a straight pattern."""
    h, w = image.shape[:2]
    candidates = []
    for dx in range(9):
        for dy in range(-8, 9):
            if dx == 0 and dy <= 0:
                continue
            short = _sample_error(image, dx, dy)
            if short > tolerance:
                continue
            # A single step can match a gradual gradient or a slightly wrong
            # slope. Confirm the same displacement over a larger distance.
            k = max(2, min(w//max(1, dx), h//max(1, abs(dy))) // 3)
            far = _sample_error(image, k*dx, k*dy)
            if far <= tolerance:
                candidates.append((short + far, dx*dx + dy*dy, dx, dy, k))
    # Reject aliases of the sampling lattice (e.g. a thin line between rows).
    for _, _, dx, dy, k in sorted(candidates)[:4]:
        if (_sample_error(image, dx, dy, dense=True) <= tolerance and
                _sample_error(image, k*dx, k*dy, dense=True) <= tolerance):
            return dx, dy
    return None


def _extend_lines(source, width, height, left, top, dx, dy):
    """Follow integer translations back into the sample, keeping raster phase."""
    h, w = source.shape[:2]
    x = np.arange(width) - left
    result = np.empty((height, width, 3), np.uint8)
    # Favor a cross-section through the center, but constrain the translation
    # to the line's actual intersection with the known rectangle. Clipping x
    # and y independently would widen off-center roads near a short edge.
    norm = dx*dx + dy*dy
    if dx and dy:
        low_x = -((w-1-x) // dx)
        high_x = x // dx
    for start in range(0, height, 128):
        y = np.arange(start, min(height, start+128))[:, None] - top
        times = ((x-w//2)*dx + (y-h//2)*dy + norm//2) // norm
        if dx and dy:
            along_y = y if dy > 0 else h-1-y
            low = np.maximum(low_x, -((h-1-along_y) // abs(dy)))
            high = np.minimum(high_x, along_y // abs(dy))
            # Outside the observed band, sample the corresponding corner.
            times = np.where(low <= high, np.clip(times, low, high), (low+high)//2)
        sx = np.clip(x - times*dx, 0, w-1)
        sy = np.clip(y - times*dy, 0, h-1)
        result[start:start+128] = source[sy, sx]
    return result


def continue_structure(source, plan):
    """Return a source-colored continuation and a public explanation, or None."""
    sample = source[::max(1, len(source)//384), ::max(1, source.shape[1]//384)].astype(np.float32)
    contrast = np.abs(sample - sample.mean(axis=(0, 1))).mean()
    if contrast < 1:
        return None
    tolerance = min(8., .15 * contrast)
    px = _period(source, tolerance)
    py = _period(source.swapaxes(0, 1), tolerance)
    h, w = source.shape[:2]
    x = np.arange(plan.width) - plan.left
    y = np.arange(plan.height) - plan.top
    if px and py and max(px, py) > 1:
        # Anchor the lattice to the known image, not the canvas origin.
        result = source[(y % py)[:, None], x % px]
        method = dict(strategy="periodic", period=[px, py])
    else:
        road = continue_road(source, sample, plan)
        if road:
            result, method = road
        else:
            direction = _direction(source, tolerance)
            if not direction:
                return None
            result = _extend_lines(source, plan.width, plan.height, plan.left, plan.top, *direction)
            method = dict(strategy="linear", vector=list(direction))
    result[plan.top:plan.top+h, plan.left:plan.left+w] = source
    return result, method

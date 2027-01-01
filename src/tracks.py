"""Estimate and continue parallel features in aerial photographs."""
import numpy as np
from PIL import Image, ImageFilter


def direction(photo):
    """Estimate the tangent from the structure tensor, then check longer shifts."""
    gray = Image.fromarray(photo).convert("L").filter(ImageFilter.GaussianBlur(1.7))
    g = np.asarray(gray, np.float32)
    dy, dx = np.gradient(g)
    power = (dy*dy + dx*dx).mean()
    cross, delta = -2*(dx*dy).mean(), (dy*dy-dx*dx).mean()
    anisotropy = np.hypot(cross, delta)/max(power, .01)
    if power < .45 or anisotropy < .32:
        return None
    angle = np.arctan2(cross, delta)*.5
    transpose = abs(angle) > np.pi/4
    if transpose:
        g = g.T
        angle = np.pi/2 - angle if angle > 0 else -np.pi/2 - angle
    h, w = g.shape
    # Estimate displacement over several distances, on a common interior.
    # A narrow road may cover very few pixels, so weight strong edges.
    delta = min(h, w)//4
    if delta < 10:
        return None
    slope = np.tan(angle)
    step = max(1, max(h, w)//180)
    losses = []
    for gap in (delta//2, delta):
        d = int(round(gap*slope))
        span = max(3, gap//6)
        lo, hi = max(0, span-d), min(h, h-d-span)
        a = g[lo:hi:step, :-gap:step]
        cost = np.array([np.mean((a - g[lo+k:hi+k:step, gap::step])**2)
                         for k in range(d-span, d+span+1)])
        i = int(cost.argmin())
        if i == 0 or i == 2*span or cost.mean() < 1:
            return None
        curvature = cost[i-1]+cost[i+1]-2*cost[i]
        shift = .5*(cost[i-1]-cost[i+1])/max(.0001, curvature)
        losses.append(((d-span+i+shift)/gap, 1-cost[i]/cost.mean()))
    (short, a), (long, b) = losses
    if abs(short-long) > .07 or min(a, b) < .14:
        return None
    return bool(transpose), float((short+2*long)/3), round(float(min(a, b)), 4)


def candidates(ys, xs, height, width, nx, ny, offset):
    """Add donors on the same projected line and penalize distant parallel ones."""
    n = len(xs)//3
    lo, hi = min(0, nx*width)+min(0, ny*height), max(0, nx*width)+max(0, ny*height)
    target = np.clip(offset, lo, hi)
    # Draw from the entire visible segment, including near the corners.
    if abs(ny) >= abs(nx):
        if abs(nx) > .0001:
            a, b = sorted((target/nx, (target-ny*height)/nx))
        else:
            a, b = 0, width
        xs[:n, 0] = np.linspace(max(0, a), min(width, b), n).round().clip(0, width)
        ys[:n] = np.rint((target-nx*xs[:n])/ny).clip(0, height)
    else:
        if abs(ny) > .0001:
            a, b = sorted((target/ny, (target-nx*width)/ny))
        else:
            a, b = 0, height
        ys[:n, 0] = np.linspace(max(0, a), min(height, b), n).round().clip(0, height)
        xs[:n] = np.rint((target-ny*ys[:n])/nx).clip(0, width)
    diff = abs(nx*xs[:, 0]+ny*ys[:, 0]-target)
    margin = min(target-lo, hi-target)
    if margin < .08*(hi-lo):
        # Past the last observable line, prefer the surrounding terrain.
        return np.maximum(0, diff/(hi-lo+1)-.135)*8
    return 1.4*np.minimum(diff/4, 1) + np.minimum(diff/48, 1)

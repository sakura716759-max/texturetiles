"""Continue isolated pale lanes with vegetated verges, including forked roads."""
import numpy as np
from PIL import Image, ImageFilter


def _runs(row):
    boundaries = np.diff(np.r_[0, row, 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(boundaries == 1),
                                              np.flatnonzero(boundaries == -1))
            if b-a >= 7]


def _exits(mask, *, tolerant=False):
    """Track a light band inward, fitting only sections clear of the junction."""
    h, w = mask.shape
    depth = min(42, min(h, w)//5)
    if tolerant:
        # Markings and shadows may split a broad road for just one row.
        band = Image.fromarray(mask[:depth].astype(np.uint8))
        mask = np.asarray(band.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5)), bool)
    rows = [_runs(row) for row in mask[:depth]]
    for left, right in rows[0]:
        if not 9 <= right-left <= .36*w:
            continue
        points = []
        for d, runs in enumerate(rows):
            nearby = [(a, b) for a, b in runs if a < right and b > left]
            if len(nearby) != 1:
                break
            a, b = nearby[0]
            if (abs((b-a)-(right-left)) > (11 if tolerant else 8)
                    or abs(a+b-left-right) > (14 if tolerant else 10) or
                    (points and abs((b-a)-points[0][2]) > (.45 if tolerant else .26)*points[0][2])):
                break
            left, right = a, b
            if a > 0 and b < w:
                points.append((d, (a+b-1)*.5, b-a))
        if len(points) < max(9, depth//4):
            continue
        d, center, widths = np.asarray(points).T
        slope, origin = np.polyfit(d, center, 1)
        width = np.median(widths)
        if tolerant and (width < 22 or len(d) < min(depth, 16)):
            continue
        if (abs(slope) > (2.8 if tolerant else 1.9) or width > .35*min(h, w)
                or np.std(widths) > .16*width or np.std(center-d*slope) > (2.3 if tolerant else 1.7)):
            continue
        yield float(slope), float(origin), float(width)


def _approaches(mask):
    """A dual carriageway can widen near a junction. Follow both outer kerbs."""
    h, w = mask.shape
    depth = min(24, min(h, w)//5)
    rows = [_runs(row) for row in mask[:depth]]
    for left, right in rows[0]:
        if not (left > 0 and right < w and 38 <= right-left <= .32*min(h, w)):
            continue
        edges = []
        for runs in rows:
            nearby = [(a, b) for a, b in runs if a < right and b > left and a > 0 and b < w]
            if len(nearby) > 1:
                main = max(nearby, key=lambda r: r[1]-r[0])
                if main[1]-main[0] >= .7*(right-left):
                    nearby = [main]
            if len(nearby) != 1:
                break
            a, b = nearby[0]
            if max(abs(a-left), abs(b-right)) > max(9, .18*(right-left)):
                break
            edges.append((a, b))
            left, right = a, b
        if len(edges) < 15:
            continue
        d = np.arange(len(edges))
        slopes, origins = np.polyfit(d, edges, 1)
        residual = np.std(edges-d[:, None]*slopes, axis=0)
        # At a merge one edge may disappear into a side road. A long,
        # uninterrupted opposite kerb still supplies a reliable tangent.
        if min(residual) < .8 and max(residual) < 5 and abs(slopes[0]-slopes[1]) > .7:
            slope = slopes[residual.argmin()]
            origins = edges[0]
        elif max(residual) < 3.5 and min(residual) < 1.5 and max(abs(slopes)) < 2.6:
            slope = slopes.mean()
        else:
            continue
        if abs(slope) <= 2:
            yield float(slope), float((sum(origins)-1)/2), float(origins[1]-origins[0])


def _rays(road, plan):
    h, w = road.shape
    for k, offset, inset in ((0, plan.left, plan.top), (1, plan.top, plan.width-plan.left-w),
                            (2, plan.width-plan.left-w, plan.height-plan.top-h),
                            (3, plan.height-plan.top-h, plan.left)):
        band = np.rot90(road, k)
        exits = list(_exits(band))
        candidates = list(_exits(band, tolerant=True))
        if road.mean() >= .32:
            candidates.extend(_approaches(band))
        for ray in candidates:
            if all(abs(ray[1] - old[1]) > (ray[2]+old[2])/2 for old in exits):
                exits.append(ray)
        for ray in exits:
            yield k, offset, inset, ray


def verges(photo, plan):
    """Return a class guide, never RGB output. Reject ambiguous or crowded scenes."""
    data = np.asarray(Image.fromarray(photo).filter(ImageFilter.GaussianBlur(1.8)), np.float32)
    if np.mean(data[..., 1] - data[..., 2] > 20) < .45:
        return None
    road = (np.ptp(data, axis=2) < 23) & (data.mean(2) > 115)
    dense = road.mean() >= .32
    if dense:
        # Dark asphalt between light shoulders is a single road. Require
        # vegetation around it and exits on several sides of the frame.
        road = (np.ptp(data, axis=2) < 20) & (data.mean(2) > 76)
    if not .045 < road.mean() < .55:
        return None
    h, w = road.shape
    rays = list(_rays(road, plan))
    if not 2 <= len(rays) <= (8 if dense else 5) or (dense and len({r[0] for r in rays}) < 3):
        return None
    guide = np.zeros((plan.height, plan.width), bool)
    for k, offset, inset, (slope, origin, width) in rays:
        view = np.rot90(guide, k)
        across = np.arange(view.shape[1], dtype=np.float32) - offset
        outward = (np.arange(inset, dtype=np.float32)-inset)[:, None]
        view[:inset] |= abs(across-(origin+slope*outward)) <= width/2
    guide[plan.top:plan.top+h, plan.left:plan.left+w] = road
    return guide, len(rays)


def align_shoulders(result, photo, guide, plan, pixel):
    """Reproject short strips along the tangent to keep both kerbs continuous."""
    h, w = photo.shape[:2]
    road = guide[plan.top:plan.top+h, plan.left:plan.left+w]
    for k, offset, inset, (slope, origin, width) in _rays(road, plan):
        if inset == 0:
            continue
        view, source = np.rot90(result, k), np.rot90(photo, k)
        band = np.rot90(road, k)
        # Stop before a bend, a merge or an occlusion covers the kerbs.
        depth = 0
        for i in range(min(44, len(band))):
            mid = int(round(origin + i*slope))
            span = int(width*.45)
            strip = band[i, max(0, mid-span):max(0, mid+span)]
            if strip.size < span or np.mean(strip) < .84:
                break
            outer = int(width*.65)
            if i > 12 and any(0 <= j < band.shape[1] and band[i, j] for j in (mid-outer, mid+outer)):
                break
            depth = i
        if depth < 8:
            continue
        d = np.arange(1, inset+1)[:, None]
        sy = depth-abs(d % (2*depth)-depth)
        radius = int(width/2)+8
        x = np.rint(origin-d*slope).astype(int) + np.arange(-radius, radius+1)
        sx = np.rint(x + (sy+d)*slope).astype(int)
        margin = (width/2 - abs(x - (origin-d*slope))) / np.hypot(1., slope)
        valid = (sx >= 0) & (sx < source.shape[1]) & (x+offset >= 0) & (x+offset < view.shape[1])
        i, j = np.nonzero(valid & (margin > -6))
        pos = inset-i-1, x[i, j]+offset
        donor = source[sy[i, 0], sx[i, j]]
        if pixel:
            view[pos] = donor
        else:
            weight = np.clip(1 + margin[i, j, None]/6, 0, 1)
            view[pos] = np.rint(weight*donor + (1-weight)*view[pos])

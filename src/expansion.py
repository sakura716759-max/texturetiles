"""Native-resolution ground expansion. The uploaded rectangle is immutable."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 12 * 1024 * 1024
DIRECTIONS = ("all", "left", "right", "up", "down")


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    left: int
    top: int


def layout(size, direction, scale):
    if direction not in DIRECTIONS or type(scale) is not int or scale not in (2, 4):
        raise ValueError("请选择四周或单个方向，倍数支持 2 或 4。")
    w, h = size
    if min(w, h) < 64 or max(w, h) > 2048:
        raise ValueError("原图每边需在 64 到 2048 像素之间，请先截取一块地面。")
    dx = w * (scale - 1) if direction in ("all", "left", "right") else 0
    dy = h * (scale - 1) if direction in ("all", "up", "down") else 0
    if max(w + dx, h + dy) > 4096 or (w + dx) * (h + dy) > 4194304:
        raise ValueError("输出最长边不能超过 4096 像素，总面积不能超过 419 万像素。请降低倍数或缩小原图。")
    x = dx // 2 if direction == "all" else dx if direction == "left" else 0
    y = dy // 2 if direction == "all" else dy if direction == "up" else 0
    return Layout(w + dx, h + dy, x, y)


def decode(raw):
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("图片需在 12 MB 以内。")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if min(im.size) < 64 or max(im.size) > 2048:
                raise ValueError("原图每边需在 64 到 2048 像素之间，请先截取一块地面。")
            if getattr(im, "is_animated", False):
                raise ValueError("请使用静态图片。")
            photo = ImageOps.exif_transpose(im)
            if photo.mode in ("RGBA", "LA", "PA") or "transparency" in photo.info:
                if photo.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                    raise ValueError("请先将透明区域铺上底色，再上传不透明的地面图。")
            return np.array(photo.convert("RGB"))
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("图片无法解码，请上传完整的 PNG、JPEG 或 WebP。") from exc


def _cut(cost):
    """Find the lowest-cost top-to-bottom path in a narrow overlap."""
    height, width = cost.shape
    prev = np.full(width + 2, np.inf, dtype=np.float32)
    prev[1:-1] = cost[0]
    offsets = np.empty((height, width), dtype=np.int8)
    for i in range(1, height):
        sides = np.minimum(prev[:-2], prev[2:])
        offsets[i] = np.where(prev[1:-1] <= sides, 0, np.where(prev[:-2] < prev[2:], -1, 1))
        prev[1:-1] = cost[i] + np.minimum(prev[1:-1], sides)
    path = np.empty(height, dtype=np.int32)
    path[-1] = prev.argmin() - 1
    for i in range(height - 1, 0, -1):
        path[i-1] = path[i] + offsets[i, path[i]]
    return path


def _choose(source, old, predicted, overlap, has_top, rng, usage):
    """Match random original-scale patches to the known overlap AND neural continuation."""
    h, w = old.shape[:2]
    count = 512
    ys = rng.integers(source.shape[0] - h + 1, size=(count, 1))
    xs = rng.integers(source.shape[1] - w + 1, size=(count, 1))

    def score(y, x, target):
        diff = source[ys + y, xs + x].astype(np.float32) - target
        return np.einsum("ijk,ijk->i", diff, diff) / len(y)

    y, x = rng.integers(h, size=64), rng.integers(overlap, size=64)
    costs = score(y, x, old[y, x])
    if has_top:
        y, x = rng.integers(overlap, size=48), rng.integers(w, size=48)
        costs += score(y, x, old[y, x])
    y = np.arange(h)
    x = rng.integers(min(3, w - overlap), size=h)
    costs += 1.8 * score(y, x + overlap, predicted[y, x])
    # Prefer less-used interiors among near-matches. The bounded penalty keeps
    # an excellent edge match competitive even after many passes over a small map.
    short = np.argpartition(costs, 31)[:32]
    by = np.linspace(overlap if has_top else 0, h-1, 5, dtype=int)
    bx = np.linspace(overlap, w-1, 5, dtype=int)
    hits = usage[ys[short, None] + by[:, None], xs[short, None] + bx].mean(axis=(1, 2))
    costs[short] *= 1 + .22 * (hits - hits.min()) / (hits.mean() + 1)
    # Sample among close matches so that seeds vary even on highly regular surfaces.
    best = short[np.argpartition(costs[short], 5)[:6]]
    choice = rng.choice(best[costs[best] <= costs[best].min() * 1.12 + 1e-5])
    sy, sx = ys[choice, 0], xs[choice, 0]
    return np.s_[sy:sy+h, sx:sx+w]


def _grow_right(canvas, labels, source, length, model, rng, report, label, usage):
    """The left part is complete. Grow by strips with minimum-error seams."""
    height, width = canvas.shape[:2]
    # Smaller interiors reduce the size of exact duplicates on large extensions.
    side = min(64, max(32, min(source.shape[:2]) // 3))
    overlap = side // 4
    stride = side - overlap
    start = width - length
    for x in range(start, width, stride):
        end = min(x + stride, width)
        context = np.pad(canvas[:, x-12:x], ((0, 0), (0, 8), (0, 0)))
        unknown = np.zeros(context.shape[:2], bool)
        unknown[:, 12:] = True
        prediction = model.restore(context, unknown)[:, 12:15]
        for y in range(0, height, stride):
            if y and y + overlap >= height:
                break
            bottom = min(y + side, height)
            box = np.s_[y:bottom, x-overlap:end]
            old = canvas[box]
            region = _choose(source, old, prediction[y:bottom], overlap, y > 0, rng, usage)
            patch = source[region]
            take = np.ones(old.shape[:2], dtype=bool)
            if x == start:
                take[:, :overlap] = False
            else:
                err = (old[:, :overlap].astype(np.float32) - patch[:, :overlap]) ** 2
                take[:, :overlap] = np.arange(overlap) >= _cut(err.sum(2))[:, None]
            if y:
                err = (old[:overlap].astype(np.float32) - patch[:overlap]) ** 2
                take[:overlap] &= np.arange(overlap)[:, None] >= _cut(err.sum(2).T)
            old[take] = patch[take]
            usage[region] += take
            label += 1
            labels[box][take] = label
        report((end - x) * height)
    return label


def _repair(canvas, labels, model, report):
    """Reconstruct joins and details with a halo so tiled inference adds no grid."""
    mask = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        a, m = labels.swapaxes(0, axis), mask.swapaxes(0, axis)
        change = a[1:] != a[:-1]
        m[1:] |= change & (a[1:] != 0)
        m[:-1] |= change & (a[1:] == 0)
    out = canvas.copy()
    h, w = labels.shape
    for y in range(0, h, 384):
        for x in range(0, w, 384):
            y0, x0 = max(0, y-10), max(0, x-10)
            box = np.s_[y:y+384, x:x+384]
            halo = np.s_[y0:y+394, x0:x+394]
            if labels[box].any():
                pred = model.restore(canvas[halo], mask[halo])[y-y0:y-y0+384, x-x0:x-x0+384]
                # Some original grain is useful even at a reconstructed join.
                weight = np.where(mask[box], .78, .55).astype(np.float32)[..., None]
                restored = canvas[box] + weight * (pred - canvas[box])
                np.copyto(out[box], restored.round().astype(np.uint8), where=labels[box][..., None] != 0)
            report(labels[box].size)
    return out


def _soften_jumps(result, photo, plan):
    """Taper excessive jumps toward the center's own contrast, without editing it."""
    def adjust(out, known, edge):
        if edge >= len(out):
            return
        jump = np.abs(out[edge].astype(np.int16) - out[edge-1]).mean()
        typical = np.abs(np.diff(known.astype(np.int16), axis=0)).mean()
        if jump <= typical or not typical:
            return
        strength = min(.25, 1 - typical / jump)
        border = out[edge - 1].astype(np.float32)
        for i in range(min(3, len(out) - edge)):
            row = out[edge + i]
            row[:] = np.rint(row + (border - row) * strength * (3-i) / 3)

    for axis, start, cross in ((0, plan.top, plan.left), (1, plan.left, plan.top)):
        known = photo.swapaxes(0, axis)
        strip = result.swapaxes(0, axis)[:, cross:cross+known.shape[1]]
        adjust(strip, known, start + len(known))
        adjust(strip[::-1], known, len(strip) - start)


def expand(photo, plan, model, seed, progress=lambda stage, fraction: None, *, pixel=False):
    h, w = photo.shape[:2]
    top, left = plan.top, plan.left
    right, bottom = left + w, top + h
    canvas = np.zeros((plan.height, plan.width, 3), dtype=np.uint8)
    labels = np.zeros(canvas.shape[:2], dtype=np.int32)
    usage = np.zeros((h, w), dtype=np.uint16)
    canvas[top:bottom, left:right] = photo
    rng = np.random.default_rng(seed)
    done = 0

    def grow(count):
        nonlocal done
        done += count
        progress("extend", done / (labels.size - w*h))

    def repair(count):
        nonlocal done
        done += count
        progress("restore", done / labels.size)

    last = 0
    for k, rows, length in ((2, slice(top, bottom), left), (0, slice(top, bottom), plan.width-right),
                            (3, slice(None), top), (1, slice(None), plan.height-bottom)):
        if length:
            # Only expose the completed rectangle and the side about to be filled.
            frame = np.rot90(canvas[rows], k)
            ids = np.rot90(labels[rows], k)
            last = _grow_right(frame, ids, np.rot90(photo, k), length, model, rng, grow, last,
                               np.rot90(usage, k))
    done = 0
    if pixel:
        # All selected patches already use source colors. Never interpolate them.
        result = canvas
    else:
        result = _repair(canvas, labels, model, repair)
        _soften_jumps(result, photo, plan)
    if np.array_equal(photo, np.broadcast_to(photo[..., :1], photo.shape)):
        result[:] = result.mean(axis=2, keepdims=True, dtype=np.float32).round().astype(np.uint8)
    if not np.array_equal(result[top:bottom, left:right], photo):
        raise RuntimeError("原图校验失败。")
    return result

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
    """校验扩充方向、倍率和尺寸限制，计算新画布大小与原图左上角坐标。"""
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
    """校验上传大小和图片格式，纠正拍摄方向，拒绝动画和透明像素，返回 RGB 数组。"""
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
    """用动态规划寻找重叠区内从上到下累计误差最小的接缝，返回每一行的切分列。"""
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


def _choose(source, old, predicted, overlap, has_top, rng, usage, coarse=None, diverse=False,
            alignment=None, guide=None):
    """结合重叠区误差、模型预测和原图区域使用次数，从相近候选中抽取一个原尺寸图块的位置。"""
    h, w = old.shape[:2]
    count = 512
    ys = rng.integers(source.shape[0] - h + 1, size=(count, 1))
    xs = rng.integers(source.shape[1] - w + 1, size=(count, 1))
    if alignment is not None:
        from .tracks import candidates
        distance = candidates(ys, xs, source.shape[0]-h, source.shape[1]-w, *alignment)

    def score(y, x, target):
        """在同一组采样点上计算各候选图块与目标颜色的平均平方距离。"""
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
    if alignment is not None:
        costs += distance*(costs+160)
    if guide is not None:
        # Match the expected footprint of the outgoing lanes. This also keeps
        # an entire intersection from being copied into an empty field.
        lanes, desired = guide
        iy, ix = np.ogrid[:h:3, :w:3]
        patch = lanes[ys[:, None]+iy, xs[:, None]+ix]
        costs += 240000*np.mean(patch != desired[::3, ::3], axis=(1, 2))
    # Prefer less-used interiors among near-matches. The bounded penalty keeps
    # an excellent edge match competitive even after many passes over a small map.
    short = np.argpartition(costs, 31)[:32]
    if coarse is not None:
        # 用 4×4 邻域均值复核入围图块，兼顾细颗粒与较大色块的连续性。
        def pooled_error(height, width):
            yy, xx = np.mgrid[:height-3:4, :width-3:4]
            ref = old[:yy.shape[0]*4, :xx.shape[1]*4].reshape(
                yy.shape[0], 4, xx.shape[1], 4, 3).mean((1, 3), dtype=np.float32)
            diff = coarse[ys[short, None] + yy, xs[short, None] + xx] - ref
            return (diff*diff).sum(3).mean((1, 2))

        costs[short] += 2 * pooled_error(h, overlap)
        if has_top:
            costs[short] += 2 * pooled_error(overlap, w)
    by = np.linspace(overlap if has_top else 0, h-1, 5, dtype=int)
    bx = np.linspace(overlap, w-1, 5, dtype=int)
    if diverse:
        # A patch matching a uniform verge can still contain half a road or a car.
        # Penalize large new contrasts unless the incoming edges support them.
        interior = source[ys[short, None] + by[:, None], xs[short, None] + bx].astype(np.float32)
        context = old[:, :overlap].reshape(-1, 3)
        if has_top:
            context = np.concatenate((context, old[:overlap].reshape(-1, 3)))
        mean, spread = context.mean(0), context.std(0)
        excess = np.maximum(0, abs(interior - mean) - 3*spread - 14)
        costs[short] += 2*(excess**2).mean((1, 2, 3))
    hits = usage[ys[short, None] + by[:, None], xs[short, None] + bx].mean(axis=(1, 2))
    penalty = .9 if diverse else .22
    costs[short] *= 1 + penalty * (hits - hits.min()) / (hits.mean() + 1)
    # Sample among close matches so that seeds vary even on highly regular surfaces.
    best = short[np.argpartition(costs[short], 5)[:6]]
    choice = rng.choice(best[costs[best] <= costs[best].min() * 1.12 + 1e-5])
    sy, sx = ys[choice, 0], xs[choice, 0]
    return np.s_[sy:sy+h, sx:sx+w]


def _grow_right(canvas, labels, source, length, model, rng, report, label, usage, multiscale, diverse,
                normal=None, guide=None):
    """从已填好的左侧逐条向右扩充，沿低误差路径拼接图块，并更新来源标签与使用次数。"""
    height, width = canvas.shape[:2]
    # Smaller interiors reduce the size of exact duplicates on large extensions.
    side = min(64, max(32, min(source.shape[:2]) // 3))
    if diverse:
        # 缩小单次复制的连续区域，给原图边缘和较少使用的图块更多机会。
        side = min(52, max(28, min(source.shape[:2]) // 4))
    if normal is not None or guide is not None:
        side = min(side, 36)
    coarse = None
    if multiscale:
        side = min(96, max(36, min(source.shape[:2]) // 2))
        # 积分图预计算所有原尺寸 4×4 滑窗，候选起点无需对齐网格。
        summed = np.pad(source, ((1, 0), (1, 0), (0, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        coarse = (summed[4:, 4:] - summed[4:, :-4] - summed[:-4, 4:] + summed[:-4, :-4]).astype(np.float32)/16
    overlap = side // 4
    stride = side - overlap
    start = width - length
    for x in range(start, width, stride):
        end = min(x + stride, width)
        context = np.pad(canvas[:, x-12:x], ((0, 0), (0, 8), (0, 0)))
        unknown = np.zeros(context.shape[:2], bool)
        unknown[:, 12:] = True
        # 用左侧 12 列作上下文，只取预测的前三列指导选块，实际颗粒从原图中取。
        prediction = model.restore(context, unknown)[:, 12:15]
        for y in range(0, height, stride):
            if y and y + overlap >= height:
                break
            bottom = min(y + side, height)
            box = np.s_[y:bottom, x-overlap:end]
            old = canvas[box]
            alignment = None
            if normal is not None:
                nx, ny, origin = normal
                offset = nx*(x-overlap-start+source.shape[1]) + ny*(y-origin)
                alignment = nx, ny, offset
            region = _choose(source, old, prediction[y:bottom], overlap, y > 0, rng, usage,
                             coarse, diverse, alignment,
                             (guide[0], guide[1][box]) if guide is not None else None)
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
    """给每个推理块保留外围上下文，按接缝位置混合预测值与原颗粒，只更新扩充区域。"""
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
                # Jagged cuts differ from the straight training masks. Bound corrections
                # by nearby colour variation to avoid drawing a dark or bright outline.
                padded = np.pad(canvas[halo], ((1, 1), (1, 1), (0, 0)), mode="edge")
                local = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
                local = local[y-y0:y-y0+384, x-x0:x-x0+384]
                near = local[mask[box]]
                pred[mask[box]] = np.clip(pred[mask[box]], near.min((2, 3)), near.max((2, 3)))
                weight = np.where(mask[box], .78, .55).astype(np.float32)[..., None]
                restored = canvas[box] + weight * (pred - canvas[box])
                np.copyto(out[box], restored.round().astype(np.uint8), where=labels[box][..., None] != 0)
            report(labels[box].size)
    return out


def _soften_jumps(result, photo, plan):
    """对照原图内部的自然色差，减弱四边过强的跳变，保持原图不变。"""
    def adjust(out, known, edge):
        """若当前边界色差过大，沿向外方向逐行减弱最多三行新像素的突变。"""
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


def expand(photo, plan, model, seed, progress=lambda stage, fraction: None, *,
           pixel=False, multiscale=False, diverse=False, tracks=None, guide=None):
    """旋转画布以复用向右扩充算法，按像素风选项决定是否修缝，最后逐像素核对原图。"""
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
        """按已填充的新像素数报告扩充进度，分母排除原图面积。"""
        nonlocal done
        done += count
        progress("extend", done / (labels.size - w*h))

    def repair(count):
        """按已处理的画布面积报告分块修复进度。"""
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
            normal = None
            if tracks is not None:
                vertical, slope, _ = tracks
                nx, ny = (1., -slope) if vertical else (-slope, 1.)
                normal = ((nx, ny, 0), (ny, -nx, plan.width-right),
                          (-nx, -ny, 0), (-ny, nx, left))[k]
            lanes = None if guide is None else (np.rot90(guide[top:bottom, left:right], k),
                                                np.rot90(guide[rows], k))
            last = _grow_right(frame, ids, np.rot90(photo, k), length, model, rng, grow, last,
                               np.rot90(usage, k), multiscale, diverse, normal, lanes)
    done = 0
    if pixel:
        # All selected patches already use source colors. Never interpolate them.
        result = canvas
    else:
        result = _repair(canvas, labels, model, repair)
    if guide is not None:
        from .verges import align_shoulders
        align_shoulders(result, photo, guide, plan, pixel)
    if not pixel:
        _soften_jumps(result, photo, plan)
    if np.array_equal(photo, np.broadcast_to(photo[..., :1], photo.shape)):
        result[:] = result.mean(axis=2, keepdims=True, dtype=np.float32).round().astype(np.uint8)
    if not np.array_equal(result[top:bottom, left:right], photo):
        raise RuntimeError("原图校验失败。")
    return result

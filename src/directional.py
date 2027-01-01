"""沿连续纹路采样。光照、方向和所有候选带都只由已知矩形估计。"""
import numpy as np


def light_field(photo, plan):
    """拟合 RGB 二次曲面，限制远端外推，分行计算以限制大图内存。"""
    h, w = photo.shape[:2]
    stride = max(1, max(h, w) // 256)
    y, x = np.mgrid[:h:stride, :w:stride]
    x, y = 2*x/(w-1)-1, 2*y/(h-1)-1
    design = np.stack((np.ones_like(x), x, y, x*y, x*x, y*y), -1).reshape(-1, 6)
    sample = photo[::stride, ::stride].reshape(-1, 3).astype(np.float64)
    coef = np.linalg.lstsq(design, sample, rcond=None)[0].astype(np.float32)
    mean = sample.mean(0)
    spread = np.maximum(sample.std(0), 2)

    def coords(n, start, length):
        t = (np.arange(n, dtype=np.float32) - start)*2/(length-1) - 1
        inside = t.clip(-1, 1)
        return inside + .6*np.tanh((t-inside)/.6)

    x = coords(plan.width, plan.left, w)[None, :, None]
    y = coords(plan.height, plan.top, h)[:, None, None]
    c, cx, cy, cxy, cxx, cyy = coef
    out = np.empty((plan.height, plan.width, 3), np.float32)
    for start in range(0, plan.height, 192):
        v = y[start:start+192]
        value = c + x*(cx + cxx*x) + v*(cy + cyy*v + cxy*x)
        out[start:start+192] = value.clip(mean - 3.8*spread, mean + 2.2*spread)
    return out


def _slope(gray):
    """匹配相邻窄条的亮度轮廓，稳健拟合随位置变化的局部斜率。"""
    h, w = gray.shape
    traces = np.stack([strip.mean(1) for strip in np.array_split(gray, 20, axis=1)])
    traces -= np.stack([np.convolve(np.pad(t, 9, mode="reflect"), np.ones(19)/19,
                                    mode="valid") for t in traces])
    gap = w/10
    limit = max(2, min(int(gap * .16), h // 12))
    shifts = np.arange(-limit, limit+1)
    rows, values, confidence = [], [], []
    for band in np.array_split(np.arange(limit, h-limit), 6):
        cost = np.stack([np.abs(traces[:-2, band] - traces[2:, band+i]).mean(1)
                         for i in shifts])
        for i, shift in enumerate(shifts[cost.argmin(0)]):
            if abs(shift) == limit or cost[:, i].mean() < .05:
                continue
            rows.append([1., (i+1.5)/10-1, band.mean()*2/(h-1)-1])
            values.append(shift / gap)
            confidence.append(1 - cost[:, i].min() / cost[:, i].mean())
    if len(rows) < 8:
        return np.zeros(3, np.float32)
    x, y, weights = np.asarray(rows), np.asarray(values), np.asarray(confidence)
    coeff = np.zeros(3)
    for _ in range(6):
        wt = weights / np.sqrt(1 + ((x @ coeff - y) / .026)**2)
        coeff = np.linalg.lstsq(x*wt[:, None], y*wt, rcond=None)[0]
    return coeff.clip(-.16, .16).astype(np.float32)


def directional(photo, plan, seed, axis, *, pixel=False, progress=lambda part: None):
    """在纹理坐标中沿切线回溯，跨多段时反射采样。纵向长纹交换两轴复用算法。"""
    import torch
    from torch.nn import functional as F
    from .expansion import Layout
    from .tracks import direction

    if axis == "y":
        flipped = Layout(plan.height, plan.width, plan.top, plan.left)
        result = directional(photo.transpose(1, 0, 2), flipped, seed, "x",
                             pixel=pixel, progress=progress)
        return result.transpose(1, 0, 2).copy()
    h, w = photo.shape[:2]
    height, width = plan.height, plan.width
    rng = np.random.default_rng(seed)
    a, b, c = _slope(photo.mean(2))
    # A stable long displacement and parallel local tangents indicate rigid
    # stripes. Do not bend lane markings with the natural wood-grain jitter.
    tangent = direction(photo)
    rigid = (tangent is not None and not tangent[0] and tangent[2] > .3
             and abs(tangent[1]-a) < .025 and abs(b)+abs(c) < .035)
    if rigid:
        a, b, c = tangent[1], 0., 0.
    keep = np.s_[plan.top:plan.top+h, plan.left:plan.left+w]
    field = None if pixel or rigid else light_field(photo, plan)
    detail = photo.astype(np.float32) if field is None else photo - field[keep]
    sigma = max(float(detail.mean(2).std()), 1.)
    signal = torch.from_numpy(detail.transpose(2, 0, 1).copy())[None]
    progress(.1)

    # 全图共用低频噪声和接续位置，避免分带渲染产生额外接缝。
    def noise(rows, cols):
        z = rng.standard_normal((1, 1, rows, cols)).astype(np.float32)
        return F.interpolate(torch.from_numpy(z), (height, width), mode="bicubic",
                             align_corners=True)[0, 0].numpy()

    jitter = [] if rigid else [noise(12, 8), noise(8, 6), noise(15, 8), noise(9, 8), noise(9, 8)]
    offsets = []
    for strip, length in ((detail, plan.top), (detail[::-1], height-plan.top-h)):
        # 优先选取足够长且与边缘亮度相近的带，超长画布随后循环反射。
        first = min(max(length + 12, h//2), h - max(12, h//5))
        options = np.arange(first, h-5)
        error = np.abs(strip[options] - strip[0]).mean((1, 2))
        offsets.append(options[error.argmin()])
    progress(.2)
    out = np.empty((height, width, 3), np.uint8)
    x = np.arange(width, dtype=np.float32)[None, :] - plan.left
    dx = x - x.clip(0, w-1)
    smooth_x = np.tanh(abs(dx)/52)**2
    for start in range(0, height, 192):
        end = min(height, start+192)
        y = np.arange(start, end, dtype=np.float32)[:, None] - plan.top
        dy = y - y.clip(0, h-1)
        smooth_y = np.tanh(abs(dy)/55)**2
        jx, jy, drift, upper, lower = [0.]*5 if rigid else (z[start:end] for z in jitter)
        sx = x - 2*dx + smooth_x*jx*min(10, w/22) + smooth_y*jy*min(16, w/18)
        sx = (w-1) - np.abs(sx % (2*w-2) - (w-1))
        sy = np.broadcast_to(y, sx.shape).copy()
        step = (sx-x)/8
        for i in range(8):
            tangent = a + b*((x+step*(i+.5))*2/(w-1)-1).clip(-1, 1) + c*(sy*2/(h-1)-1).clip(-1, 1)
            sy += step * tangent.clip(-.22, .22)
        sy += smooth_x * drift * min(1.8, h/100)
        distance = np.abs(sy-sy.clip(0, h-1))
        moved = np.where(sy < 0, sy + offsets[0] + smooth_y*upper*min(6, h/30),
                         np.where(sy > h-1, sy - offsets[1] - smooth_y*lower*min(6, h/30), sy))

        def draw(row, col=sx):
            grid = np.stack([col*2/(w-1)-1, row*2/(h-1)-1], -1).astype(np.float32)
            sampled = F.grid_sample(signal, torch.from_numpy(grid)[None],
                                    mode="nearest" if pixel else "bicubic",
                                    padding_mode="reflection", align_corners=True)
            return sampled[0].numpy().transpose(1, 2, 0)

        if pixel:
            result = draw(moved)
        elif rigid:
            # Stagger the outer bands along the tangent so isolated details
            # don't form exact stacks perpendicular to the lane markings.
            shift = np.where(sy < 0, .61, -.47)*(w-1)
            column = w-1 - abs((x+shift) % (2*w-2) - (w-1))
            row = moved + a*(column-sx)
            fade = np.minimum(distance/6, 1)[..., None]
            result = (1-fade)*draw(sy) + fade*draw(row, column)
        else:
            fade = np.tanh(distance/12)[..., None]
            texture = (1-fade)*draw(sy) + fade*draw(moved)
            # 降低孤立深色斑点在远处反复出现的显眼程度。
            lum = texture.mean(2, keepdims=True)
            excess = np.maximum(abs(lum)-sigma*2.6, 0)
            strength = np.maximum(smooth_x, smooth_y)[..., None]
            texture -= np.sign(lum)*strength*(excess-sigma*np.tanh(excess/sigma))
            result = field[start:end] + texture
        out[start:end] = np.rint(result).clip(0, 255).astype(np.uint8)
        progress(.2+.8*end/height)
    out[keep] = photo
    return out

"""从有噪声的样本中检测重复图案和两组透视砖缝。"""
import numpy as np
from PIL import Image, ImageFilter


def _period(data):
    """高通图逐行自相关，同时检查纹理和边缘强度的重复。"""
    w = data.shape[1]
    if w < 64 or data.std() < 2:
        return None
    scores = []
    for values in (data, np.abs(data)):
        z = values[::max(1, len(data)//256)].astype(np.float32)
        z -= z.mean()
        power = np.abs(np.fft.rfft(z, 2*w, axis=1))**2
        corr = np.fft.irfft(power.sum(0), 2*w)[:w]
        sums = np.r_[0., np.cumsum((z*z).sum(0), dtype=np.float64)]
        norm = np.sqrt(sums[:0:-1] * (sums[-1]-sums[:-1]))
        scores.append(corr / np.maximum(norm, 1))
    score = np.mean(scores, axis=0)
    candidates = np.arange(12, w-max(8, w//20))
    best = candidates[np.argmax(score[candidates])]
    if score[best] < .085 or min(s[best] for s in scores) < .06:
        return None
    if score[best] < .55:
        # 自然颗粒只有很短的相关长度，要求重复峰相对两侧明显突出。
        if best > w//2 or score[best] - .5*(score[best-6]+score[best+6]) < .04:
            return None
    return int(best), float(score[best])


def _skew(photo, plan):
    """轴向周期被裁断时，从二维自相关峰找两个独立的整像素平移。"""
    h, w = photo.shape[:2]
    if max(h, w) > 640:
        return None
    z = photo.astype(np.float32)
    z -= z.mean((0, 1))
    spectrum = np.fft.rfft2(z, s=(2*h, 2*w), axes=(0, 1))
    corr = np.fft.irfft2((abs(spectrum)**2).sum(2), s=(2*h, 2*w), axes=(0, 1))[:h]
    xx, yy = np.arange(-w, w)[None, :], np.arange(h)[:, None]
    area = (w-abs(xx))*(h-yy)
    corr = np.roll(corr, w, 1) / np.maximum(area, 1) / max((z*z).sum(2).mean(), 1)
    corr[(area < .06*h*w) | (xx*xx+yy*yy < 24**2)] = 0
    peaks = []
    for _ in range(12):
        j, i = np.unravel_index(corr.argmax(), corr.shape)
        if corr[j, i] < .7:
            break
        dx, dy = int(i)-w, int(j)
        corr[(xx-dx)**2+(yy-dy)**2 < 12**2] = 0
        a = z[:h-dy, max(-dx, 0):w-max(dx, 0)]
        b = z[dy:, max(dx, 0):w-max(-dx, 0)]
        err = np.abs(a-b).mean()/max(abs(a).mean(), 1)
        if err < .42:
            peaks.append((float(err), dx, dy))
    if len(peaks) < 2:
        return None
    peaks.sort()
    _, ax, ay = peaks[0]
    for _, bx, by in peaks[1:]:
        det = abs(ax*by-ay*bx)
        if 100 < det <= h*w and det > .25*np.hypot(ax, ay)*np.hypot(bx, by):
            break
    else:
        return None

    def phase(y, x):
        # 行列式余数标识同一纹理相位。用 64 位整数防止大周期溢出。
        return ((x*by-y*bx) % det)*det + (y*ax-x*ay) % det

    y, x = np.ogrid[:h, :w]
    order = np.argsort(((y-h//2)**2+(x-w//2)**2).ravel())
    keys, first = np.unique(phase(y, x).ravel()[order], return_index=True)
    if len(keys) != det:
        return None
    lookup = photo.reshape(-1, 3)[order[first]]
    result = np.empty((plan.height, plan.width, 3), np.uint8)
    for start in range(0, plan.height, 128):
        y, x = np.ogrid[start:min(start+128, plan.height), :plan.width]
        result[start:start+len(y)] = lookup[np.searchsorted(keys, phase(y-plan.top, x-plan.left))]
    result[plan.top:plan.top+h, plan.left:plan.left+w] = photo
    return result, dict(strategy="skew", vectors=[[ax, ay], [bx, by]])


def _indices(data, period, length, offset, exact):
    """稳定周期按相位循环。带明暗变化的格子用与边缘对齐的反射轴。"""
    w = data.shape[1]
    x = np.arange(length)-offset
    if exact:
        return np.where(x < 0, x % period, np.where(x >= w, w-period+(x-w) % period, x))

    def phase(source):
        n = min(period, 48)
        src = source[::max(1, len(source)//128)].astype(np.float32)
        candidates = range(max(n, period//2), min(w-2, period*2+1))
        return min(candidates, key=lambda i: np.abs(src[:, :n]-src[:, i-n:i][:, ::-1]).mean())

    def fold(t):
        return w-1-abs(t % (2*w-2)-(w-1))
    return np.where(x < 0, fold(phase(data)-1-x),
                    np.where(x >= w, w-1-fold(phase(data[:, ::-1])+x-w), x))


def _grid_sample(photo, x, y, px, py, plan):
    """在图案相位相同的位置换行取样，避免把外沿的孤立标记复制到多个角。"""
    h, w = photo.shape[:2]
    result = photo[y[:, None], x]
    if w < px*4 or h < py*4:
        return result
    dx = np.arange(plan.width)-plan.left
    dy = np.arange(plan.height)-plan.top
    # 只在扩充区域换用内侧一到两个周期，已知区域始终逐像素保留。
    def interior(t, n, pitch):
        return np.where(t < pitch//3, t+pitch, np.where(t >= n-pitch//3, t-pitch, t))
    sx, sy = interior(x, w, px), interior(y, h, py)
    side = (dx < 0) | (dx >= w)
    band = (dy < 0) | (dy >= h)
    # 只改变供外围使用的样本。明显偏离同相位邻居的孤立细节不反复拷贝。
    donor = photo.copy()
    smooth = np.asarray(Image.fromarray(photo).filter(ImageFilter.GaussianBlur(1.3)), np.int16)
    x0 = np.arange(w)
    for start in range(0, h, 128):
        y0 = np.arange(start, min(start+128, h))[:, None]
        neighbors = []
        for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = y0+a*py, x0+b*px
            yy = np.where((yy < 0) | (yy >= h), y0-2*a*py, yy)
            xx = np.where((xx < 0) | (xx >= w), x0-2*b*px, xx)
            neighbors.append((yy, xx))
        values = np.stack([smooth[yy, xx] for yy, xx in neighbors])
        median = np.median(values, axis=0)
        error = abs(values-median).mean(3)
        mismatch = abs(smooth[start:start+len(y0)]-median).max(2)
        bad = mismatch > 34 + 1.6*error.mean(0)
        best = error.argmin(0)
        for j, (yy, xx) in enumerate(neighbors):
            take = bad & (best == j)
            donor[start:start+len(y0)][take] = photo[yy, xx][take]
    result[band] = donor[sy[band, None], sx]
    result[:, side] = donor[sy[:, None], sx[side]]
    return result


def _blend_border(result, photo, plan):
    """在未知侧过渡同一块砖的亮度，保留原图区域。"""
    def blend(strip, end):
        n = min(36, len(strip)-end)
        if n < 1:
            return
        ref = strip[end-4:end].astype(np.float32)
        new = strip[end:end+n].astype(np.float32)
        delta = ref.mean(0)-new[:4].mean(0)
        smooth = np.pad(delta, ((6, 6), (0, 0)), mode="reflect").cumsum(0)
        adjust = (smooth[12:] - smooth[:-12])/12
        taper = np.exp(-np.arange(n)[:, None, None]/11)
        new += adjust.clip(-48, 48)*taper
        # 对照同一方向的内部跳变，避免把天然的高对比砖缝抹平。
        jump = np.abs(new[0]-ref[-1]).mean()
        typical = np.abs(np.diff(ref, axis=0)).mean()
        if jump > typical:
            strength = min(.72, 1-typical/jump)
            new += (ref[-1]-new)*strength*np.exp(-np.arange(n)[:, None, None]/2.5)
        strip[end:end+n] = np.rint(new).clip(0, 255).astype(np.uint8)

    for axis, start, cross, size, width in ((0, plan.top, plan.left, *photo.shape[:2]),
                                           (1, plan.left, plan.top, *photo.shape[1::-1])):
        strip = result.swapaxes(0, axis)[:, cross:cross+width]
        blend(strip, start+size)
        blend(strip[::-1], len(strip)-start)


def lattice(photo, plan, *, pixel=False):
    """先寻找可直接跨边界复用的双轴图案，找不到再检查斜铺砖。"""
    gray = Image.fromarray(photo).convert("L")
    high = np.asarray(gray, np.float32) - np.asarray(gray.filter(ImageFilter.GaussianBlur(7)))
    px, py = _period(high), _period(high.T)
    if px and py:
        exact = min(px[1], py[1]) >= .55
        x = _indices(photo, px[0], plan.width, plan.left, exact)
        y = _indices(photo.swapaxes(0, 1), py[0], plan.height, plan.top, exact)
        result = photo[y[:, None], x] if exact else _grid_sample(photo, x, y, px[0], py[0], plan)
        if not exact and not pixel:
            _blend_border(result, photo, plan)
        return result, dict(strategy="pattern" if exact else "grid", period=[px[0], py[0]])
    if max((pair[1] for pair in (px, py) if pair), default=0) > .28:
        match = _skew(photo, plan)
        if match:
            if not pixel:
                _blend_border(match[0], photo, plan)
            return match
    if min(photo.shape[:2]) < 180 or high.std() < 8:
        return None
    match = _paving(photo, plan, np.clip((-high-18)/48, 0, 1), pixel)
    if match and not pixel:
        _blend_border(match[0], photo, plan)
    return match


def _joints(dark):
    """对局部暗纹做直线投票，减去两旁响应，抑制阴影和大面积深色。"""
    h, w = dark.shape
    y, x = np.where(dark > .1)
    if len(x) < w*2:
        return None
    stride = max(1, len(x)//80000)
    x, y = x[::stride], y[::stride]
    strength = dark[y, x]*stride/w
    peaks = []
    for slope in np.linspace(-1, 1, 141):
        idx = np.rint(y - slope*(x-w/2)).astype(int)+w
        line = np.bincount(idx, weights=strength, minlength=h+2*w)
        line = np.convolve(line, [.55, 1, 1, .55], "same")
        line -= .5*(np.roll(line, -6)+np.roll(line, 6))
        for k in np.argpartition(line, -5)[-5:]:
            if line[k] > .48 and abs(k-w-h/2) < h*.65:
                peaks.append((line[k], k-w-h/2, slope))
    if not peaks or max(peaks)[0] < .75:
        return None
    strongest, _, main = max(peaks)
    hits = []
    for strength, pos, slope in sorted(peaks, reverse=True):
        if strength < .5*strongest or abs(slope-main) > .34:
            continue
        if all(abs(pos-other[0]) > 24 for other in hits):
            hits.append((pos, slope))
    if len(hits) < 2 or abs(hits[0][0]-hits[1][0]) < 40:
        return None
    coords, slopes = np.asarray(hits).T
    change, base = np.polyfit(coords, slopes, 1)
    if np.abs(slopes-change*coords-base).mean() > .035:
        return None
    return base, change, coords


def _paving(photo, plan, dark, pixel):
    """将两组直线变换为等距砖格，按整块取样，再投回输出画布。"""
    across = _joints(dark)
    if across is None:
        return None
    down = _joints(dark.T)
    if down is None:
        return None
    s, ds, rows = across
    k, dk, cols = down
    norm = 1-s*k
    if norm < .7 or abs(s+k) > .45:
        return None
    p, q = (ds-s*dk)/norm, (dk-k*ds)/norm
    h, w = photo.shape[:2]
    if abs(p)*w+abs(q)*h > .85:
        return None

    def spacing(coords, change):
        points = np.sort(coords/(1+change*coords))
        pitch = np.median(np.diff(points))
        if pitch < 36 or np.max(abs(np.diff(points)/pitch-1)) > .15:
            return None
        return np.polyfit(np.arange(len(points)), points, 1)

    u, v = spacing(cols, p), spacing(rows, q)
    if u is None or v is None:
        return None

    def grid(x, y):
        denom = np.maximum(1+p*x+q*y, .45)
        return ((x-k*y)/denom-u[1])/u[0], ((y-s*x)/denom-v[1])/v[0]

    def invert(i, j):
        a, b = u[1]+u[0]*i, v[1]+v[0]*j
        x, y = (a+k*b)/norm, (b+s*a)/norm
        denom = np.maximum(1-p*x-q*y, .4)
        return w/2+x/denom, h/2+y/denom

    # 收集完整砖块。被原图边缘切开的砖优先延续相近颜色。
    cy, cx = np.mgrid[:h:3, :w:3]
    ui, vi = grid(cx-w/2, cy-h/2)
    keys = np.floor(ui).astype(int) + np.floor(vi).astype(int)*1024
    colors, donors = {}, []
    for key in np.unique(keys):
        j, i = divmod(int(key)+512, 1024)
        i -= 512
        sx, sy = invert(i+np.array([.02, .98, .02, .98]), j+np.array([.02, .02, .98, .98]))
        colors[i, j] = photo[::3, ::3][keys == key].mean(0)
        if sx.min() >= 0 and sx.max() < w and sy.min() >= 0 and sy.max() < h:
            donors.append((i, j))
    if not donors:
        # 小图有时刚好裁掉一块砖的角，允许仅缺少少量边角的样本。
        for i, j in colors:
            sx, sy = invert(i+np.array([.08, .92, .08, .92]), j+np.array([.08, .08, .92, .92]))
            if sx.min() >= 0 and sx.max() < w and sy.min() >= 0 and sy.max() < h:
                donors.append((i, j))
        if not donors:
            return None

    # 一次只处理一条带，避免构造整幅画布的双精度坐标阵列。
    result = np.empty((plan.height, plan.width, 3), np.uint8)
    x = np.arange(plan.width, dtype=np.float32)[None, :] - (plan.left + w/2)
    for offset in range(0, plan.height, 128):
        y = np.arange(offset, min(offset+128, plan.height), dtype=np.float32)[:, None] - (plan.top + h/2)
        uu, vv = grid(x, y)
        i, j = np.floor(uu).astype(int), np.floor(vv).astype(int)
        # 以相邻行错位的顺序复用完整砖。部分可见的砖根据已知区域颜色选取。
        index = (i + 3*j + j//2) % len(donors)
        correction = np.zeros((*i.shape, 3), np.float32)
        for tile, color in colors.items():
            mask = (i == tile[0]) & (j == tile[1])
            if mask.any():
                donor = np.argmin([np.linalg.norm(colors[t]-color) for t in donors])
                index[mask] = donor
                if not pixel:
                    correction[mask] = (color-colors[donors[donor]]).clip(-52, 52)
        di, dj = np.asarray(donors)[index].transpose(2, 0, 1)
        xx, yy = invert(uu-i+di, vv-j+dj)
        patch = photo[np.rint(yy).astype(int).clip(0, h-1), np.rint(xx).astype(int).clip(0, w-1)]
        result[offset:offset+len(y)] = np.rint(patch+correction).clip(0, 255).astype(np.uint8)
    result[plan.top:plan.top+h, plan.left:plan.left+w] = photo
    return result, dict(strategy="paving", pitch=[round(float(u[0]), 1), round(float(v[0]), 1)])

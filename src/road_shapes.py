"""Infer two-tone road layouts from visible, possibly clipped cross sections."""
import numpy as np


def _wave(mask, vertical=False):
    a = mask.T if vertical else mask
    h, w = a.shape
    count = a.sum(0)
    first = a.argmax(0)
    last = h - 1 - a[::-1].argmax(0)
    complete = (first > 0) & (last < h-1) & (count > 0)
    if complete.mean() < .45 or (count == 0).any() or not (count == last-first+1).all():
        return None
    width = float(np.median(count[complete]))
    if not 4 <= width <= .4*h or np.max(abs(count[complete]-width)) > 1:
        return None
    # A clipped section still constrains the centre through the opposite edge.
    centers = (first+last)*.5
    centers[first == 0] = last[first == 0] - (width-1)*.5
    centers[last == h-1] = first[last == h-1] + (width-1)*.5
    t = np.linspace(-.5, .5, w)

    def fit(cycles):
        phase = t*(2*np.pi*cycles)
        basis = np.stack((np.sin(phase), np.cos(phase), np.ones(w)), axis=1)
        params = np.linalg.lstsq(basis, centers, rcond=None)[0]
        error = np.abs(basis @ params - centers)
        return float(np.mean(error**2)), cycles, params, error.max()

    # Require enough of a cycle to distinguish an S bend from a quadratic.
    best = min((fit(freq) for freq in np.linspace(.45, 3., 86)), key=lambda r: r[0])
    for radius in (.03, .003):
        best = min((fit(freq) for freq in np.linspace(best[1]-radius, best[1]+radius, 31)),
                   key=lambda r: r[0])
    mse, freq, (s, c, offset), peak = best
    amplitude = np.hypot(s, c)
    wavelength = (w-1)/freq
    if (mse > .18 or peak > 1.05 or wavelength < 5*width
            or amplitude < 4 or 2*np.pi*amplitude/wavelength > 1.8):
        return None

    def band(x, y):
        along, across = (y, x) if vertical else (x, y)
        phase = (along/(w-1)-.5)*(2*np.pi*freq)
        return abs(across - (offset+s*np.sin(phase)+c*np.cos(phase))) <= width/2

    return band, dict(strategy="wave", axis="y" if vertical else "x",
                      band_width=width, wavelength=round(float(wavelength), 2))


def _crossing(mask):
    """Estimate each through road from sections away from the intersection."""
    def line(a):
        h, w = a.shape
        # At the crossing most sections include a piece of the other road.
        # Track the contiguous run at each end, ignoring disjoint runs.
        def runs(col):
            edges = np.diff(np.r_[0, col, 0])
            return [(i, j) for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                    if i > 0 and j < h and 3 <= j-i <= .4*h]

        ends = [runs(a[:, i]) for i in (0, -1)]
        if any(len(r) != 1 for r in ends):
            return None
        l, r = (e[0] for e in ends)
        width = ((l[1]-l[0])+(r[1]-r[0]))*.5
        if abs((l[1]-l[0])-(r[1]-r[0])) > 2:
            return None
        guess = np.linspace((sum(l)-1)/2, (sum(r)-1)/2, w)
        x = np.arange(w)
        # Follow only the run containing the predicted centre.
        mid = np.rint(guess).astype(int)
        rows = np.arange(h)[:, None]
        first = np.where((rows < mid) & ~a, rows, -1).max(0)+1
        last = np.where((rows > mid) & ~a, rows, h).min(0)-1
        widths = last-first+1
        good = a[mid, x] & (abs(widths-width) <= 1.5)
        if good.mean() < .4:
            return None
        slope, intercept = np.polyfit(x[good], (first[good]+last[good])*.5, 1)
        return slope, intercept, float(widths[good].mean())

    horizontal, vertical = line(mask), line(mask.T)
    if horizontal is None or vertical is None:
        return None
    m, b, dy = horizontal
    n, c, dx = vertical
    if abs(1-m*n) < .4 or max(abs(m), abs(n)) < .02:
        return None

    def band(x, y):
        return (abs(y-m*x-b) <= dy/2) | (abs(x-n*y-c) <= dx/2)

    return band, dict(strategy="crossing", arms=4, widths=[round(dx, 2), round(dy, 2)])


def extended_shape(mask):
    return _crossing(mask) or _wave(mask) or _wave(mask, vertical=True)

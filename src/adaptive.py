"""自动扩图只接收可用样本。在样本内部另留一圈，用相同的像素比较候选。"""
import numpy as np
from PIL import Image, ImageFilter

from .directional import directional
from .expansion import Layout, expand
from .expansion_validation import make_scorer
from .lattice import lattice, seamless, wrap
from .structure import continue_structure
from .tracks import direction
from .verges import verges

PROBE_STEPS = 16


def _probe(photo):
    # 保留原生分辨率，限制试扩面积。最小的 64 像素样本也能留出 8 像素宽的边。
    h, w = photo.shape[:2]
    y, x = max(0, (h-1024)//2), max(0, (w-1024)//2)
    region = photo[y:y+1024, x:x+1024].copy()
    h, w = region.shape[:2]
    # 保留足够多的重复单元，避免长周期织物在试扩中丢失一个周期。
    top, left = max(8, h//18), max(8, w//18)
    return region, region[top:h-top, left:w-left].copy(), Layout(w, h, left, top)


def _profile(center):
    """用两种间距的亮度变化区分长纹、颗粒和平坦区域，不猜测物体类别。"""
    gray = center.mean(axis=2, dtype=np.float32)
    ratios = []
    for step in (1, 4):
        dy = np.abs(gray[step:] - gray[:-step]).mean()
        dx = np.abs(gray[:, step:] - gray[:, :-step]).mean()
        ratios.append(float((dy+.15)/(dx+.15)))
    if min(ratios) > 1.35:
        return "horizontal", "x"
    if max(ratios) < 1/1.35:
        return "vertical", "y"
    if gray.std() < 2:
        return "flat", None
    r, g, b = center.mean((0, 1))
    if g > r+4 and g > b+8:
        return "grass", None
    return ("gravel" if gray.std() > 22 and max(r, g, b)-min(r, g, b) < 12
            else "texture"), None


def _continuity(image, center, plan, axis):
    """跨越边界测量多种距离的色差，长纹重点检查沿纹理方向有没有断裂。"""
    h, w = center.shape[:2]
    samples = []
    def profile(strip, start, stop):
        for span in (1, 3, 8, 16):
            if span > start:
                break
            for at in (start, stop):
                samples.append(np.abs(strip[at-span:at] - strip[at:at+span]).mean())
    if axis != "x":
        profile(image[:, plan.left:plan.left+w], plan.top, plan.top+h)
    if axis != "y":
        profile(image[plan.top:plan.top+h].swapaxes(0, 1), plan.left, plan.left+w)
    return np.asarray(samples)


def _ranker(region, center, plan, axis):
    measure, reference = make_scorer(region, center, plan)
    signal = region.astype(np.float32)
    contrast = 3 + signal.std((0, 1)).mean()
    edge = 2 + sum(np.abs(np.diff(signal, axis=i)).mean() for i in (0, 1))/2
    boundary = _continuity(signal, center, plan, axis)
    hidden = np.ones(region.shape[:2], bool)
    hidden[plan.top:plan.top+len(center), plan.left:plan.left+center.shape[1]] = False

    def structure(data):
        # 去掉慢变光照及极细颗粒，在留出区域比较中尺度图案的位置。
        gray = Image.fromarray(data).convert("L")
        fine = np.asarray(gray.filter(ImageFilter.GaussianBlur(2)), np.float32)
        coarse = np.asarray(gray.filter(ImageFilter.GaussianBlur(11)), np.float32)
        band = (fine-coarse)[hidden]
        return band - band.mean()

    target = structure(region)
    power = np.mean(target*target)

    def score(method, result):
        values = measure(result)
        # 以样本的对比度和相邻像素差归一化，避免高对比材质被单项数值支配。
        actual = _continuity(result.astype(np.float32), center, plan, axis)
        values["continuity"] = round(float(np.mean(abs(actual-boundary)/(boundary+1))), 5)
        band = structure(result)
        values["structure"] = round(float(np.mean((band-target)**2)/(power+np.mean(band*band)+1)), 5)
        loss = ((.25*values["mae"] + .15*values["color"])/contrast
                + (.10*values["gradient"] + .15*values["seam"])/edge
                + .25*values["continuity"] + .10*values["repeat"]/100)
        return dict(method=method, error=round(float(.7*loss+.3*values["structure"]), 6), **values)

    return score, reference["pixels"]


def select(photo, plan, seed, pixel, progress, *, prior=None):
    """试扩用临时小模型。排名确定后才用完整可见样本重新检测或训练。"""
    import torch
    from training.expand import fit

    region, center, trial = _probe(photo)
    progress(.03)
    geometry = continue_structure(center, trial)
    if geometry is None:
        geometry = lattice(center, trial, pixel=pixel)
    # The usual inner crop can remove the last joint of an oblique brick or
    # the only copy of a motif. Keep the outer three pixels unseen and retry.
    # If supported, compare *all* candidates on that same narrow strip.
    h, w = region.shape[:2]
    if (not pixel and min(h, w) >= 144 and max(h, w) <= 640
            and (geometry is None or geometry[1]["strategy"] == "grid")):
        larger = region[3:-3, 3:-3].copy()
        narrow = Layout(w, h, 3, 3)
        retry = lattice(larger, narrow)
        if retry and retry[1]["strategy"] in ("paving", "skew", "pattern"):
            center, trial, geometry = larger, narrow, retry
    kind, axis = _profile(center)
    score, count = _ranker(region, center, trial, axis)
    candidates = []
    if geometry is not None:
        result, info = geometry
        row = score(info["strategy"], result)
        if "fit_iou" in info:
            from .road import _segment
            # A narrow trial can hide a broken road far from the join. Check
            # the entire road silhouette on the unseen strip, not just colour.
            colors = center.astype(np.float32)
            if "materials" in info:
                from .material_bands import segment
                actual = (segment(region, info["materials"]),)
                predicted = (segment(result, info["materials"]),)
            else:
                actual = _segment(region, colors)
                predicted = _segment(result, colors)
            if actual is not None and predicted is not None:
                def border(mask):
                    mask[trial.top:trial.top+len(center), trial.left:trial.left+center.shape[1]] = False
                    return mask
                a, b = border(actual[0]), border(predicted[0])
                row["road_iou"] = round(float((a & b).sum()/max(1, (a | b).sum())), 4)
        candidates.append(row)
    # 小于 64 的训练中心仅对自身做反射填充，不读试验圈。
    h, w = center.shape[:2]
    training = np.pad(center, ((0, max(0, 64-h)), (0, max(0, 64-w)), (0, 0)), mode="reflect")
    # 固定试扩设备，避免显卡卷积的微小随机差异导致接近的候选交换名次。
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    net, _ = fit(training, "cpu", lambda log: progress(.06 + .22*log[-1][0]/PROBE_STEPS),
                 steps=PROBE_STEPS)
    models = [("texture", net), ("multiscale", net), ("compact", net)]
    if prior is not None:
        tuned, _ = fit(training, "cpu", lambda log: progress(.28 + .17*log[-1][0]/PROBE_STEPS),
                       steps=PROBE_STEPS, prior=prior)
        models.append(("pretrained", tuned))
    alignment = direction(center)
    guided_net = tuned if prior is not None else net
    lanes = verges(center, trial)
    if lanes is not None:
        models.append(("lanes", guided_net))
    if alignment is not None and abs(alignment[1]) >= .18:
        models.append(("tracks", guided_net))
    for index, (name, model) in enumerate(models):
        def advance(stage, fraction):
            step = .8*fraction if stage == "extend" else .8+.2*fraction
            progress(.45 + .4*(index+step)/len(models))

        prediction = expand(center, trial, model, seed, advance, pixel=pixel,
                            multiscale=name == "multiscale", diverse=name in ("compact", "pretrained", "tracks", "lanes"),
                            tracks=alignment if name == "tracks" else None,
                            guide=lanes[0] if name == "lanes" else None)
        candidates.append(score(name, prediction))
    if axis:
        prediction = directional(center, trial, seed, axis, pixel=pixel,
                                 progress=lambda part: progress(.85 + .1*part))
        candidates.append(score("directional", prediction))
    progress(.96)
    candidates.sort(key=lambda row: row["error"])
    # Prefer a verified through road. For oblique lines with close scores,
    # alignment is more informative than a small difference in seam colour.
    limit = candidates[0]["error"] * 1.15
    best = candidates[0]

    def priority(row):
        if row.get("road_iou", 0) >= .93:
            return 0
        if row["method"] in ("tracks", "lanes") and row["error"] <= limit:
            return 1
        # Several complete rows and columns provide stronger evidence than
        # incidental grain. Break close ties only with a measurably better join.
        if (row["method"] == "grid" and not pixel and not axis
                and row["error"] <= 1.05*best["error"] and row["seam"] < .8*best["seam"]):
            px, py = geometry[1]["period"]
            if w >= 4*px and h >= 4*py:
                return 1
        return 2
    candidates.sort(key=priority)
    report = dict(kind=kind, axis=axis, size=[trial.width, trial.height], center=[w, h],
                  pixels=count, steps=PROBE_STEPS, candidates=candidates)
    match = None
    for entry in candidates:
        winner = entry["method"]
        if winner == "lanes":
            final = verges(photo, plan)
            if final is not None:
                break
            entry["rejected"] = True
            continue
        if winner == "tracks":
            detected = direction(photo)
            if detected is not None:
                def angle(params):
                    vertical, slope, _ = params
                    return np.arctan2(1, slope) if vertical else np.arctan(slope)
                if abs(np.sin(angle(alignment) - angle(detected))) < .1:
                    report["tracks"] = list(detected)
                    break
            entry["rejected"] = True
            continue
        if winner in ("texture", "multiscale", "compact", "pretrained", "directional"):
            break
        # 内部规则不一定覆盖整幅图。完整样本复核不通过时改取下一名。
        if winner in ("grid", "pattern", "paving", "skew"):
            match = lattice(photo, plan, pixel=pixel)
        else:
            match = continue_structure(photo, plan)
        if match is not None and match[1]["strategy"] == winner:
            report["kind"] = winner
            break
        match = None
        entry["rejected"] = True
    if winner in ("texture", "compact", "pretrained", "multiscale") and not axis and seamless(photo):
        # Cropping destroys a single tile's outer join. This check uses only
        # visible opposite edges, independently of the internal trial scores.
        winner = "wrap"
        report["kind"] = winner
        report["candidates"].insert(0, dict(method=winner, edge_check=True))
        match = wrap(photo, plan), dict(strategy=winner)
    report["chosen"] = winner
    progress(1.)
    return report, match

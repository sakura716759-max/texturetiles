"""Optional boundary correction for non-pixel expansion. Only generated pixels can change."""
from functools import lru_cache
import pickle

import numpy as np


@lru_cache(maxsize=1)
def _load(path, modified):
    import torch
    from training.seam import SeamUNet, Policy, VERSION
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["version"] != VERSION:
        raise ValueError("Unexpected seam model version")
    with torch.random.fork_rng(devices=[]):
        generator, policy = SeamUNet(), Policy()
    for module, name in ((generator, "generator"), (policy, "policy")):
        module.load_state_dict(record[name])
        module.eval()
        if not all(torch.isfinite(p).all() for p in module.state_dict().values()):
            raise ValueError("Invalid seam weights")
    return generator, policy


def _strip(view, start, stop, edge, generator, policy):
    """Normalize every side to a left-to-right join. Feather overlapping decisions."""
    import torch
    from training.seam import choices, features
    n = stop-start
    depth = min(24, view.shape[1]-edge)
    if not depth:
        return np.zeros(4, int), 0
    fixed = view[start:stop, edge-24:edge].astype(np.float32)
    expected = abs(np.diff(fixed, axis=1)).mean()
    jump = abs(view[start:stop, edge]-fixed[:, -1]).mean()
    # Individual high-contrast features can be natural. Avoid flattening
    # texture or erasing grout when the side as a whole is already smooth.
    if jump <= expected + max(.8, .08*expected):
        return np.zeros(4, int), 0
    rows = np.arange(0, n+32, 32)[:, None] + np.arange(-32, 32)
    indices = (rows+start).clip(start, stop-1)
    cols = (edge+np.arange(-32, 32)).clip(0, view.shape[1]-1)
    batch = view[indices[..., None], cols]
    with torch.inference_mode():
        data = torch.from_numpy(batch).permute(0, 3, 1, 2).float()/127.5-1
        opts = choices(generator, data)
        scores, _ = policy(features(opts))
        actions = scores.argmax(1)
        pred = opts[torch.arange(len(data)), actions]
        change = ((pred-data)[..., 32:32+depth]*127.5).permute(0, 2, 3, 1).numpy()
    # Compare with natural cross-section differences on the visible side.
    # An edge already consistent with the source needs no correction.
    ref = batch[:, :, :32].astype(np.float32)
    normal = abs(np.diff(ref, axis=2)).mean((1, 2, 3))
    before = batch[:, :, 32]-ref[:, :, -1]
    baseline = abs(before).mean((1, 2))
    candidate = abs(before+change[:, :, 0]).mean((1, 2))
    keep = ((baseline <= normal+1) | (abs(candidate-normal) >= abs(baseline-normal))
            | (actions.numpy() == 0))
    change[keep] = 0
    change = np.clip(change, -28, 28)
    delta = np.zeros((n+96, depth, 3), np.float32)
    window = (1-abs(np.arange(64)-31.5)/32).astype(np.float32)
    for j, patch in enumerate(change):
        delta[j*32:j*32+64] += patch*window[:, None, None]
    target = view[start:stop, edge:edge+depth]
    adjusted = (target + delta[32:32+n]).round().clip(0, 255).astype(np.uint8)
    if abs(abs(adjusted[:, 0]-fixed[:, -1]).mean()-expected) >= jump-expected:
        return np.array([len(keep), 0, 0, 0]), 0
    changed = int(np.any(adjusted != target, axis=2).sum())
    target[:] = adjusted
    return np.bincount(np.where(keep, 0, actions.numpy()), minlength=4), changed


def refine(image, photo, plan):
    """Return the untouched input when weights are absent, damaged or incompatible."""
    from training.seam import ACTIONS, VERSION, WEIGHTS
    try:
        generator, policy = _load(WEIGHTS, WEIGHTS.stat().st_mtime_ns)
    except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError,
            RuntimeError, AttributeError, pickle.UnpicklingError):
        return image, None
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = image.copy()
    h, w = photo.shape[:2]
    total, changed = np.zeros(len(ACTIONS), int), 0
    for axis, across, start, width, length in ((0, plan.top, plan.left, h, w),
                                                (1, plan.left, plan.top, w, h)):
        view = result.swapaxes(0, axis)
        for frame, edge in ((view, start+length), (view[:, ::-1], view.shape[1]-start)):
            counts, pixels = _strip(frame, across, across+width, edge, generator, policy)
            total += counts
            changed += pixels
    return result, dict(version=VERSION, actions=dict(zip(ACTIONS, total.tolist())), pixels=changed)

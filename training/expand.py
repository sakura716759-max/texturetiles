"""Learn one RGB texture from masked crops at multiple scales."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "ground-fill-v2"
STEPS = 500


class GroundFill(nn.Module):
    """Predict masked pixels and restore detail from a softened RGB guide."""
    def __init__(self):
        super().__init__()
        layers = []
        for i in range(5):
            layers += [nn.Conv2d(4 if i == 0 else 32, 32, 3, padding=1), nn.LeakyReLU(.1)]
        self.body = nn.Sequential(*layers, nn.Conv2d(32, 3, 3, padding=1))
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, guide, missing):
        known = guide.masked_fill(missing, 0)
        return known + self.body(torch.cat((known, missing.float()), dim=1))

    @staticmethod
    def soften(x):
        return x * .55 + F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) * .45

    @torch.inference_mode()
    def restore(self, pixels, missing):
        data = torch.as_tensor(np.ascontiguousarray(pixels), device=self.mean.device)
        x = (data.permute(2, 0, 1)[None].float() - self.mean) / self.std
        mask = torch.as_tensor(np.ascontiguousarray(missing), device=x.device)[None, None]
        # Do not leak zero placeholders into observed border pixels.
        smooth = self.soften(x)
        near_mask = F.max_pool2d(mask.float(), 3, 1, 1).bool()
        pred = self(torch.where(near_mask, x, smooth), mask)
        result = (pred * self.std + self.mean).clamp(0, 255)
        return result[0].permute(1, 2, 0).cpu().numpy()


def _batch(data, rng, n, side):
    device = data.device
    def sample(high):
        return torch.randint(high, (n, 1, 1), device=device, generator=rng)
    y = torch.arange(side, device=device).view(1, -1, 1)
    x = y.transpose(1, 2)
    target = data[y + sample(data.shape[0] - side + 1),
                  x + sample(data.shape[1] - side + 1)].permute(0, 3, 1, 2)
    # Alternate open borders and narrow gaps. Score only the nearest three unknown
    # pixels of open borders, which are used to select the next strip at inference.
    axis = torch.where(sample(2).bool(), x, y)
    axis = torch.where(sample(2).bool(), axis, side - 1 - axis)
    offset = axis - (sample(side - 24) + 12)
    missing = ((offset >= 0) & ((offset <= sample(3)) | sample(2).bool()))[:, None]
    score = (offset < 3)[:, None]
    return target, missing, score


def fit(pixels, device, progress, steps=STEPS):
    """Return a model plus actual mean loss readings. progress may raise to cancel."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(716)
        net = GroundFill().to(device)
    rng = torch.Generator(device=device).manual_seed(717)
    data = torch.as_tensor(pixels, device=device).float()
    std, mean = torch.std_mean(data, dim=(0, 1), unbiased=False)
    net.mean.copy_(mean.view_as(net.mean))
    net.std.copy_(std.clamp(min=8).view_as(net.std))
    data = (data - mean) / std.clamp(min=8)
    # Three native crops for grain, one half-resolution crop for broader context.
    # The smallest supported source is 64x64. Never pad in unavailable pixels.
    half = F.avg_pool2d(data.permute(2, 0, 1), 2, 2).permute(1, 2, 0)
    scales = ((data, 32), (data, 48), (data, 64), (half, min(64, *half.shape[:2])))
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    history = []
    interval = max(1, steps // 100)
    losses = []
    for i in range(1, steps + 1):
        level, side = scales[(i - 1) % len(scales)]
        target, missing, score = _batch(level, rng, 8, side)
        guide = net.soften(target)
        near = F.max_pool2d(missing.float(), 3, 1, 1).bool()
        guess = net(torch.where(near, target, guide), missing)
        # Ignore padding, give masked predictions most of the weight.
        errors = (guess - target).abs().mean(1, keepdim=True)
        weights = torch.where(missing, 8., 1.) * score
        core = (..., slice(6, -6), slice(6, -6))
        loss = (errors * weights)[core].sum() / weights[core].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.detach())
        if i == 1 or i % interval == 0 or i == steps:
            value = torch.stack(losses).mean().item()
            if not math.isfinite(value):
                raise RuntimeError("训练损失异常，请换一张纹理重新尝试。")
            history.append([i, round(value, 6)])
            losses.clear()
            progress(history)
    return net.eval(), history


def learn(pixels, key: str, path: Path, device, progress):
    if path.exists():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["version"] == VERSION and record["key"] == key and record["steps"] == STEPS:
            net = GroundFill()
            net.load_state_dict(record["weights"])
            return net.to(device).eval(), record["loss"], True
    net, history = fit(pixels, device, progress, steps=STEPS)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(dict(version=VERSION, key=key, steps=STEPS, loss=history,
                    weights=net.state_dict()), temp)
    temp.replace(path)
    return net, history, False

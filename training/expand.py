"""Learn one RGB texture from masked crops at multiple scales."""
import hashlib
import io
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "ground-fill-v2"
STEPS = 500
TRANSFER_VERSION = "ground-fill-transfer-v1"
TRANSFER_STEPS = 64
PRIOR = Path(__file__).resolve().parents[1] / "models" / "ground_prior_v1.pt"


class GroundFill(nn.Module):
    """Predict masked pixels and restore detail from a softened RGB guide."""
    def __init__(self):
        """搭建接收 RGB 和缺失掩码的六层卷积网络，并注册单图归一化所需的均值与标准差。"""
        super().__init__()
        layers = []
        for i in range(5):
            layers += [nn.Conv2d(4 if i == 0 else 32, 32, 3, padding=1), nn.LeakyReLU(.1)]
        self.body = nn.Sequential(*layers, nn.Conv2d(32, 3, 3, padding=1))
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, guide, missing):
        """遮住未知像素，将缺失掩码作为第四通道，预测应加到可见图像上的 RGB 修正量。"""
        known = guide.masked_fill(missing, 0)
        return known + self.body(torch.cat((known, missing.float()), dim=1))

    @staticmethod
    def soften(x):
        """混合原图和局部均值，让网络学习从略模糊的输入恢复纹理细节。"""
        return x * .55 + F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) * .45

    @torch.inference_mode()
    def restore(self, pixels, missing):
        """标准化输入并预测缺失区和细节，避免掩码附近受空值污染，返回原像素量级的 RGB 数组。"""
        data = torch.as_tensor(np.ascontiguousarray(pixels), device=self.mean.device)
        x = (data.permute(2, 0, 1)[None].float() - self.mean) / self.std
        mask = torch.as_tensor(np.ascontiguousarray(missing), device=x.device)[None, None]
        # 缺口旁保留原始输入，防止占位零值被平滑进已知像素。
        smooth = self.soften(x)
        near_mask = F.max_pool2d(mask.float(), 3, 1, 1).bool()
        pred = self(torch.where(near_mask, x, smooth), mask)
        result = (pred * self.std + self.mean).clamp(0, 255)
        return result[0].permute(1, 2, 0).cpu().numpy()


def _batch(data, rng, n, side):
    """随机裁取训练块，模拟开放边界或窄缝，返回真值、缺失掩码和参与评分的范围。"""
    device = data.device
    def sample(high):
        """为批内每个裁块独立抽取一个可广播到整块的随机整数。"""
        return torch.randint(high, (n, 1, 1), device=device, generator=rng)
    y = torch.arange(side, device=device).view(1, -1, 1)
    x = y.transpose(1, 2)
    target = data[y + sample(data.shape[0] - side + 1),
                  x + sample(data.shape[1] - side + 1)].permute(0, 3, 1, 2)
    # 模拟边缘缺失或窄缝。开放边界只给最近三列或三行未知像素计分，与扩图选块一致。
    axis = torch.where(sample(2).bool(), x, y)
    axis = torch.where(sample(2).bool(), axis, side - 1 - axis)
    offset = axis - (sample(side - 24) + 12)
    missing = ((offset >= 0) & ((offset <= sample(3)) | sample(2).bool()))[:, None]
    score = (offset < 3)[:, None]
    return target, missing, score


def masked_loss(net, target, missing, score):
    """跨材质预训练和单图学习共用与推理一致的遮挡方式。"""
    guide = net.soften(target)
    near = F.max_pool2d(missing.float(), 3, 1, 1).bool()
    guess = net(torch.where(near, target, guide), missing)
    # 跳过受填充影响的外圈六像素，缺失位置的误差权重是已知位置的八倍。
    errors = (guess - target).abs().mean(1, keepdim=True)
    weights = torch.where(missing, 8., 1.) * score
    core = (..., slice(6, -6), slice(6, -6))
    return (errors * weights)[core].sum() / weights[core].sum()


def read_prior(path):
    """返回卷积参数和文件指纹，避免重训后沿用旧的单图缓存。"""
    try:
        raw = path.read_bytes()
        record = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if record["version"] != TRANSFER_VERSION:
            raise ValueError("扩图预训练权重版本不兼容。")
        with torch.random.fork_rng(devices=[]):
            body = GroundFill().body
        body.load_state_dict(record["body"])
        if not all(torch.isfinite(p).all() for p in body.parameters()):
            raise ValueError("扩图预训练权重含非有限数值。")
        return body.state_dict(), hashlib.sha256(raw).hexdigest()
    except (OSError, EOFError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError("扩图预训练权重缺失或损坏，请检查 models/ground_prior_v1.pt。") from exc


def fit(pixels, device, progress, steps=STEPS, *, prior=None):
    """从单张地面图的多尺度遮挡样本训练补全网络，返回模型和分段平均损失。回调可中止训练。"""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(716)
        net = GroundFill().to(device)
    if prior is not None:
        net.body.load_state_dict(prior)
    rng = torch.Generator(device=device).manual_seed(717)
    data = torch.as_tensor(pixels, device=device).float()
    std, mean = torch.std_mean(data, dim=(0, 1), unbiased=False)
    net.mean.copy_(mean.view_as(net.mean))
    net.std.copy_(std.clamp(min=8).view_as(net.std))
    data = (data - mean) / std.clamp(min=8)
    # 原分辨率的三种裁块学习颗粒，半分辨率裁块提供更大视野。小图只取实际可用的范围。
    half = F.avg_pool2d(data.permute(2, 0, 1), 2, 2).permute(1, 2, 0)
    scales = ((data, 32), (data, 48), (data, 64), (half, min(64, *half.shape[:2])))
    lr = .002 if prior is None else .0003
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr/10)
    history = []
    interval = max(1, steps // 100)
    losses = []
    for i in range(1, steps + 1):
        level, side = scales[(i - 1) % len(scales)]
        loss = masked_loss(net, *_batch(level, rng, 8, side))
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


def learn(pixels, key: str, path: Path, device, progress, *, prior=None, steps=None):
    """复用版本、图像标识和步数都匹配的缓存，否则重新训练并保存，返回模型、损失记录和缓存命中标记。"""
    version = VERSION if prior is None else TRANSFER_VERSION
    if steps is None:
        steps = STEPS if prior is None else TRANSFER_STEPS
    if path.exists():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["version"] == version and record["key"] == key and record["steps"] == steps:
            net = GroundFill()
            net.load_state_dict(record["weights"])
            return net.to(device).eval(), record["loss"], True
    net, history = fit(pixels, device, progress, steps=steps, prior=prior)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(dict(version=version, key=key, steps=steps, loss=history,
                    weights=net.state_dict()), temp)
    temp.replace(path)
    return net, history, False

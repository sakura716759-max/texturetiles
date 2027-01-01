"""Conditional seam restoration and a one-step policy for choosing local corrections."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VERSION = "seam-unet-bandit-v1"
WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'ground_seams_v1.pt'
ACTIONS = ('keep', 'tone', 'gan', 'light')


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, padding_mode='replicate'),
                         nn.LeakyReLU(.15))


class SeamUNet(nn.Module):
    """64 px crops, left half fixed. The residual fades before the outer edge."""
    def __init__(self):
        super().__init__()
        self.inp = block(5, 16)
        self.enc = block(16, 24, 2)
        self.core = nn.Sequential(block(24, 48, 2), block(48, 48), block(48, 32))
        self.up = block(32+24, 24)
        self.out = nn.Sequential(block(24+16, 16), nn.Conv2d(16, 3, 3, padding=1))
        x = torch.arange(64)[None, None, None, :] - 32
        band = (1-x/24).clamp(0, 1)*(x >= 0)
        self.register_buffer("guide", torch.cat(((x >= 0).float(), band), 1).expand(1, 2, 64, 64).clone())

    def forward(self, source):
        # RGB in [-1,1], distance and side channels are fixed in tangent coordinates.
        x = self.inp(torch.cat((source, self.guide.expand(len(source), -1, -1, -1)), 1))
        y = self.enc(x)
        z = self.up(torch.cat((F.interpolate(self.core(y), scale_factor=2), y), 1))
        delta = self.out(torch.cat((F.interpolate(z, scale_factor=2), x), 1))
        return (source + .45*delta.tanh()*self.guide[:, 1:]).clamp(-1, 1)


class PatchJudge(nn.Module):
    """Conditional PatchGAN. Independent discriminators see two spatial scales."""
    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList([nn.Sequential(block(6, 16, 2), block(16, 32, 2),
                                                 block(32, 48, 2), nn.Conv2d(48, 1, 3, padding=1))
                                     for _ in range(2)])

    def forward(self, source, candidate):
        joint = torch.cat((source, candidate), 1)[..., 16:56]
        return [self.levels[0](joint), self.levels[1](F.avg_pool2d(joint, 2))]


def choices(model, source):
    generated = model(source)
    diff = (source[..., 28:32]-source[..., 32:36]).mean(-1, keepdim=True)
    diff = F.avg_pool2d(diff, (13, 1), 1, (6, 0), count_include_pad=False)
    tone = (source + diff.clamp(-.24, .24)*model.guide[:, 1:]).clamp(-1, 1)
    return torch.stack((source, tone, generated, (source+generated)*.5), 1)


def features(options):
    """Use only the proposed patches. Never supply a reference image at inference."""
    grad = options.diff(dim=-1).abs().mean((2, 3))
    boundary = grad[..., 31]
    normal = .5*(grad[..., 20:31].mean(-1)+grad[..., 32:43].mean(-1))
    offset = (options[..., 26:32]-options[..., 32:38]).mean((3, 4)).abs().mean(2)
    change = (options-options[:, :1]).abs()[..., 32:44].mean((2, 3, 4))
    return torch.cat([v.mul(15).log1p() for v in (boundary, normal, offset, change)], 1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        self.actor = nn.Linear(32, len(ACTIONS))
        self.critic = nn.Linear(32, 1)

    def forward(self, x):
        hidden = self.body(x)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

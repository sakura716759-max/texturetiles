"""用各自材质的配对裁块训练 4 倍超分模型，保留原生成器和实验数据。"""
import argparse
import random
import time

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor

from src.config import MATERIALS, RESULT_DIR
from src.super_resolution import TextureSR, reference_hash, sr_checkpoint, sr_version
from .loss import TextureLoss, gram


def discriminator(channels):
    """构建带谱归一化的局部判别器，给高清图的各个区域打出真假分数。"""
    layers = []
    for width, stride in ((32, 1), (32, 2), (64, 1), (64, 2), (96, 1), (96, 2)):
        layers.extend([nn.utils.spectral_norm(nn.Conv2d(channels, width, 3, stride, 1)),
                       nn.LeakyReLU(0.2)])
        channels = width
    return nn.Sequential(*layers, nn.utils.spectral_norm(nn.Conv2d(channels, 1, 3, padding=1)))


def batch_pairs(photo, count, side=128):
    """从照片随机裁块并改变朝向，返回同一区域的四倍降采样图和高清目标图。"""
    # 每次改变起点和朝向，使用和生成器训练图相同的 Lanczos 下采样。
    crops = []
    for _ in range(count):
        x = random.randint(0, photo.width - side)
        y = random.randint(0, photo.height - side)
        crop = photo.crop((x, y, x + side, y + side))
        op = random.randrange(8)
        if op:
            crop = crop.transpose(Image.Transpose(op - 1))
        crops.append(crop)
    low = [c.resize((side // 4, side // 4), Image.Resampling.LANCZOS) for c in crops]
    return torch.stack(list(map(to_tensor, low))), torch.stack(list(map(to_tensor, crops)))


def perceptual(net, fake, real):
    """比较三层 VGG 特征的纹理统计，并在第 15 层额外比较对应位置的特征。"""
    # 在相同空间位置约束中层结构，同时匹配表面颗粒的特征统计。
    x = (torch.cat([fake, real], 0).expand(-1, 3, -1, -1) - net.mean) / net.std
    loss = 0
    for i, layer in enumerate(net.features):
        x = layer(x)
        if i in (3, 8, 15):
            a, b = x.chunk(2)
            ga, gb = gram(a), gram(b)
            loss = loss + F.mse_loss(ga, gb) / gb.square().mean().clamp_min(1e-8)
            if i == 15:
                return loss + 0.4 * F.l1_loss(a, b) / b.abs().mean().clamp_min(1e-8)


def train(args):
    """用低清与高清配对块训练超分网络，从第 201 步起加入对抗训练，定期保存权重。"""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    material = args.material
    channels = MATERIALS[material]["channels"]
    photo = Image.open(MATERIALS[material]["reference"]).convert("L" if channels == 1 else "RGB")
    net = TextureSR(channels).to(device)
    disc = discriminator(channels).to(device)
    vgg = TextureLoss(to_tensor(photo.convert("RGB").crop((0, 0, 128, 128)))[None].to(device))
    gen_opt = torch.optim.Adam(net.parameters(), lr=0.0004, betas=(0.9, 0.99))
    disc_opt = torch.optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(gen_opt, args.steps, eta_min=0.00004)
    started = time.perf_counter()
    print(f"Training on {device} ({sum(p.numel() for p in net.parameters())} parameters)", flush=True)
    for step in range(1, args.steps + 1):
        low, high = batch_pairs(photo, args.batch)
        low, high = low.to(device), high.to(device)
        gen_opt.zero_grad(set_to_none=True)
        # 训练时丢弃裁块边缘，避免学习照片裁剪造成的边界。
        fake = net(low, torch.randn_like(high[:, :1]))[..., 16:-16, 16:-16]
        real = high[..., 16:-16, 16:-16]
        loss = 3 * F.l1_loss(fake, real) + perceptual(vgg, fake, real)
        if step > 200:
            disc.requires_grad_(True)
            disc_opt.zero_grad(set_to_none=True)
            # 更新判别器时切断生成图的梯度，避免这一步改动超分网络。
            a, b = disc((torch.cat([real, fake.detach()]) - 0.5) * 6).chunk(2)
            d_loss = F.relu(1 - a).mean() + F.relu(1 + b).mean()
            d_loss.backward()
            disc_opt.step()
            # 冻结判别器参数，保留分数到生成图的梯度来指导超分网络。
            disc.requires_grad_(False)
            loss = loss - 0.035 * disc((fake - 0.5) * 6).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        gen_opt.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"{step}/{args.steps} loss={loss.item():.5f} {time.perf_counter()-started:.1f}s",
                  flush=True)
        if step % 500 == 0 or step == args.steps:
            path = sr_checkpoint(material) if step == args.steps else RESULT_DIR / "sr" / material / f"step_{step}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            torch.save(dict(version=sr_version(material), reference_sha256=reference_hash(material), step=step,
                            settings=vars(args), state_dict=net.state_dict()), temp)
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=["gravel", "grass"], default="gravel")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=716)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("步数和批量必须为正整数")
    train(args)

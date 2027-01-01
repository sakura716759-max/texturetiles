"""Reproduce the optional local U-Net + PatchGAN + contextual bandit weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .pretrain_expansion import sources, verified
from .seam import PatchJudge, Policy, SeamUNet, VERSION, WEIGHTS, choices, features

MANIFEST = Path(__file__).resolve().parents[1]/"data"/"seam_textures.json"
SEED = 8193


def records():
    rows = sources(include_test=True) + json.loads(MANIFEST.read_bytes())
    if any(len(set(row[k] for row in rows)) != len(rows) for k in ("sha256", "id")):
        raise ValueError("Repeated texture in training manifest")
    return rows


def samples(rows, split, device):
    # Twelve disjoint 256 px squares/source. Separate textures supply validation and test.
    patches = []
    for row in rows:
        if row["split"] == split:
            with Image.open(verified(row)) as im:
                a = np.asarray(im.convert("RGB"))
            for y in range(0, 768, 256):
                for x in range(0, 1024, 256):
                    patches.append(a[y:y+256, x:x+256])
    return torch.from_numpy(np.stack(patches)).to(device)


def batch(images, count, rng):
    """Real patches with simulated exposure seams, patch offsets and soft cut lines."""
    device = images.device

    def rand(*shape):
        return torch.rand((count, *shape), generator=rng, device=device)

    def pos(end):
        return torch.randint(end, (count, 1, 1), generator=rng, device=device)

    d = torch.arange(64, device=device)[None, None, :]
    y, x = d.transpose(1, 2), d
    u, v = torch.where(pos(2).bool(), 63-x, x), torch.where(pos(2).bool(), 63-y, y)
    flip = pos(2).bool()
    sy, sx = torch.where(flip, u, v)+pos(193), torch.where(flip, v, u)+pos(193)
    real = images[pos(len(images)), sy, sx].permute(0, 3, 1, 2).float()/127.5 - 1
    kind = rand(1, 1, 1)
    # Keep clean controls and uncorrectable phase shifts. In both cases learn
    # to leave high-frequency detail alone instead of inventing a new pattern.
    real = torch.where((kind < .14) & (x >= 32), real.roll(7, 2), real)
    drift = (rand(1, 1, 1)-.5)*.54 + (rand(3, 1, 1)-.5)*.16
    drift = drift + (rand(1, 1, 1)-.5)*.12*(y-32)/32
    strength = (1-(x-32)/24).clamp(0, 1)*(x >= 32)
    blurred = F.avg_pool2d(real, 3, 1, 1, count_include_pad=False)
    corrupt = real + strength*((kind > .28)*drift + (kind > .72)*.68*(blurred-real))
    return corrupt.clamp(-1, 1), real


def l1(x):
    return x.abs().mean((1, 2, 3))


def errors(pred, real):
    diff = (pred-real)[..., 31:56]
    rgb = l1(diff)
    gradient = l1(diff.diff(dim=3)) + l1(diff.diff(dim=2))
    join = l1(diff[..., 1:2])
    contrast = l1(F.avg_pool2d(diff, 5, 1))
    return .4*rgb + .22*gradient + .23*join + .15*contrast


def train_policy(x, rewards, steps):
    """One-step PPO. The actor and critic see only on-policy sampled returns."""
    net = Policy().to(x.device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    for _ in range(steps):
        idx = torch.randint(len(x), (256,), device=x.device)
        obs = x[idx]
        with torch.no_grad():
            logit, value = net(obs)
            old = torch.distributions.Categorical(logits=logit)
            act = old.sample()
            gain = rewards[idx, act]
            advantage = gain-value
            advantage = (advantage-advantage.mean())/(advantage.std()+1e-6)
            logp = old.log_prob(act)
        for _ in range(3):
            logit, estimate = net(obs)
            policy = torch.distributions.Categorical(logits=logit)
            ratio = (policy.log_prob(act)-logp).exp()
            clipped = torch.minimum(advantage*ratio, advantage*ratio.clamp(.8, 1.2))
            loss = -clipped.mean() + .5*F.mse_loss(estimate, gain) - .017*policy.entropy().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .7)
            opt.step()
    return net.eval()


@torch.no_grad()
def examples(model, data, count, seed):
    rng = torch.Generator(device=data.device).manual_seed(seed)
    obs, cost = [], []
    for _ in range(count):
        test, real = batch(data, 64, rng)
        patches = choices(model, test)
        obs.append(features(patches))
        cost.append(torch.stack([errors(p, real) for p in patches.unbind(1)], dim=1))
    return torch.cat(obs), torch.cat(cost)


@torch.no_grad()
def evaluate(model, actor, data):
    x, costs = examples(model, data, 32, SEED+5)
    act = actor(x)[0].argmax(1)
    losses = costs.gather(1, act[:, None])
    return dict(actions=act.bincount(minlength=4).tolist(), means=costs.mean(0).tolist(),
                selected=losses.mean().item())


def run(args):
    rows = records()
    if args.download:
        for r in rows:
            verified(r, download=True)
        return
    if min(args.steps, args.policy_steps) < 1:
        raise ValueError("Require positive training steps")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = torch.Generator(device=device).manual_seed(SEED)
    train, valid = (samples(rows, split, device) for split in ("train", "validation"))
    print(device, len(train), "training patches,", len(valid), "validation", flush=True)
    net, judge = SeamUNet().to(device), PatchJudge().to(device)
    gen = torch.optim.Adam(net.parameters(), .00065, betas=(.5, .99))
    disc = torch.optim.Adam(judge.parameters(), .00022, betas=(.5, .99))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(gen, args.steps, eta_min=.00008)
    best = float("inf")
    checkpoint = None
    for i in range(1, args.steps+1):
        broken, real = batch(train, 20, rng)
        fake = net(broken)
        judge.requires_grad_(True)
        scores = judge(torch.cat((broken, broken)), torch.cat((real, fake.detach())))
        dloss = sum(F.relu(1-a).mean()+F.relu(1+b).mean() for a, b in (s.chunk(2) for s in scores))*.5
        disc.zero_grad(set_to_none=True)
        dloss.backward()
        disc.step()
        judge.requires_grad_(False)
        adv = -sum(s.mean() for s in judge(broken, fake))*.5
        recon = errors(fake, real).mean()
        loss = recon + .0015*adv
        gen.zero_grad(set_to_none=True)
        loss.backward()
        gen.step()
        schedule.step()
        if i % 300 == 0 or i == args.steps:
            _, costs = examples(net, valid, 8, SEED+1)
            val = costs[:, 2].mean().item()
            print(i, 'validation', costs.mean(0).tolist(), 'disc', dloss.item(), flush=True)
            if val < best:
                best = val
                checkpoint = {k:v.detach().cpu().clone() for k, v in net.state_dict().items()}
                selected = i
    if checkpoint is None:
        raise RuntimeError("No finite checkpoint")
    net.load_state_dict(checkpoint)
    x, costs = examples(net.eval(), train, 384, SEED+4)
    # Normalized reduction vs leaving a seam intact. Charge for editing clean regions.
    rewards = (costs[:, :1]-costs)/(costs[:, :1]+.008)
    actor = train_policy(x, rewards.clamp(-1, 1), args.policy_steps)
    metrics = evaluate(net, actor, valid)
    print('validation', metrics, flush=True)
    if not math.isfinite(metrics["selected"]) or metrics["selected"] >= metrics["means"][0]:
        raise RuntimeError("No validation gain")
    test = evaluate(net, actor, samples(rows, "test", device))
    print('held out', test, flush=True)
    record = dict(version=VERSION, generator=checkpoint, policy=actor.cpu().state_dict(),
                  seed=SEED, steps=args.steps, policy_steps=args.policy_steps, chosen_step=selected,
                  patches=len(train), manifest=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                  validation=metrics, test=test)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.tmp')
    torch.save(record, tmp)
    tmp.replace(args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--policy-steps", type=int, default=800)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args())

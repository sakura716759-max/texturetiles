"""python -m training.train --mode both --steps 2000"""
import argparse
import csv
import json
import time

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from src.a_model import checkpoint, model_version
from src.config import MATERIALS, MODES, PROJECT_ROOT, IMAGE_SIZE
from src.generator import Generator, sample_noise, seed_noise, to_image
from src.hashing import sha256_file
from .loss import TextureLoss

LOG = PROJECT_ROOT / "experiments" / "training"


def train(mode, settings, device, objective, material="gravel"):
    """训练一种填充模式的生成器，记录逐步损失和固定种子预览，最后保存权重与训练配置。"""
    log = LOG if material == "gravel" else LOG / material
    log.mkdir(parents=True, exist_ok=True)
    # 两种填充模式重置到相同的初值和噪声序列，便于单独比较边界处理。
    torch.manual_seed(settings["seed"])
    rng = torch.Generator(device=device).manual_seed(settings["seed"] + 1)
    model = Generator(mode, settings["grayscale"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    steps = settings["steps"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=settings["lr"] * 0.05)
    snapshots = {0, 1, min(100, steps), steps // 2, steps}
    # 固定预览用的噪声，排除换种子对训练快照的影响。
    fixed = [n.to(device) for n in seed_noise(2026)]
    started = time.perf_counter()
    print(f"{mode}, {sum(p.numel() for p in model.parameters())} trainable parameters", flush=True)
    with (log / f"{mode}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "gram", "lr"])
        for step in range(steps + 1):
            if step > 0:
                model.train()
                # 清空上一步梯度。每次重新抽噪声，参考图的统计目标保持不变。
                opt.zero_grad(set_to_none=True)
                loss, style = objective(model(sample_noise(rng, settings["batch"], device)))
                # 梯度经冻结的 VGG 传回生成器，优化器只更新生成器参数。
                loss.backward()
                opt.step()
                writer.writerow([step, loss.item(), style.item(), schedule.get_last_lr()[0]])
                schedule.step()
                if step % 100 == 0 or step in snapshots:
                    if not torch.isfinite(loss):
                        raise RuntimeError("非有限损失，训练中止")
                    print(f"{mode} {step}/{steps} loss={loss.item():.6f} "
                          f"time={time.perf_counter() - started:.1f}s", flush=True)
                    f.flush()
            if step in snapshots:
                with torch.no_grad():
                    to_image(model.eval()(fixed)).save(log / f"{mode}_{step}.png")
    path = checkpoint(mode, material)
    path.parent.mkdir(exist_ok=True)
    # 先完整写入临时文件，再替换正式权重，避免推理读到未完成的文件。
    tmp = path.with_suffix(".tmp")
    torch.save({"settings": settings, "mode": mode, "state_dict": model.cpu().state_dict()}, tmp)
    tmp.replace(path)
    meta = dict(settings, mode=mode, seconds=round(time.perf_counter() - started, 2),
                weight_sha256=sha256_file(path))
    (log / f"{mode}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    """校验训练参数和参考图，预先计算纹理目标，再按所选填充模式分别训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=["gravel", "grass"], default="gravel")
    parser.add_argument("--mode", choices=["both", *MODES], default="both")
    parser.add_argument("--seed", type=int, default=716)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or not 0 < args.lr < 1:
        parser.error("步数和批量必须为正整数，学习率应介于 0 和 1 之间")
    device = torch.device(args.device)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    path = MATERIALS[args.material]["processed"]
    ref = to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    if ref.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        parser.error("请先生成 128×128 的预处理图片")
    settings = dict(version=model_version(args.material), reference_sha256=sha256_file(path),
                    grayscale=torch.equal(ref[:, 0:1].expand_as(ref), ref),
                    seed=args.seed, steps=args.steps, batch=args.batch, lr=args.lr,
                    loss="VGG16_IMAGENET1K_V1_Gram+10_moments", layers=list(TextureLoss.layers),
                    torch=str(torch.__version__), device=torch.cuda.get_device_name(device)
                    if device.type == "cuda" else str(device))
    print(settings, flush=True)
    objective = TextureLoss(ref)
    for mode in (("zeros", "circular") if args.mode == "both" else [args.mode]):
        train(mode, settings, device, objective, args.material)


if __name__ == "__main__":
    main()

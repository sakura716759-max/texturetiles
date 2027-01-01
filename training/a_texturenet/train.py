"""训练纹理生成器。

运行方式（在仓库根目录）：
    python -m training.a_texturenet.train --material gravel \
        --padding-mode zeros --steps 600

训练代码使用仓库现有的 ``data/reference/gravel_reference.jpg``，默认把权重写到
``models/gravel/{padding_mode}.pt``，训练记录写到 ``results/training/``。
普通零填充与循环填充共用本脚本，只需切换 ``--padding-mode``；
所有其他参数保持一致，才能公平比较边界处理的影响。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .data import TextureCropSampler
from .image_utils import save_image_grid, tensor_to_pil
from .losses import DEFAULT_LAYER_INDICES, DEFAULT_LAYER_WEIGHTS, GramTextureLoss
from .model import (
    DEFAULT_NOISE_CHANNELS,
    PADDING_MODES,
    GeneratorConfig,
    TextureGenerator,
    resolve_device,
    sample_noise,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """读取独立版训练的样本、网络配置、优化参数和输出位置。"""
    parser = argparse.ArgumentParser(
        description="训练一个小型纹理生成器（VGG16 Gram 纹理损失）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=PROJECT_ROOT / "data" / "reference" / "gravel_reference.jpg",
        help="参考纹理照片路径",
    )
    parser.add_argument("--material", type=str, default="gravel", help="材质名，用于保存路径")
    parser.add_argument(
        "--padding-mode",
        choices=PADDING_MODES,
        default="zeros",
        help="生成器卷积的填充方式；成员 B 的改进使用 circular",
    )
    parser.add_argument("--steps", type=int, default=600, help="训练优化步数")
    parser.add_argument("--batch-size", type=int, default=4, help="每步生成的图片数量")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam 学习率")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子（模型、噪声、裁剪）")
    parser.add_argument("--hidden-channels", type=int, default=32, help="生成器隐藏通道数")
    parser.add_argument(
        "--loss-scale",
        type=float,
        default=1e4,
        help="Gram 损失的显示/训练缩放系数",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="梯度范数裁剪阈值；<=0 表示不裁剪",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="输出权重路径；默认 models/{material}/{padding_mode}.pt",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="训练日志/曲线/过程图目录；默认 results/training/{material}_{padding_mode}",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="训练设备",
    )
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=0,
        help="额外保存过程图的步数间隔；0 表示只保存初始/中期/结束",
    )
    parser.add_argument(
        "--progress-seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="过程图使用的随机种子",
    )
    parser.add_argument("--log-every", type=int, default=25, help="打印日志的步数间隔")
    parser.add_argument(
        "--no-flips",
        action="store_true",
        help="关闭随机水平/垂直翻转（有方向性的材质建议关闭）",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    """分块读取文件并计算 SHA-256 摘要，供训练记录核对文件内容。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_relative(path: Path) -> str:
    """记录路径时尽量使用仓库相对路径，便于其他机器复现。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _jsonable(value: Any) -> Any:
    """递归转换路径和容器，使训练配置能够写入 JSON。"""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _save_json(path: Path, data: Any) -> None:
    """将训练配置或统计数据按可读的缩进格式写入 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _snapshot_steps(steps: int, snapshot_every: int) -> list[int]:
    """合并固定时间点与定期间隔，返回去重、排序后的快照步数。"""
    points = {0, steps // 2, steps}
    if snapshot_every > 0:
        points.update(range(0, steps + 1, snapshot_every))
    return sorted(points)


def _render_snapshot(
    model: TextureGenerator,
    *,
    seeds: list[int],
    path: Path,
    title: str,
    device: torch.device,
) -> None:
    """在指定训练步用固定输入生成预览，便于比较模型随训练发生的变化。"""
    was_training = model.training
    model.eval()
    images = []
    try:
        with torch.inference_mode():
            for seed in seeds:
                noises = sample_noise(1, model.config, seed=seed, device=device)
                images.append(tensor_to_pil(model(noises)[0]))
    finally:
        model.train(was_training)

    save_image_grid(
        images,
        path,
        labels=[f"seed {seed}" for seed in seeds],
        columns=len(images),
        scale=2,
        title=title,
    )


def _plot_loss(history: list[dict[str, float]], path: Path, title: str) -> None:
    """根据逐步记录绘制损失变化曲线并保存成图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[提示] matplotlib 不可用，跳过损失曲线：{exc}")
        return

    steps = [int(item["step"]) for item in history]
    losses = [float(item["loss"]) for item in history]
    if not losses:
        return

    # 简单的移动平均，便于看清趋势
    window = max(1, min(25, len(losses) // 10 or 1))
    moving = []
    running = 0.0
    for index, value in enumerate(losses):
        running += value
        if index >= window:
            running -= losses[index - window]
        moving.append(running / min(index + 1, window))

    figure, axis = plt.subplots(figsize=(8.6, 4.8), dpi=160)
    axis.plot(steps, losses, color="#9aa6b2", linewidth=1.0, label="per-step loss")
    axis.plot(steps, moving, color="#1565c0", linewidth=2.2, label=f"moving avg ({window})")
    axis.set_yscale("log")
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("Gram texture loss (log scale)")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    """用参考图随机裁块和多尺度噪声训练独立版生成器，记录损失、快照与最终权重。"""
    args = parse_args()

    if args.steps < 1:
        raise ValueError("--steps 必须 >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size 必须 >= 1")
    if not args.reference.exists():
        raise FileNotFoundError(f"参考图片不存在：{args.reference}")

    device = resolve_device(args.device)
    weights_path = (
        args.weights
        if args.weights is not None
        else PROJECT_ROOT / "models" / args.material / f"{args.padding_mode}.pt"
    )
    run_dir = (
        args.run_dir
        if args.run_dir is not None
        else PROJECT_ROOT / "results" / "training" / f"{args.material}_{args.padding_mode}"
    )
    weights_path = weights_path.expanduser().resolve()
    run_dir = run_dir.expanduser().resolve()
    reference_path = args.reference.expanduser().resolve()

    run_dir.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    config = GeneratorConfig(
        noise_channels=DEFAULT_NOISE_CHANNELS,
        base_size=16,
        hidden_channels=args.hidden_channels,
        padding_mode=args.padding_mode,
        output_size=128,
    )

    # 模型初始化与训练噪声都来自这个 RNG。
    # 两种 padding_mode 使用同一个 seed 时，网络结构相同、初始化和噪声序列相同。
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = TextureGenerator(config).to(device)
    sampler = TextureCropSampler(
        reference_path,
        crop_size=config.output_size,
        seed=args.seed + 17,
        allow_flips=not args.no_flips,
    )
    loss_fn = GramTextureLoss(
        layer_weights=DEFAULT_LAYER_WEIGHTS,
        loss_scale=args.loss_scale,
        layer_indices=DEFAULT_LAYER_INDICES,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr * 0.1
    )

    snapshot_steps = _snapshot_steps(args.steps, args.snapshot_every)
    reference_hash = _sha256(reference_path)
    created_at = datetime.now().isoformat(timespec="seconds")

    training_meta = {
        "material": args.material,
        "padding_mode": args.padding_mode,
        "reference": _repo_relative(reference_path),
        "weights_output": _repo_relative(weights_path),
        "run_dir": _repo_relative(run_dir),
        "reference_sha256": reference_hash,
        "reference_size": [sampler.image.shape[1], sampler.image.shape[0]],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "hidden_channels": args.hidden_channels,
        "loss_scale": args.loss_scale,
        "grad_clip": args.grad_clip,
        "allow_flips": not args.no_flips,
        "snapshot_steps": snapshot_steps,
        "progress_seeds": list(args.progress_seeds),
        "device": str(device),
        "created_at": created_at,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "generator_config": config.to_dict(),
    }
    _save_json(run_dir / "training_config.json", training_meta)

    print("=" * 72)
    print(f"材质           : {args.material}")
    print(f"填充方式       : {config.padding_mode}")
    print(f"参考图         : {reference_path}")
    print(f"设备           : {device}")
    print(f"训练步数       : {args.steps}   batch_size={args.batch_size}   lr={args.lr}")
    print(f"可训练参数     : {training_meta['parameter_count']:,}")
    print(f"权重输出       : {weights_path}")
    print(f"训练记录目录   : {run_dir}")
    print("=" * 72)

    # step 0：记录训练前的输出
    if 0 in snapshot_steps:
        _render_snapshot(
            model,
            seeds=list(args.progress_seeds),
            path=run_dir / "progress_step_000000.png",
            title=f"{args.material} | {config.padding_mode} | step 0/{args.steps} (untrained)",
            device=device,
        )

    history: list[dict[str, float]] = []
    started = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        target = sampler.sample_tensor().unsqueeze(0).to(device)
        noises = sample_noise(args.batch_size, config, device=device)

        generated = model(noises)
        loss = loss_fn(generated, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        history.append(
            {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": time.time() - started,
            }
        )

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - started
            print(
                f"[step {step:5d}/{args.steps}] "
                f"loss={float(loss.detach().cpu()):.6g} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} "
                f"elapsed={elapsed:.1f}s"
            )

        if step in snapshot_steps:
            _render_snapshot(
                model,
                seeds=list(args.progress_seeds),
                path=run_dir / f"progress_step_{step:06d}.png",
                title=f"{args.material} | {config.padding_mode} | step {step}/{args.steps}",
                device=device,
            )
            _save_json(run_dir / "history.json", history)

    # 保存损失曲线和最终权重
    _save_json(run_dir / "history.json", history)
    _plot_loss(
        history,
        run_dir / "loss_curve.png",
        title=f"Texture generator training | {args.material} | padding={config.padding_mode}",
    )

    final_loss = history[-1]["loss"] if history else float("nan")
    checkpoint = {
        "format_version": 1,
        "material": args.material,
        "padding_mode": config.padding_mode,
        "generator_config": config.to_dict(),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "final_loss": final_loss,
            "loss_scale": args.loss_scale,
            "reference": _repo_relative(reference_path),
            "reference_sha256": reference_hash,
            "created_at": created_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": time.time() - started,
            "device": str(device),
            "parameter_count": training_meta["parameter_count"],
            "allow_flips": not args.no_flips,
        },
    }
    temporary_weights = weights_path.with_suffix(weights_path.suffix + ".tmp")
    torch.save(checkpoint, temporary_weights)
    temporary_weights.replace(weights_path)
    _save_json(
        run_dir / "training_result.json",
        {
            "weights": _repo_relative(weights_path),
            "final_loss": final_loss,
            "elapsed_seconds": checkpoint["training"]["elapsed_seconds"],
            "snapshots": [
                _repo_relative(run_dir / f"progress_step_{step:06d}.png")
                for step in snapshot_steps
            ],
            "loss_curve": _repo_relative(run_dir / "loss_curve.png"),
        },
    )

    print("-" * 72)
    print(f"训练完成，最终 loss={final_loss:.6g}")
    print(f"权重已保存：{weights_path}")
    print(f"损失曲线  ：{run_dir / 'loss_curve.png'}")
    print(f"过程图    ：{', '.join(f'progress_step_{step:06d}.png' for step in snapshot_steps)}")


if __name__ == "__main__":
    main()

"""从评估 CSV 与训练日志生成报告用图。"""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import ROOT

plt.rcParams.update({"font.family": ["Microsoft YaHei" if sys.platform == "win32" else "sans-serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False})
colors = ["#a4482e", "#14674c"]
labels = ["普通零填充", "循环填充"]
meta = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
with (ROOT / "metrics.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
for i, mode in enumerate(("zeros", "circular")):
    log = np.genfromtxt(ROOT / "training" / f"{mode}.csv", delimiter=",", names=True)
    steps = np.atleast_1d(log["step"])
    loss = np.atleast_1d(log["loss"])
    if len(steps) != meta["settings"]["steps"]:
        raise ValueError("训练记录和权重步数不匹配")
    w = min(len(steps), 30)
    smoothed = np.convolve(loss, np.ones(w) / w, "valid")
    ax.loglog(steps, loss, color=colors[i], alpha=.2, linewidth=.6)
    ax.loglog(steps[w-1:], smoothed, color=colors[i], label=labels[i])
    print(mode, "first", loss[0], "last 100 mean", loss[-100:].mean())
ax.legend(frameon=False)
ax.set(xlabel="参数更新步数（对数坐标）", ylabel="总损失（对数坐标）")
ax.grid(alpha=.25)
fig.savefig(ROOT / "loss.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
for i, mode in enumerate(("zeros", "circular")):
    values = [float(r["deviation"]) for r in rows if r["mode"] == mode]
    seeds = meta["seeds"]
    ax.plot(seeds, values, marker="o", markersize=4, color=colors[i], label=labels[i])
ax.axvline(meta["least_improved"], color="#555555", linestyle=":", linewidth=1)
ax.set(xlabel="推理种子", ylabel="接缝偏差", xticks=seeds[::4], ylim=(0, None))
ax.grid(axis="y", alpha=.25)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.18))
fig.savefig(ROOT / "paired.png", dpi=180)
plt.close(fig)

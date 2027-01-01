"""One local training worker per server, with resumable result URLs."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import traceback
import uuid

import numpy as np
from PIL import Image

from . import config
from .expansion import decode, expand, layout
from .expansion_validation import evaluate, split_center
from .lattice import lattice
from .structure import continue_structure


class Busy(Exception):
    pass


class Cancelled(Exception):
    pass


class ExpansionJobs:
    def __init__(self, root: Path, demo=False):
        """设置任务保存目录和演示选项，初始化单任务互斥锁及取消信号。"""
        self.root = root
        self.demo = demo
        self.lock = threading.Lock()
        self.active = None
        self.stop = threading.Event()

    def folder(self, job):
        """将演示名称或校验后的任务编号解析为本地结果目录。"""
        if job == "demo" and self.demo:
            return config.DATA_DIR / "expansion_demo"
        if job == "validation-demo" and self.demo:
            return config.DATA_DIR / "validation_demo"
        if not re.fullmatch("[0-9a-f]{32}", job):
            raise ValueError("无效的扩图任务编号。")
        return self.root / job

    def original_path(self, job):
        """定位任务原图，让验证演示与普通演示共用同一份源文件。"""
        return self.folder("demo" if job == "validation-demo" else job) / "original.png"

    def submit(self, raw, direction, scale, seed, *, validate=False, mode="texture", pixel=False):
        """验证上传和参数，准备可见样本并保存原图，在后台启动唯一的扩充任务。"""
        if mode not in ("texture", "structure", "auto", "pretrained") or type(pixel) is not bool:
            raise ValueError("扩图方式或像素风设置无效。")
        if type(seed) is not int or not 0 <= seed <= config.SEED_MAX:
            raise ValueError("随机种子必须是 0 到 4294967295 的整数。")
        with self.lock:
            if self.active:
                raise Busy("已有一个扩图任务正在运行，请稍后再试。")
            photo = decode(raw)
            if validate:
                if direction != "all" or scale != 2:
                    raise ValueError("自我验证固定使用中心区域向四周还原，请使用四周和 2 倍。")
                pixels, plan = split_center(photo)
            else:
                pixels = photo
                plan = layout((photo.shape[1], photo.shape[0]), direction, scale)
            h, w = pixels.shape[:2]
            job = uuid.uuid4().hex
            folder = self.folder(job)
            folder.mkdir(parents=True)
            Image.fromarray(photo).save(folder / "original.png", compress_level=1)
            self.active = dict(id=job, stage="prepare", fraction=0, loss=[], seed=seed,
                               scale=scale, direction=direction, size=[w, h], plan=asdict(plan),
                               validation=validate, mode=mode, pixel=pixel)
            self.stop.clear()
            try:
                threading.Thread(target=self._run, args=(pixels, plan), daemon=True).start()
            except Exception:
                self.active = None
                raise
            return self.active.copy()

    def status(self, job):
        """优先读取正在运行的任务快照，已结束的任务则从磁盘恢复状态。"""
        path = self.folder(job) / "status.json"
        with self.lock:
            if self.active and self.active["id"] == job:
                return self.active.copy()
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        raise ValueError("找不到该扩图任务，可能已清理或服务已重启。")

    def cancel(self, job):
        """仅对编号匹配的活动任务设置取消信号，由工作线程在更新进度时响应。"""
        with self.lock:
            if self.active and job == self.active["id"]:
                self.stop.set()
                return
        raise ValueError("此任务已结束。")

    def _run(self, pixels, plan):
        """尝试所选扩充策略，校验已知像素，按需评估外围，保存结果和最终状态并释放任务。"""
        start = time.monotonic()
        folder = self.folder(self.active["id"])

        def update(stage, fraction, **values):
            """在锁内检查取消信号，再同步更新任务阶段、进度和附加指标。"""
            with self.lock:
                if self.stop.is_set():
                    raise Cancelled()
                self.active.update(stage=stage, fraction=round(fraction, 4), **values)

        def learned(strategy, begin):
            """按可见图像内容选择缓存或训练单图模型，然后用该模型引导纹理扩充。"""
            import torch
            from training.expand import STEPS, VERSION, TRANSFER_STEPS, TRANSFER_VERSION, learn

            transfer = strategy == "pretrained" or (strategy in ("tracks", "lanes") and prior is not None)
            diverse = strategy in ("compact", "pretrained", "tracks", "lanes")
            steps = TRANSFER_STEPS if diverse else STEPS
            version = TRANSFER_VERSION if transfer else VERSION

            def training(history):
                """把训练步数换算成总任务进度，同时向页面提供损失历史的副本。"""
                update("train", begin + (.67-begin) * history[-1][0] / steps, loss=history.copy())

            def progress(stage, part):
                """将扩充和修复的局部进度换算到总进度，为自我验证预留评分时间。"""
                fraction = .24*part if stage == "extend" else .24 + .08*part
                update(stage, .67 + fraction * (.8 if self.active["validation"] else 1))

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            # 缓存只依赖模型版本和可见图像，换扩充种子无需重新训练。
            identity = f"{version}-{steps}-{fingerprint if transfer else 'scratch'}" if diverse else version
            key = hashlib.sha256(f"{identity}-{pixels.shape}".encode() + pixels.tobytes()).hexdigest()
            update("train", begin, device=device, steps=steps, model_version=version, strategy=strategy)
            options = {"prior": prior if transfer else None, "steps": steps} if diverse else {}
            net, history, cached = learn(pixels, key, self.root / "models" / f"{key}.pt", device, training,
                                         **options)
            update("extend", .67, cached=cached, loss=history, model=key,
                   training_seconds=round(time.monotonic() - start, 2))
            guide = None
            if strategy == "lanes":
                from .verges import verges
                guide, _ = verges(pixels, plan)
            return expand(pixels, plan, net, self.active["seed"], progress, guide=guide,
                          pixel=self.active["pixel"], multiscale=strategy == "multiscale", diverse=diverse,
                          tracks=selection["tracks"] if strategy == "tracks" else None)

        outcome = {"stage": "cancelled"}
        try:
            match = None
            prior = fingerprint = None
            strategy, begin = "texture", .03
            if self.active["mode"] in ("auto", "pretrained"):
                from training.expand import PRIOR, read_prior
                try:
                    prior, fingerprint = read_prior(PRIOR)
                except ValueError as error:
                    if self.active["mode"] == "pretrained":
                        outcome = dict(stage="failed", message=str(error))
                        return
                if self.active["mode"] == "pretrained":
                    strategy = "pretrained"
            if self.active["mode"] == "structure":
                update("detect", .01)
                match = continue_structure(pixels, plan) or lattice(pixels, plan, pixel=self.active["pixel"])
            elif self.active["mode"] == "auto":
                from .adaptive import select
                update("probe", .01)
                selection, match = select(pixels, plan, self.active["seed"], self.active["pixel"],
                                          lambda part: update("probe", .01 + .24*part), prior=prior)
                strategy, begin = selection["chosen"], .25
                update("extend", begin, selection=selection, strategy=strategy)
            if match is not None:
                result, metadata = match
                update("extend", .91, **metadata)
            elif strategy == "directional":
                from .directional import directional
                axis = selection["axis"]
                result = directional(pixels, plan, self.active["seed"], axis, pixel=self.active["pixel"],
                                     progress=lambda part: update("extend", begin + .66*part, axis=axis))
            else:
                result = learned(strategy, begin)
            if (self.active["mode"] in ("auto", "pretrained") and not self.active["pixel"]
                    and strategy not in ("periodic", "linear", "pattern", "skew", "wrap")):
                from .seam_refiner import refine
                result, details = refine(result, pixels, plan)
                if details:
                    update("restore", .925 if self.active["validation"] else .995, refinement=details)
            h, w = pixels.shape[:2]
            if not np.array_equal(result[plan.top:plan.top+h, plan.left:plan.left+w], pixels):
                raise RuntimeError("原图校验失败。")
            report = {}
            if self.active["validation"]:
                update("evaluate", .93)
                with Image.open(folder / "original.png") as original:
                    report["scores"] = evaluate(np.array(original), pixels, plan, result)
                update("evaluate", .99)
            Image.fromarray(result).save(folder / "map.png", compress_level=2)
            outcome = dict(stage="done", fraction=1, preserved=True, **report)
        except Cancelled:
            pass
        except Exception as exc:
            traceback.print_exc()
            message = "扩图失败，请查看本地控制台日志。"
            if isinstance(exc, ImportError):
                message = "缺少训练组件，请确认已安装项目依赖 PyTorch。"
            elif isinstance(exc, OSError):
                message = "本地文件读写失败，请检查磁盘空间和目录权限。"
            elif "out of memory" in str(exc).lower():
                message = "内存或显存不足，请关闭占用资源的应用，或改用较小的图片。"
            outcome = dict(stage="failed", message=message)
        finally:
            with self.lock:
                if self.stop.is_set() and outcome["stage"] == "done":
                    outcome = {"stage": "cancelled"}
                self.active.update(outcome)
                self.active["seconds"] = round(time.monotonic() - start, 2)
                try:
                    (folder / "status.json").write_text(json.dumps(self.active), encoding="utf-8")
                finally:
                    self.active = None

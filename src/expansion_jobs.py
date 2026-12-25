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
from .structure import continue_structure


class Busy(Exception):
    pass


class Cancelled(Exception):
    pass


class ExpansionJobs:
    def __init__(self, root: Path, demo=False):
        self.root = root
        self.demo = demo
        self.lock = threading.Lock()
        self.active = None
        self.stop = threading.Event()

    def folder(self, job):
        if job == "demo" and self.demo:
            return config.DATA_DIR / "expansion_demo"
        if job == "validation-demo" and self.demo:
            return config.DATA_DIR / "validation_demo"
        if not re.fullmatch("[0-9a-f]{32}", job):
            raise ValueError("无效的扩图任务编号。")
        return self.root / job

    def original_path(self, job):
        return self.folder("demo" if job == "validation-demo" else job) / "original.png"

    def submit(self, raw, direction, scale, seed, *, validate=False, mode="texture", pixel=False):
        if mode not in ("texture", "structure") or type(pixel) is not bool:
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
        path = self.folder(job) / "status.json"
        with self.lock:
            if self.active and self.active["id"] == job:
                return self.active.copy()
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        raise ValueError("找不到该扩图任务，可能已清理或服务已重启。")

    def cancel(self, job):
        with self.lock:
            if self.active and job == self.active["id"]:
                self.stop.set()
                return
        raise ValueError("此任务已结束。")

    def _run(self, pixels, plan):
        start = time.monotonic()
        folder = self.folder(self.active["id"])

        def update(stage, fraction, **values):
            with self.lock:
                if self.stop.is_set():
                    raise Cancelled()
                self.active.update(stage=stage, fraction=round(fraction, 4), **values)

        def learned():
            import torch
            from training.expand import STEPS, VERSION, learn

            def training(history):
                update("train", .03 + .64 * history[-1][0] / STEPS, loss=history.copy())

            def progress(stage, part):
                fraction = .24*part if stage == "extend" else .24 + .08*part
                update(stage, .67 + fraction * (.8 if self.active["validation"] else 1))

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            key = hashlib.sha256(f"{VERSION}-{pixels.shape}".encode() + pixels.tobytes()).hexdigest()
            update("train", .03, device=device, steps=STEPS, model_version=VERSION, strategy="texture")
            net, history, cached = learn(pixels, key, self.root / "models" / f"{key}.pt", device, training)
            update("extend", .67, cached=cached, loss=history, model=key,
                   training_seconds=round(time.monotonic() - start, 2))
            return expand(pixels, plan, net, self.active["seed"], progress, pixel=self.active["pixel"])

        outcome = {"stage": "cancelled"}
        try:
            match = None
            if self.active["mode"] == "structure":
                update("detect", .01)
                match = continue_structure(pixels, plan)
            if match is None:
                result = learned()
            else:
                result, metadata = match
                update("extend", .91, **metadata)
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

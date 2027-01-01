"""TextureTiles 网页服务。

不依赖 Streamlit 等第三方 Web 框架，使用 Python 标准库启动，便于在答辩电脑上
离线运行。原生纹理推理和单图扩充分别使用独立的权重和输出目录。
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import traceback
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from . import __version__, config
from .expansion import MAX_BYTES
from .expansion_jobs import Busy, ExpansionJobs
from .inference import generate_texture, model_status
from .seam_metrics import seam_metrics
from .texture_ops import export_name, rotate_half, save_png, tile_texture


WEB_DIR = config.PROJECT_ROOT / "web"
OUTPUT_DIR = config.OUTPUT_DIR
_save_lock = threading.Lock()
QUIET = False


def now_iso() -> str:
    """返回带本地时区、精确到秒的时间戳，供服务日志记录请求时间。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _material_payload() -> list[dict]:
    """整理各材质的参考图、说明和可用状态，供页面构建材质选项。"""
    payload = []
    for material in config.MATERIALS.values():
        reference_url = None
        status = material["status"]
        model = None
        if status == "ready":
            model = model_status(material["id"])
            if not model["available"] and material["id"] != "gravel":
                status = "unavailable"
            if material["reference"].is_file():
                reference_url = f"/media/reference/{material['reference'].name}"
        payload.append(
            {
                "id": material["id"],
                "name": material["name"],
                "english_name": material["english_name"],
                "status": status,
                "model": model,
                "reference_credit": material.get("credit"),
                "description": material["description"],
                "photo_tip": material["photo_tip"],
                "reference_url": reference_url,
            }
        )
    return payload


def config_payload() -> dict:
    """汇总前端启动所需的材质、填充模式、默认参数和模型状态。"""
    status = model_status(config.DEFAULT_MATERIAL)
    return {
        "materials": _material_payload(),
        "modes": list(config.MODES.values()),
        "defaults": {
            "material": config.DEFAULT_MATERIAL,
            "seed": config.DEFAULT_SEED,
            "mode": config.DEFAULT_MODE,
            "size": config.HD_SIZE if status["hd_available"] else config.IMAGE_SIZE,
        },
        "model": status,
        "image_size": config.IMAGE_SIZE,
        "tile_grid": config.TILE_GRID,
        "seed_range": [config.SEED_MIN, config.SEED_MAX],
        "reference_credit": config.MATERIALS[config.DEFAULT_MATERIAL]["credit"],
    }


def parse_generation_args(payload: dict) -> tuple[str, int, str, int]:
    """从请求中提取并校验材质、随机种子、填充方式和目标尺寸。"""
    material = payload.get("material", config.DEFAULT_MATERIAL)
    mode = payload.get("mode", config.DEFAULT_MODE)
    seed = payload.get("seed")
    if not isinstance(material, str) or material not in config.MATERIALS:
        raise ValueError("未知材质")
    if config.MATERIALS[material]["status"] != "ready":
        raise ValueError(f"材质 {config.MATERIALS[material]['name']} 当前版本尚未开放")
    if not isinstance(mode, str) or mode not in config.MODES:
        raise ValueError("未知填充模式")
    if isinstance(seed, str) and seed.strip().lstrip("-").isdigit():
        seed = int(seed)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("随机种子必须是整数")
    if not (config.SEED_MIN <= seed <= config.SEED_MAX):
        raise ValueError(f"随机种子必须在 {config.SEED_MIN} 到 {config.SEED_MAX} 之间")
    size = payload.get("size", config.IMAGE_SIZE)
    if size in (str(config.IMAGE_SIZE), str(config.HD_SIZE)):
        size = int(size)
    if type(size) is not int or size not in (config.IMAGE_SIZE, config.HD_SIZE):
        raise ValueError("输出尺寸仅支持 128 或 512")
    return material, seed, mode, size


def comparison(material, seed, mode, image, version):
    """参考组不随种子变动。仅在两版模型均可用时生成对照。"""
    other = "zeros" if mode == "circular" else "circular"
    with Image.open(config.MATERIALS[material]["processed"]) as source:
        reference = source.convert("RGB")
    images = {
        "crop": reference,
        mode: image,
        other: generate_texture(material, seed, other, allow_placeholder=False).image,
    }
    rows = []
    for key in ("crop", "zeros", "circular"):
        single = images[key]
        stem = f"{material}_crop" if key == "crop" else f"texture_{material}_{key}_seed{seed}"
        urls = {}
        for field, suffix, transform in (("single", "", lambda x: x), ("tile", "_tile3x3", tile_texture),
                                         ("shifted", "_shifted", rotate_half)):
            filename = f"{stem}{suffix}.png"
            if key != mode:
                with _save_lock:
                    save_png(transform(single), OUTPUT_DIR / filename)
            urls[field] = f"/outputs/{filename}?v={version}"
        rows.append({"mode": key, "metrics": seam_metrics(single), **urls})
    return rows


def generate_and_store(material: str, seed: int, mode: str, size: int = config.IMAGE_SIZE) -> dict:
    """生成单张贴图并保存展示用图像，返回页面所需的图片地址、参数与结果信息。"""
    result = generate_texture(material, seed, mode, size=size)
    image = result.image
    stem = Path(export_name(material, seed, mode, size)).stem
    version = result.fingerprint
    paths = {
        "single": OUTPUT_DIR / f"{stem}.png",
        "tile": OUTPUT_DIR / f"{stem}_tile3x3.png",
        "shifted": OUTPUT_DIR / f"{stem}_shifted.png",
        "shifted_tile": OUTPUT_DIR / f"{stem}_shifted_tile3x3.png",
    }
    shifted = rotate_half(image)
    tile = tile_texture(image, config.TILE_GRID, config.TILE_GRID)
    shifted_tile = tile_texture(shifted, config.TILE_GRID, config.TILE_GRID)
    with _save_lock:
        for name, preview in (("single", image), ("tile", tile), ("shifted", shifted),
                              ("shifted_tile", shifted_tile)):
            save_png(preview, paths[name], optimize=size == config.IMAGE_SIZE)
    suffix = f"?v={version}"
    return {
        "ok": True,
        "material": material,
        "material_name": config.MATERIALS[material]["name"],
        "seed": seed,
        "mode": mode,
        "mode_name": config.MODES[mode]["name"],
        "backend": result.backend,
        "is_model": result.is_model,
        # 保持三组实验的输入分辨率、统计口径和文件名不变。
        "comparison": comparison(material, seed, mode, image, version)
                      if result.is_model and size == config.IMAGE_SIZE else [],
        "model_label": result.model_label,
        "model_version": result.version,
        "generation_ms": result.generation_ms,
        "created_at": now_iso(),
        "size": list(image.size),
        "tile_grid": config.TILE_GRID,
        "single_url": f"/outputs/{paths['single'].name}{suffix}",
        "tile_url": f"/outputs/{paths['tile'].name}{suffix}",
        "shifted_url": f"/outputs/{paths['shifted'].name}{suffix}",
        "shifted_tile_url": f"/outputs/{paths['shifted_tile'].name}{suffix}",
        "export_url": f"/api/export?material={material}&seed={seed}&mode={mode}&size={size}",
        "export_name": paths["single"].name,
    }


class TextureHandler(BaseHTTPRequestHandler):
    server_version = f"TextureTiles/{__version__}"

    # ---------- basic helpers ----------
    def log_message(self, fmt: str, *args) -> None:
        """在非静默模式下输出带时间和客户端地址的请求日志。"""
        if not QUIET:
            print(f"[{now_iso()}] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        """将响应编码为 UTF-8 JSON，设置状态码、长度并禁止缓存。"""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, disposition: str | None = None) -> None:
        """读取本地文件并设置对应媒体类型，按需添加下载文件名，文件缺失时返回错误。"""
        if not path.is_file():
            self.send_json({"ok": False, "error": "文件不存在"}, HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            content_type = "text/javascript; charset=utf-8"
        elif path.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            content_type = "text/html; charset=utf-8"
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        """限制请求体大小并解析 UTF-8 JSON，确保顶层为对象。"""
        length = int(self.headers.get("Content-Length", "0") or "0")
        if not 0 <= length <= 1024 * 1024:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("请求体必须是 UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON 顶层必须是对象")
        return payload

    # ---------- routes ----------
    def do_GET(self) -> None:
        """按路径提供页面、配置、健康状态、静态资源和已保存的任务结果。"""
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path in {"/", "/index.html"}:
                self.send_file(WEB_DIR / "index.html")
            elif path == "/expand":
                self.send_file(WEB_DIR / "expand.html")
            elif match := re.fullmatch(r"/api/expand/(demo|validation-demo|[0-9a-f]{32})(?:/(original\.png|map\.png|export))?", path):
                job, item = match.groups()
                jobs = self.server.expansions
                state = jobs.status(job)
                if item is None:
                    self.send_json({"ok": True, **state})
                elif item == "original.png":
                    self.send_file(jobs.original_path(job))
                elif state["stage"] == "done":
                    name = f'ground_{state["direction"]}_{state["scale"]}x_{state["seed"]}.png'
                    if state.get("validation"):
                        name = f'ground_validation_{state["seed"]}.png'
                    flags = {"structure": "_structure", "auto": "_auto",
                             "pretrained": "_pretrained"}.get(state.get("mode"), "") + (
                        "_pixel" if state.get("pixel") else "")
                    name = name.removesuffix(".png") + flags + ".png"
                    self.send_file(jobs.folder(job) / "map.png",
                                   f'attachment; filename="{name}"' if item == "export" else None)
                else:
                    self.send_json({"ok": False, "error": "扩图尚未完成。"}, HTTPStatus.CONFLICT)
            elif path == "/favicon.ico":
                self.send_file(WEB_DIR / "favicon.svg")
            elif path == "/api/config":
                self.send_json({"ok": True, **config_payload()})
            elif path == "/api/health":
                self.send_json({"ok": True, "status": "ready", "model": model_status()})
            elif path == "/api/export":
                self.handle_export(parsed.query)
            elif path.startswith("/static/"):
                self.serve_under(WEB_DIR, path[len("/static/"):])
            elif path.startswith("/media/reference/"):
                self.serve_under(config.REFERENCE_DIR, path[len("/media/reference/"):])
            elif path.startswith("/media/processed/"):
                self.serve_under(config.PROCESSED_DIR, path[len("/media/processed/"):])
            elif path.startswith("/outputs/"):
                self.serve_under(OUTPUT_DIR, path[len("/outputs/"):])
            else:
                self.send_json({"ok": False, "error": "页面不存在"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except FileNotFoundError as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.send_json({"ok": False, "error": "服务器内部错误，请查看终端日志"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        """分发贴图生成和扩图请求，将参数错误、任务占用等异常转换为 HTTP 响应。"""
        parsed = urlsplit(self.path)
        try:
            if parsed.path == "/api/generate":
                payload = self.read_json()
                self.send_json(generate_and_store(*parse_generation_args(payload)))
            elif parsed.path.startswith("/api/expand"):
                self.handle_expand(parsed.path, parsed.query)
            else:
                self.send_json({"ok": False, "error": "接口不存在"}, HTTPStatus.NOT_FOUND)
        except Busy as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.CONFLICT)
        except ValueError as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except FileNotFoundError as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.send_json({"ok": False, "error": "服务器内部错误，请查看终端日志"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def handle_expand(self, path, query):
        """核对请求来源和二进制上传，解析扩图选项，提交新任务或取消指定任务。"""
        if self.headers.get_content_type() != "application/octet-stream":
            raise ValueError("请提交图片二进制数据。")
        if self.headers.get("Origin") not in (None, f'http://{self.headers.get("Host")}'):
            raise ValueError("只接受本站的扩图请求。")
        jobs = self.server.expansions
        if match := re.fullmatch(r"/api/expand/([0-9a-f]{32})/cancel", path):
            jobs.cancel(match.group(1))
            self.send_json({"ok": True})
            return
        if path != "/api/expand":
            raise ValueError("无效的扩图接口。")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("图片长度无效。") from exc
        if not 0 < length <= MAX_BYTES:
            raise ValueError("请选择 12 MB 以内的地面图片。")
        # Consume the bounded upload before returning query errors. Closing a
        # socket with unread input can reset it on Windows and hide the 400.
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("图片上传不完整。")
        params = parse_qs(query, keep_blank_values=True)
        try:
            scale = int(params.get("scale", ["2"])[0])
            seed = int(params.get("seed", [config.DEFAULT_SEED])[0])
        except ValueError as exc:
            raise ValueError("倍数和种子需为整数。") from exc
        validate = params.get("validate", ["0"])
        if validate not in (["0"], ["1"]):
            raise ValueError("validate 需为 0 或 1。")
        mode = params.get("mode", ["texture"])
        pixel = params.get("pixel", ["0"])
        if len(mode) != 1 or pixel not in (["0"], ["1"]):
            raise ValueError("mode 只能提供一次，pixel 需为 0 或 1。")
        state = jobs.submit(raw, params.get("direction", ["all"])[0], scale, seed,
                            validate=validate == ["1"], mode=mode[0], pixel=pixel == ["1"])
        self.send_json({"ok": True, **state}, HTTPStatus.ACCEPTED)

    def serve_under(self, root: Path, relative: str) -> None:
        """只允许读取 root 目录内的静态文件，阻止 ../ 路径穿越。"""
        root = root.resolve()
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("非法文件路径") from exc
        self.send_file(candidate)

    def handle_export(self, query: str) -> None:
        """按查询参数重新生成指定贴图，在写入锁内保存 PNG 并返回下载响应。"""
        params = parse_qs(query)
        payload = {
            "material": params.get("material", [config.DEFAULT_MATERIAL])[0],
            "mode": params.get("mode", [config.DEFAULT_MODE])[0],
            "seed": params.get("seed", [None])[0],
            "size": params.get("size", [config.IMAGE_SIZE])[0],
        }
        material, seed, mode, size = parse_generation_args(payload)
        result = generate_texture(material, seed, mode, size=size)
        filename = export_name(material, seed, mode, size)
        path = OUTPUT_DIR / filename
        with _save_lock:
            save_png(result.image, path, optimize=size == config.IMAGE_SIZE)
            self.send_file(path, disposition=f'attachment; filename="{filename}"')

    def do_HEAD(self) -> None:
        """返回不含正文的成功响应，供服务探测使用。"""
        self.send_response(HTTPStatus.OK)
        self.end_headers()


class TextureServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(host: str = config.SERVER_HOST, port: int = config.SERVER_PORT) -> TextureServer:
    """准备输出目录，创建多线程 HTTP 服务并绑定扩图任务管理器。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    server = TextureServer((host, port), TextureHandler)
    server.expansions = ExpansionJobs(config.RESULT_DIR / "expansions", demo=True)
    return server


def run(
    host: str = config.SERVER_HOST,
    port: int = config.SERVER_PORT,
    open_browser: bool = True,
) -> None:
    """启动请求循环，可选自动打开浏览器，在程序退出时关闭服务。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    server = create_server(host, port)
    url = f"http://{host}:{port}"
    print(f"TextureTiles 已启动: {url}", flush=True)
    print("按 Ctrl+C 停止服务。", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止 TextureTiles...", flush=True)
    finally:
        server.server_close()

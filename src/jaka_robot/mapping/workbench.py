#!/usr/bin/env python3
"""SLAM workbench, RGB-D collector and chassis proxy for Raspberry Pi."""

import argparse
import base64
from hashlib import sha256
import json
import multiprocessing
import os
import re
import secrets
import selectors
import shutil
import socket
import tempfile
import threading
import time
from collections import OrderedDict, deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Interface, IPv4Network
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, build_opener

from jaka_robot.mapping.agent_interlock import PROBE_PATH
from jaka_robot.mapping.chassis import WorkspaceControl, WorkspaceDriver
from jaka_robot.mapping.rgbd.session import MEDIA, Dataset, chassis_pose, read_status
from jaka_robot.mapping.workspace import MappingWorkspace
from jaka_robot.paths import MAPPING_UI, PROJECT_ROOT

CAMERA_SERIAL = os.getenv("JAKA_HEAD_CAM_SN", "SET_HEAD_CAMERA_SERIAL").strip()


def camera_ports():
    """Find the physical USB device and its video endpoints without opening them."""
    for usb in Path("/sys/bus/usb/devices").glob("*"):
        try:
            if (usb / "serial").read_text().strip() != CAMERA_SERIAL:
                continue
            bus, device = (int((usb / name).read_text()) for name in ("busnum", "devnum"))
        except (OSError, ValueError):
            continue
        ports = {f"/dev/bus/usb/{bus:03d}/{device:03d}"}
        for entry in Path("/sys/class/video4linux").glob("video*"):
            if usb.resolve() in entry.resolve().parents:
                ports.add(f"/dev/{entry.name}")
        return ports
    return set()


def check_camera_available():
    ports = camera_ports()
    if not ports:
        raise RuntimeError(f"树莓派未识别到头部相机 {CAMERA_SERIAL}")
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    if os.readlink(fd) in ports:
                        raise RuntimeError(f"头部相机正在被进程 {proc.name} 使用，请先关闭占用相机的程序")
                except FileNotFoundError:
                    continue
        except (PermissionError, FileNotFoundError):
            continue


def depth_preview(depth):
    import cv2
    import numpy as np

    indices = np.clip((4000.0 - depth.astype(np.float32)) * (255.0 / 3700.0), 0, 255).astype(np.uint8)
    preview = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)
    preview[depth == 0] = 0
    return preview


class PreviewFrames:
    """Keep each viewer's displayed exposure while its next preview is in transit."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.frames = deque(maxlen=5)
        self.views = OrderedDict()
        self.saved = deque(maxlen=16)

    def add(self, packet, view=None, displayed=None):
        key = secrets.token_hex(12)
        if view is None:
            self.frames.append((key, packet))  # Older preview clients have no acknowledgement.
        else:
            previous = self.views.pop(view, {})
            retained = {displayed: previous[displayed]} if displayed in previous else {}
            retained[key] = packet
            self.views[view] = retained
            if len(self.views) > 8:
                self.views.popitem(last=False)
        return key

    def save(self, key):
        import cv2

        for saved_key, row in self.saved:
            if key == saved_key:
                return row
        packet = next((p for k, p in self.frames if k == key), None)
        if packet is None:
            packet = next((frames[key] for frames in self.views.values() if key in frames), None)
        if packet is None:
            raise ValueError("未找到这张预览的原始 RGB-D 数据，请重新取景")
        metadata = {k: v for k, v in packet.items() if k not in ("color", "depth")}
        with tempfile.TemporaryDirectory(prefix=".photo-", dir=self.dataset.root) as folder:
            work = Path(folder)
            for name, image, options in (
                ("rgb.jpg", packet["color"], [cv2.IMWRITE_JPEG_QUALITY, 80]),
                ("depth.png", packet["depth"], [cv2.IMWRITE_PNG_COMPRESSION, 1]),
                ("preview.jpg", depth_preview(packet["depth"]), [cv2.IMWRITE_JPEG_QUALITY, 85]),
            ):
                if not cv2.imwrite(str(work / name), image, options):
                    raise OSError(f"无法写入 {name}")
            row = self.dataset.save(work, metadata, exposure_timestamp=packet["rgb_timestamp"])
        self.saved.append((key, row))
        return row


def capture_rgbd_packet(camera):
    acquired = camera.acquire_mapping_frames(min_timestamp=time.time() - .20, timeout_seconds=.8)
    packet = camera.decode_mapping_frames(acquired)
    packet["sdk_depth_scale_mm"] = float(acquired["frames"].get_depth_frame().get_depth_scale())
    return packet


def associate_rgbd_packet(packet, history, capture_mode, *, timeout=None):
    from jaka_robot.perception.timing import validate_timing
    from jaka_robot.scene_graph.protocol import HEAD_RGBD_PROFILE, INITIAL_EXTRINSIC, camera_pose

    packet = packet.copy()
    note = ""
    try:
        if packet["camera_serial"] != CAMERA_SERIAL or not packet["depth"].any():
            raise ValueError("相机或深度帧无效")
        options = {} if timeout is None else {"timeout": timeout}
        packet.update(history.associate(packet["rgb_timestamp"], packet["depth_timestamp"], **options))
        validate_timing(packet, contract_version=4)
        packet.update(schema="standalone-rgbd-v1", capture_mode=capture_mode,
                      calibration_profile_id=HEAD_RGBD_PROFILE, t_camera_to_body=INITIAL_EXTRINSIC,
                      pose_4x4=camera_pose(packet["chassis_xyz"], INITIAL_EXTRINSIC))
    except ValueError as exc:
        note = f"当前帧不能保存：{exc}"
    return packet, note


def preview_jpeg(packet, size=(640, 400), quality=80):
    import cv2

    color = cv2.resize(packet["color"], size, interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth_preview(packet["depth"]), size, interpolation=cv2.INTER_NEAREST)
    ok, jpg = cv2.imencode(".jpg", cv2.hconcat([color, depth]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("无法生成实时预览")
    return jpg.tobytes()


def preview_frame(camera, history, frames, view=None, displayed=None,
                  capture_mode="external_drive_photo"):
    packet, note = associate_rgbd_packet(capture_rgbd_packet(camera), history, capture_mode)
    key = frames.add(packet, view, displayed) if not note else ""
    return {"jpeg": preview_jpeg(packet), "key": key, "note": note, "timestamp": packet["rgb_timestamp"]}


def camera_worker(pipe, root, chassis_url):
    """Release idle hardware without discarding frames still displayed in browsers."""
    camera = history = None
    sensors = ExitStack()
    try:
        from jaka_robot.perception.camera import ColorDepthCamera, FrameUnavailable
        from jaka_robot.perception.timing import PoseHistory

        opener = build_opener(ProxyHandler({}))

        def measured_pose():
            xyz, stamp = chassis_pose(read_status(opener, chassis_url))
            return list(xyz), stamp, "robot_status_ts_interpolation"

        frames = PreviewFrames(Dataset(root))
        while True:
            if camera is not None and not pipe.poll(12):
                sensors.close()
                camera = history = None
            request = pipe.recv()
            if request is None:
                break
            try:
                op, key = request
                if op in ("preview", "sample"):
                    if camera is None:
                        check_camera_available()
                        with ExitStack() as opening:
                            device = ColorDepthCamera(serial=CAMERA_SERIAL, strict_serial=True)
                            opening.callback(device.close)
                            poses = PoseHistory(measured_pose)
                            poses.start()
                            opening.callback(poses.stop)
                            sensors = opening.pop_all()
                            camera, history = device, poses
                    if op == "sample":
                        result = preview_frame(camera, history, frames, capture_mode="mapping_workspace")
                        if not result["key"]:
                            raise ValueError(result["note"] or "当前帧缺少有效位姿")
                        frames.save(result["key"])
                    else:
                        view, displayed = key or (None, None)
                        result = preview_frame(camera, history, frames, view, displayed)
                elif op == "photo":
                    result = frames.save(key)
                else:
                    raise ValueError("未知采集操作")
            except (FrameUnavailable, ValueError, OSError, RuntimeError) as exc:
                result = {"error": str(exc)}
            pipe.send(result)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send({"error": str(exc)})
        except (EOFError, BrokenPipeError):
            pass
    finally:
        try:
            sensors.close()
        finally:
            pipe.close()


class Collector:
    def __init__(self, dataset, chassis_url, shared_pose_url=None):
        self.dataset, self.chassis_url = dataset, chassis_url
        self.shared_pose_url = shared_pose_url
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.process = self.pipe = None
        self.owner = None
        self.camera_dataset = dataset

    def claim_camera(self, owner, dataset):
        with self.lock:
            if self.owner is not None:
                raise RuntimeError("相机已被建图任务使用")
            self.close_camera()
            self.owner, self.camera_dataset = owner, dataset

    def release_camera(self, owner):
        with self.lock:
            if self.owner == owner:
                self.close_camera()
                self.owner, self.camera_dataset = None, self.dataset

    def close_camera(self):
        if self.pipe is not None:
            self.pipe.close()
        if self.process is not None:
            self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process.close()
        self.pipe = self.process = None

    def clear_records(self, revision):
        with self.lock:
            if self.owner is not None:
                raise ValueError("请先结束建图采集")
            rows, current, pending = self.dataset.clear_snapshot()
            if revision != current:
                raise ValueError("采集记录已变化，请查看最新组数后重新确认")
            # No earlier preview key or cached successful save may outlive a clear.
            self.close_camera()
            self.dataset.delete_confirmed_rows(rows, pending)
            return len(rows)

    def request(self, op, key=None, *, owner=None):
        with self.lock:
            if self.owner != owner:
                raise RuntimeError("相机已被建图任务使用")
            if self.process is None or not self.process.is_alive():
                self.close_camera()
                if op not in ("preview", "sample"):
                    raise ValueError("实时预览已结束，请重新取景")
                ctx = multiprocessing.get_context("spawn")
                self.pipe, child = ctx.Pipe()
                pose_url = (self.shared_pose_url if owner and self.shared_pose_url
                            else self.chassis_url)
                self.process = ctx.Process(target=camera_worker,
                    args=(child, self.camera_dataset.root, pose_url), daemon=True)
                self.process.start()
                child.close()
            try:
                self.pipe.send((op, key))
                if not self.pipe.poll(25):
                    raise TimeoutError("相机响应超时，请检查采集记录后再试")
                result = self.pipe.recv()
            except (EOFError, OSError) as exc:
                self.close_camera()
                raise RuntimeError(f"相机连接已中断：{exc}") from exc
            if "error" in result:
                raise RuntimeError(result["error"])
            return result


class Handler(BaseHTTPRequestHandler):
    timeout = 12

    def log_request(self, code="-", size="-"):
        quiet = {"/api/preview", "/api/mapping/state", "/api/mapping/chassis",
                 "/api/mapping/shared-pose", "/api/mapping/drive/command", "/api/mapping/camera/live",
                 "/api/mapping/telemetry"}
        if (self.path in quiet or self.path.startswith("/api/mapping/grid/")) and code == 200:
            return
        super().log_request(code, size)

    def send_data(self, data, mime, *, status=200, headers=None, embed_tour=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if getattr(self.server, "trusted_network", False):
            # Only the read-only batch tour is embedded by our own processing page.
            self.send_header("X-Frame-Options", "SAMEORIGIN" if embed_tour else "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'self'" if embed_tour else "frame-ancestors 'none'")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        # socket.sendall has one timeout for the entire write. Keep that timeout
        # for stalled clients, without limiting a whole point cloud to 12 seconds.
        buf = memoryview(data)
        try:
            for start in range(0, len(buf), 65536):
                self.wfile.write(buf[start:start + 65536])
        except (ConnectionError, TimeoutError):
            # Headers have already gone out. Never append a second HTTP reply.
            self.close_connection = True

    def send_cloud(self, data, mime):
        """Serve a single byte range, including resumptions of the same cloud."""
        size = len(data)
        tag = '"' + sha256(data).hexdigest() + '"'
        headers = {"Accept-Ranges": "bytes", "ETag": tag}
        if self.headers.get("If-Match", "*") not in ("*", tag):
            return self.send_data(b"", mime, status=412, headers=headers)
        requested = self.headers.get("Range", "")
        if not requested or self.headers.get("If-Range", tag) != tag:
            return self.send_data(data, mime, headers=headers)
        match = re.fullmatch(r"bytes=([0-9]{0,15})-([0-9]{0,15})", requested.strip())
        if match and any(match.groups()):
            first, last = match.groups()
            start = int(first) if first else max(0, size - int(last))
            end = min(int(last), size - 1) if first and last else size - 1
            if start <= end:
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                return self.send_data(memoryview(data)[start:end+1], mime, status=206, headers=headers)
        headers["Content-Range"] = f"bytes */{size}"
        return self.send_data(b"", mime, status=416, headers=headers)

    def send_json(self, data, *, status=200):
        self.send_data(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                       "application/json; charset=utf-8", status=status)

    def allow_request(self, path):
        host = self.headers.get("Host", "")
        lan = self.server.lan
        if lan is not None:
            expected_host = f"{lan.ip}:{self.server.server_port}"
            if host != expected_host or IPv4Address(self.client_address[0]) not in lan.network:
                self.send_json({"error": "请使用对应网络的工作台地址访问"}, status=403)
                return False
            origin = self.headers.get("Origin")
            if self.command == "POST" and origin is not None and origin != f"http://{expected_host}":
                self.send_json({"error": "请在建图工作台内操作"}, status=403)
                return False
            if path != "/" and path != "/mapping" and not path.startswith(("/mapping.", "/mapping-", "/api/mapping/")):
                self.send_json({"error": "此端口只提供建图工作台"}, status=404)
                return False
            if getattr(self.server, "trusted_network", False):
                # Access is explicitly granted to the configured ingress networks.
                # Control requests still require an exact origin and the collector token.
                if self.command == "POST" and origin is None:
                    self.send_json({"error": "请从工作台页面发起操作"}, status=403)
                    return False
                return True
            scheme, _, supplied = self.headers.get("Authorization", "").partition(" ")
            if scheme.lower() == "basic" and secrets.compare_digest(supplied.encode(), self.server.lan_auth):
                return True
            self.send_data(b"JAKA Mapping sign-in required", "text/plain; charset=utf-8", status=401,
                           headers={"WWW-Authenticate": 'Basic realm="JAKA Mapping", charset="UTF-8"'})
            return False
        host = host.split(":", 1)[0]
        if host in ("localhost", "127.0.0.1"):
            return True
        self.send_json({"error": "请通过本机或 SSH 转发访问"}, status=403)
        return False

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self.allow_request(path):
            return
        if path == "/" and not self.server.control_only and (self.server.lan is not None or self.server.server_port == 9002):
            self.send_data(b"", "text/plain", status=302, headers={"Location": "/mapping"})
            return
        if self.server.control_only and path not in (
            "/api/mapping/state", "/api/mapping/chassis", "/api/mapping/shared-pose",
        ):
            self.send_json({"error": "此端口用于底盘遥控"}, status=404)
            return
        session = self.server.collector
        dataset = session.dataset
        assets = {
            "/mapping": ("mapping.html", "text/html; charset=utf-8"),
            "/mapping.css": ("mapping.css", "text/css; charset=utf-8"),
            "/mapping-clearance.js": ("mapping-clearance.js", "application/javascript; charset=utf-8"),
            "/mapping-indoor.js": ("mapping-indoor.js", "application/javascript; charset=utf-8"),
            "/mapping-console.js": ("mapping-console.js", "application/javascript; charset=utf-8"),
            "/mapping-process.js": ("mapping-process.js", "application/javascript; charset=utf-8"),
            "/mapping-process.css": ("mapping-process.css", "text/css; charset=utf-8"),
            "/mapping-versions.js": ("mapping-versions.js", "application/javascript; charset=utf-8"),
            "/mapping-versions.css": ("mapping-versions.css", "text/css; charset=utf-8"),
            "/mapping.js": ("mapping.js", "application/javascript; charset=utf-8"),
            "/mapping-drive.js": ("mapping-drive.js", "application/javascript; charset=utf-8"),
            "/mapping-review.js": ("mapping-review.js", "application/javascript; charset=utf-8"),
            "/mapping-annotations.js": ("mapping-annotations.js", "application/javascript; charset=utf-8"),
            "/mapping-operations.js": ("mapping-operations.js", "application/javascript; charset=utf-8"),
            "/mapping-rgbd.js": ("mapping-rgbd.js", "application/javascript; charset=utf-8"),
        }
        if path in assets:
            file, mime = assets[path]
            data = (MAPPING_UI / file).read_bytes()
            # Compress static mapping assets only. Never compress session or control replies.
            headers = {"Vary": "Accept-Encoding"}
            if len(data) > 1024 and "gzip" in {s.strip() for s in self.headers.get("Accept-Encoding", "").split(",")}:
                import gzip
                data = gzip.compress(data, compresslevel=3, mtime=0)
                headers["Content-Encoding"] = "gzip"
            self.send_data(data, mime, headers=headers)
            return
        mapping = self.server.mapping
        if path.startswith("/api/mapping/life/"):
            from jaka_robot.mapping.lifemap.web import handle
            return handle(self, path.removeprefix("/api/mapping/life/"))
        if path == "/mapping-tour" or path.startswith("/api/mapping/tour/"):
            from jaka_robot.scene_graph.scenes import tour_resource
            try:
                if mapping is None:
                    raise FileNotFoundError
                data, mime = tour_resource(mapping, path)
            except OSError:
                self.send_json({"error": "当前地图暂无对应的漫游数据"}, status=404)
                return
            self.send_data(data, mime)
            return
        if path.startswith("/api/mapping/products/"):
            from jaka_robot.scene_graph.scenes import product
            try:
                data, mime = product(mapping, path.removeprefix("/api/mapping/products/"))
            except (ValueError, OSError, KeyError, IndexError, TypeError):
                self.send_json({"error":"地图结果不存在或尚未生成"}, status=404)
            else:
                if path.endswith("/cloud"):
                    self.send_cloud(data, mime)
                else:
                    self.send_data(data, mime)
            return
        if path.startswith("/api/mapping/indoor/"):
            from jaka_robot.retrieval.indoor_bridge import viewer
            try:
                data, mime = viewer.read(path[len("/api/mapping/indoor/"):])
            except FileNotFoundError:
                self.send_json({"error": "未找到指定的模型或照片"}, status=404)
            except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
                self.send_json({"error": "室内模型暂不可用，请检查 18147 服务或稍后刷新"}, status=503)
            else:
                if path.endswith("/cloud"):
                    self.send_cloud(data, mime)
                else:
                    self.send_data(data, mime)
            return
        if path == "/api/mapping/state":
            self.send_json({**mapping.state(), "token": session.token})
            return
        if path == "/api/mapping/archives":
            self.send_json({"batches": mapping.archives.list()})
            return
        if path == "/api/mapping/current.png":
            try:
                identity, geometry, image = self.server.navigation.snapshot()
                self.send_data(image, "image/png", headers={
                    "X-Mapping-Frame": json.dumps({**identity, **geometry}, ensure_ascii=True, allow_nan=False)})
            except (KeyError, TypeError, OSError, ValueError, RuntimeError, OverflowError) as exc:
                self.send_json({"error": str(exc)}, status=503)
            return
        if path == "/api/mapping/telemetry":
            self.send_json({"telemetry": self.server.telemetry.read(),
                            "map": self.server.navigation.current_summary()})
            return
        map_tool = re.fullmatch(r"/api/mapping/archive/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/(annotations|check|revised\.png|finished\.png|map\.zip)", path)
        if map_tool:
            batch, operation = map_tool.groups()
            try:
                if operation == "annotations":
                    self.send_json(self.server.annotations.state(batch))
                elif operation == "finished.png":
                    from jaka_robot.scene_graph.scenes import archive_display
                    self.send_data(archive_display(mapping,batch), "image/png")
                elif operation == "map.zip":
                    self.send_data(mapping.archives.package(batch), "application/zip",
                                   headers={"Content-Disposition": f'attachment; filename="{batch}-map.zip"'})
                elif operation == "check":
                    self.send_json(mapping.archives.check(batch))
                else:
                    self.send_data(mapping.archives.image_bytes(batch), "image/png",
                                   headers={"Content-Disposition": f'attachment; filename="{batch}-review.png"'})
            except (ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=404)
            return
        archive = re.fullmatch(r"/api/mapping/archive/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})(/image\.png)?", path)
        if archive:
            try:
                if archive[2]:
                    self.send_data(mapping.archives.image_bytes(archive[1]), "image/png")
                else:
                    self.send_json(self.server.navigation.details(archive[1]))
            except (ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=404)
            return
        if path == "/api/mapping/chassis":
            self.send_json(self.server.control.status_snapshot())
            return
        if path in ("/api/mapping/shared-pose", "/api/mapping/catalog"):
            try:
                control = self.server.control
                if path.endswith("/shared-pose"):
                    data = {"status": "OK", "results": control.capture_status()}
                else:
                    data = control.catalog()
                self.send_json(data)
            except (OSError, RuntimeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, status=503)
            return
        if path == "/api/mapping/preview":
            image = mapping.preview()
            if image is None:
                self.send_json({"error": "尚未保存 RGB-D 图像"}, status=404)
            else:
                self.send_data(image, "image/jpeg")
            return
        if path == "/api/mapping/camera/live":
            if not self.authorized():
                return
            try:
                if not mapping.rgbd:
                    raise RuntimeError("本工作台尚未连接树莓派相机")
                self.send_data(mapping.rgbd.preview(), "image/jpeg")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (RuntimeError, OSError, ValueError) as exc:
                self.send_json({"error": str(exc)}, status=503)
            return
        video_file = re.fullmatch(r"/api/mapping/video/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/([0-9a-f]{12})/([a-z.]+)", path)
        if video_file:
            from jaka_robot.mapping.rgbd.proxy import CAMERA_FILES

            batch, clip, filename = video_file.groups()
            try:
                if filename not in CAMERA_FILES or not mapping.rgbd:
                    raise FileNotFoundError("没有此录像文件")
                with mapping.rgbd.file(batch, clip, filename) as source:
                    size = int(source.headers["Content-Length"])
                    self.send_response(200)
                    self.send_header("Content-Type", CAMERA_FILES[filename])
                    self.send_header("Content-Length", str(size))
                    self.send_header("Content-Disposition", f'attachment; filename="{batch}_{clip}_{filename}"')
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    shutil.copyfileobj(source, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (RuntimeError, ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=404)
            return
        grid = re.fullmatch(r"/api/mapping/grid/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/([0-9]{1,9})\.png", path)
        if grid:
            image = mapping.grid_preview(grid[1], int(grid[2]))
            if image is None:
                self.send_json({"error": "地图画面已经更新"}, status=404)
            else:
                self.send_data(image, "image/png")
            return
        download = re.fullmatch(r"/api/mapping/files/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/([a-z_.]+)", path)
        if download:
            file = mapping.file(*download.groups())
            if file is None or not file.is_file():
                self.send_json({"error": "没有此批次文件"}, status=404)
                return
            with file.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{file.name}"')
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
            return
        if path == "/":
            self.send_data((MAPPING_UI / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            busy = session.lock.locked()
            with session.lock:
                records, revision, pending = dataset.clear_snapshot()
            rows = [] if pending else records
            self.send_json({"camera_serial": CAMERA_SERIAL, "camera_connected": bool(camera_ports()),
                            "busy": busy, "mode": "external_drive_photo", "clear_revision": revision,
                            "clear_pending": pending, "clear_count": len(records),
                            "token": session.token, "count": len(rows),
                            "frames": [{key: row[key] for key in ("frame_id", "timestamp")}
                                       for row in reversed(rows)]})
            return
        if path == "/metadata.jsonl" and self.send_image(dataset.metadata, "application/x-ndjson; charset=utf-8"):
            return
        if path == "/api/preview":
            if not self.authorized():
                return
            view = self.headers.get("X-Preview-View")
            displayed = self.headers.get("X-Displayed-Frame") or None
            if ((view is not None and not re.fullmatch(r"[0-9a-f]{32}", view))
                    or (displayed is not None and not re.fullmatch(r"[0-9a-f]{24}", displayed))):
                self.send_json({"error": "预览标识无效"}, status=400)
                return
            try:
                preview = session.request("preview", (view, displayed))
            except (OSError, RuntimeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, status=503)
                return
            self.send_data(preview["jpeg"], "image/jpeg", headers={
                "X-Frame-Key": preview["key"], "X-Frame-Note": quote(preview["note"]),
                "X-Frame-Time": str(preview["timestamp"])})
            return
        frame = re.fullmatch(r"/frame/([0-9]{8})/(rgb|depth|preview|details)", path)
        if frame:
            number, key = frame.groups()
            row = next((item for item in dataset.rows() if item["frame_id"] == int(number)), None)
            if row is not None and key == "details":
                sample = dataset.evidence_for(row)
                self.send_json({**sample, **row, "captured_at": sample.get("rgb_timestamp", sample.get("timestamp", row["timestamp"]))})
                return
            if row is not None and self.send_image(dataset.frame_path(row, key), MEDIA[key][2]):
                return
        self.send_json({"error": "没有这条记录"}, status=404)

    def send_image(self, path, mime):
        if path is None:
            return False
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return False
        self.send_data(data, mime)
        return True

    def authorized(self):
        if secrets.compare_digest(self.headers.get("X-Collector-Token", ""), self.server.collector.token):
            return True
        self.send_json({"error": "请刷新采集页面"}, status=403)
        return False

    def read_settings(self, limit=16384):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= limit:
            raise ValueError("缺少有效操作参数")
        settings = json.loads(self.rfile.read(size))
        if not isinstance(settings, dict):
            raise ValueError("操作参数必须为 JSON 对象")
        return settings

    def do_POST(self):
        if not self.allow_request(urlsplit(self.path).path):
            return
        if self.path in ("/api/mapping/drive/start", "/api/mapping/drive/command", "/api/mapping/drive/stop"):
            if not self.authorized():
                return
            control = self.server.control
            try:
                if self.path.endswith("/start"):
                    settings = self.read_settings() if self.headers.get("Content-Length", "0") != "0" else {}
                    mode = settings.get("mode", "mapping")
                    profile = (mode, settings.get("limits")) if mode == "custom" else (mode,)
                    navigation = self.server.navigation
                    if navigation is not None:
                        with navigation.lock:
                            if navigation.goal is not None:
                                navigation.require_idle()
                            result = control.start(*profile)
                    else:
                        result = control.start(*profile)
                    self.send_json(result, status=201)
                else:
                    settings = self.read_settings()
                    self.send_json(control.command(settings.get("token"), settings,
                                                   stop=self.path.endswith("/stop")))
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.server.control_only:
            self.send_json({"error": "此端口用于底盘遥控"}, status=404)
            return
        if self.path.startswith("/api/mapping/life/"):
            from jaka_robot.mapping.lifemap.web import handle
            return handle(self, self.path.removeprefix("/api/mapping/life/"), post=True)
        rescan = re.fullmatch(r"/api/mapping/sahi/(start|status|stop)", self.path)
        if rescan:
            if not self.authorized():
                return
            from jaka_robot.retrieval.client import search
            try:
                result = search.request(self.server.mapping, rescan[1], self.read_settings(1024))
            except (OSError, KeyError, IndexError, TypeError, OverflowError, json.JSONDecodeError):
                self.send_json({"error": "切片检索暂不可用，请检查 GPU 服务及网络后重试"}, status=503)
            except ValueError as exc:
                self.send_json({"error": str(exc)}, status=409)
            else:
                self.send_json(result)
            return
        if self.path == "/api/mapping/chassis/soft-stop":
            if not self.authorized():
                return
            try:
                self.send_json(self.server.navigation.soft_stop(self.read_settings().get("active")))
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.path in ("/api/mapping/catalog/switch", "/api/mapping/catalog/copy"):
            if not self.authorized():
                return
            try:
                navigation = self.server.navigation
                result = (navigation.switch_existing(self.read_settings()) if self.path.endswith("/switch")
                          else navigation.copy_current())
                self.send_json(result)
            except (KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        merge = re.fullmatch(r"/api/mapping/archive/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/merge", self.path)
        if merge or self.path == "/api/mapping/catalog/import":
            if not self.authorized():
                return
            from jaka_robot.mapping.raster import import_png, merge_maps

            try:
                data = self.read_settings() if merge else self.read_settings(13 * 1024**2)
                with self.server.navigation.lock:
                    self.server.navigation._sealed_only()
                    archive = self.server.mapping.archives
                    result = merge_maps(archive, merge[1], data) if merge else import_png(archive, data)
                self.send_json(result, status=201)
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        annotation = re.fullmatch(r"/api/mapping/archive/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/annotations", self.path)
        if annotation:
            if not self.authorized():
                return
            try:
                batch, settings = annotation[1], self.read_settings()
                navigation, editor = self.server.navigation, self.server.annotations
                with navigation.lock:
                    if settings.get("operation") in ("publish", "unpublish"):
                        def write_native(entry, *, remove):
                            return navigation.publish_annotation(batch, entry, remove=remove)

                        result = editor.sync(batch, settings, write_native)
                    else:
                        result = editor.change(batch, settings)
                self.send_json(result)
            except (ValueError, OSError, RuntimeError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.path in ("/api/mapping/video/start", "/api/mapping/video/stop"):
            if not self.authorized():
                return
            try:
                mapping = self.server.mapping
                result = mapping.start_video() if self.path.endswith("/start") else mapping.stop_video()
                self.send_json({"recording": result})
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        archive = re.fullmatch(r"/api/mapping/archive/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/(edit|activate|localize|navigate|cancel|rename|duplicate)",
                               self.path)
        if archive:
            if not self.authorized():
                return
            navigation = self.server.navigation
            batch, operation = archive.groups()
            try:
                with navigation.lock:
                    settings = self.read_settings()
                    if operation in ("rename", "duplicate"):
                        result = navigation.details(self.server.mapping.archives.library(batch, operation, settings))
                    elif operation == "edit":
                        if navigation.goal and navigation.goal["batch"] == batch:
                            navigation.require_idle()
                        self.server.mapping.archives.edit(batch, settings)
                        result = navigation.details(batch)
                    else:
                        result = getattr(navigation, operation)(batch, settings)
                self.send_json(result)
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        boxfusion = re.fullmatch(r"/api/mapping/boxfusion/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})", self.path)
        if boxfusion:
            if not self.authorized():
                return
            try:
                self.send_json(self.server.mapping.submit_boxfusion(boxfusion[1]), status=202)
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.path == "/api/mapping/mark":
            if not self.authorized():
                return
            try:
                self.send_json(self.server.mapping.mark(self.read_settings()))
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.path in ("/api/mapping/start", "/api/mapping/photo", "/api/mapping/stop", "/api/mapping/checkpoint"):
            if not self.authorized():
                return
            mapping = self.server.mapping
            try:
                if self.path.endswith("/start"):
                    with self.server.navigation.lock:
                        self.send_json(mapping.start(self.read_settings()), status=201)
                elif self.path.endswith("/photo"):
                    mapping.request_photo()
                    self.send_json({"accepted": True}, status=202)
                elif self.path.endswith("/checkpoint"):
                    self.send_json(mapping.checkpoint(), status=201)
                else:
                    self.send_json(mapping.stop())
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
            return
        if self.path == "/api/records/clear":
            if not self.authorized():
                return
            revision = self.headers.get("X-Confirmed-Revision", "")
            if not re.fullmatch(r"[a-f0-9]{64}", revision):
                self.send_json({"error": "请确认要清空的采集记录"}, status=400)
                return
            try:
                count = self.server.collector.clear_records(revision)
            except (ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, status=409)
                return
            self.send_json({"deleted": count})
            return
        photo = re.fullmatch(r"/api/photo/([0-9a-f]{24})", self.path)
        if not photo:
            self.send_json({"error": "没有这个接口"}, status=404)
            return
        if not self.authorized():
            return
        try:
            row = self.server.collector.request("photo", photo[1])
        except (OSError, RuntimeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, status=409)
            return
        self.send_json(row, status=201)


class TailnetServer(ThreadingHTTPServer):
    """Only accept traffic delivered by the Pi's Tailscale interface."""

    def server_bind(self):
        # WLAN can also be in 100.64.0.0/10. A prefix check alone is insufficient.
        self.ifindex = socket.if_nametoindex("tailscale0")
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"tailscale0\0")
        super().server_bind()


def serve_workbench(interfaces, port, shared):
    """Both network listeners use one controller, one collector and one map."""
    servers = {}
    retry_at = {}
    try:
        with selectors.DefaultSelector() as ready:
            while True:
                now = time.monotonic()
                for server_type, interface in interfaces:
                    server = servers.get(interface)
                    if server is not None and server_type is TailnetServer:
                        try:
                            same_device = server.ifindex == socket.if_nametoindex("tailscale0")
                        except OSError:
                            same_device = False
                        if not same_device:
                            ready.unregister(server)
                            server.server_close()
                            del servers[interface]
                    if interface in servers or now < retry_at.get(interface, 0):
                        continue
                    try:
                        server = server_type((str(interface.ip), port), Handler)
                    except OSError as exc:
                        # The wired LAN and Tailscale may come up in either order on boot.
                        print(f"等待工作台入口 {interface.ip}:{port} ({exc})", flush=True)
                        retry_at[interface] = now + 5
                        continue
                    servers[interface] = server
                    for attr, value in shared.items():
                        setattr(server, attr, value)
                    server.lan = interface
                    server.timeout = 0
                    ready.register(server, selectors.EVENT_READ)
                    print(f"建图工作台 http://{interface.ip}:{port}/mapping", flush=True)
                if not servers:
                    raise RuntimeError("所有建图工作台入口均不可用")
                for key, _ in ready.select(timeout=2):
                    key.fileobj.handle_request()
    finally:
        for server in servers.values():
            server.server_close()


class ControlRelayHandler(Handler):
    """Keep the workbench's trusted loopback relay connections open."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--lan-bind", type=IPv4Interface, help="机器人局域网的 IPv4 地址和掩码，例如 192.168.10.42/24")
    parser.add_argument("--tailscale-bind", type=IPv4Address, help="同时在树莓派 tailscale0 的指定 IPv4 地址提供建图工作台")
    access = parser.add_mutually_exclusive_group()
    access.add_argument("--lan-auth-file", type=Path, help="局域网账号密码文件，使用一行 username:password")
    access.add_argument("--trusted-network", action="store_true",
                        help="允许受信任的机器人局域网和已绑定的 Tailscale 客户端免登录访问工作台")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "mapping_data" / "received_frames")
    parser.add_argument("--chassis-status-url", default="http://192.168.10.10:9001/api/robot_status")
    parser.add_argument("--chassis-tcp-port", type=int, help="使用同一主机的底盘原生 TCP 端口进行遥控")
    parser.add_argument("--drive-proxy-port", type=int, help="通过本机转发访问树莓派遥控服务的端口")
    parser.add_argument("--camera-proxy-port", type=int, help="通过本机转发访问树莓派 RGB-D 相机的端口")
    parser.add_argument("--control-only", action="store_true", help="只提供遥控、底盘状态及位姿接口")
    parser.add_argument("--slam-url", default="ws://192.168.10.10:9090/")
    parser.add_argument("--mapping-data", type=Path, help="建图批次目录，默认为采集目录旁的 mapping_batches")
    parser.add_argument("--boxfusion-profile", type=Path, help="封存后自动提交 BoxFusion 的服务器配置")
    parser.add_argument("--agent-port", type=int, default=8080, help="核对本机 Agent 任务状态的端口")
    parser.add_argument("--agent-probe-url", help="通过 SSH 转发的树莓派 Agent 占用检查地址")
    args = parser.parse_args()
    lan = args.lan_bind
    if args.tailscale_bind is not None:
        if lan is None or not hasattr(socket, "SO_BINDTODEVICE"):
            parser.error("--tailscale-bind 需在支持网卡绑定的 Linux 上与 --lan-bind 一起使用")
        if args.tailscale_bind not in IPv4Network("100.64.0.0/10") or args.tailscale_bind == lan.ip:
            parser.error("请使用树莓派独立的 Tailscale IPv4 地址")
        tailnet = IPv4Interface(f"{args.tailscale_bind}/10")
    lan_auth = None
    if lan is not None:
        if args.control_only or not lan.ip.is_private or lan.ip.is_loopback or lan.ip.is_link_local:
            parser.error("请提供树莓派在机器人局域网内的私有 IPv4 地址")
        if args.trusted_network:
            private_lans = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
            if lan.network.prefixlen < 24 or not any(lan.ip in IPv4Network(net) for net in private_lans):
                parser.error("免登录只适用于限定的机器人私有网段，掩码长度至少为 24")
        elif not args.lan_auth_file:
            parser.error("请指定 --lan-auth-file 或显式选择 --trusted-network")
    elif args.lan_auth_file or args.trusted_network:
        parser.error("网络访问选项需与 --lan-bind 一起使用")
    if args.lan_auth_file:
        try:
            login = args.lan_auth_file.read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            parser.error("无法读取局域网账号密码文件")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}:[A-Za-z0-9_-]{24,96}", login):
            parser.error("局域网账号密码文件须包含一行 username:password，密码至少 24 位")
        lan_auth = base64.b64encode(login.encode("ascii"))
    if urlsplit(args.chassis_status_url).path != "/api/robot_status":
        parser.error("请提供底盘的只读 /api/robot_status 接口")
    if args.chassis_tcp_port is not None and not 1 <= args.chassis_tcp_port <= 65535:
        parser.error("底盘 TCP 端口无效")
    if (args.drive_proxy_port is not None
            and (not 1 <= args.drive_proxy_port <= 65535 or args.drive_proxy_port == args.port
                 or args.control_only)):
        parser.error("遥控转发必须使用另一个有效的本机端口")
    if (args.camera_proxy_port is not None
            and (args.control_only or not 1 <= args.camera_proxy_port <= 65535
                 or args.camera_proxy_port == args.port)):
        parser.error("相机转发必须使用另一个有效的本机端口")
    if args.agent_probe_url:
        endpoint = urlsplit(args.agent_probe_url)
        if (endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost")
                or endpoint.path != PROBE_PATH or endpoint.query or endpoint.fragment):
            parser.error("请提供通过 SSH 转发的本机 Agent 占用检查地址")

    dataset = Dataset(args.data)
    pose_url = f"http://127.0.0.1:{args.port}/api/mapping/shared-pose" if lan is None else None
    session = Collector(dataset, args.chassis_status_url, pose_url)
    driver = WorkspaceDriver(args.chassis_status_url, agent_port=args.agent_port,
                             agent_probe_url=args.agent_probe_url, chassis_tcp_port=args.chassis_tcp_port)
    control = WorkspaceControl(driver)
    if args.drive_proxy_port is not None:
        from jaka_robot.mapping.drive_proxy import WorkspaceDriveProxy

        control = WorkspaceDriveProxy(args.drive_proxy_port, control)
    remote_rgbd = None
    if args.camera_proxy_port is not None:
        from jaka_robot.mapping.rgbd.proxy import WorkspaceRGBD

        remote_rgbd = WorkspaceRGBD(args.camera_proxy_port)
    boxfusion = None
    if args.boxfusion_profile is not None:
        from jaka_robot.scene_graph.boxfusion.jobs import BoxFusionJobs

        boxfusion = BoxFusionJobs(args.boxfusion_profile)
    mapping = MappingWorkspace((args.mapping_data or dataset.root.parent / "mapping_batches").resolve(),
                               args.slam_url, remote_rgbd or session,
                               remote_rgbd.available if remote_rgbd else lambda: bool(camera_ports()),
                               remote_rgbd=remote_rgbd, boxfusion=boxfusion)
    navigation = None
    annotations = telemetry = None
    if not args.control_only:
        from jaka_robot.mapping.annotations import MapAnnotations
        from jaka_robot.mapping.navigation import MapNavigation
        from jaka_robot.mapping.telemetry import MappingTelemetry

        navigation = MapNavigation(mapping, control, driver)
        annotations = MapAnnotations(mapping.archives)
        telemetry = MappingTelemetry(args.slam_url)
    with (dataset.root / ".collector.lock").open("a") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                if lock.tell() == 0:
                    lock.write("0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            parser.exit(1, "这个数据目录已有采集服务在运行\n")
        if not args.control_only and os.environ.get("JAKA_LIFEMAP") == "1":
            from jaka_robot.mapping.lifemap.web import Service
            mapping.life = Service(mapping, navigation)
        shared = dict(collector=session, mapping=mapping, control=control, navigation=navigation,
                      annotations=annotations, telemetry=telemetry, control_only=args.control_only,
                      lan_auth=lan_auth, trusted_network=args.trusted_network, daemon_threads=args.control_only)
        try:
            if args.tailscale_bind is not None:
                serve_workbench([(ThreadingHTTPServer, lan), (TailnetServer, tailnet)], args.port, shared)
            else:
                handler = ControlRelayHandler if args.control_only else Handler
                bind_host = str(lan.ip) if lan else "127.0.0.1"
                with ThreadingHTTPServer((bind_host, args.port), handler) as server:
                    for attr, value in shared.items():
                        setattr(server, attr, value)
                    server.lan = lan
                    if not args.control_only:
                        if server.server_port != 9002 and lan is None:
                            print(f"采集页 http://{bind_host}:{server.server_port}/", flush=True)
                        print(f"建图工作台 http://{bind_host}:{server.server_port}/mapping | 数据目录 {dataset.root}", flush=True)
                    else:
                        print(f"底盘中继 {bind_host}:{server.server_port}", flush=True)
                    server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(mapping, "life"):
                mapping.life.sync.stop.set()
                mapping.life.sync.wake.set()
                mapping.life.worker.join(timeout=3)
            if telemetry:
                telemetry.close()
            control.close()
            mapping.close()
            with session.lock:
                session.close_camera()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

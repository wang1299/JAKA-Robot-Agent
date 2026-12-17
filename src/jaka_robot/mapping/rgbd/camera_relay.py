"""Read the Pi's RGB-D camera once and relay previews, stills and recordings."""

import argparse
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import ProxyHandler, build_opener
from zipfile import ZIP_STORED, ZipFile

from jaka_robot.mapping.agent_interlock import agent_state
from jaka_robot.mapping.workbench import (CAMERA_SERIAL, associate_rgbd_packet, camera_ports, capture_rgbd_packet,
                       check_camera_available, depth_preview, preview_jpeg)
from jaka_robot.mapping.archive import BATCH_ID, atomic_write
from jaka_robot.mapping.rgbd.session import chassis_pose, read_status


LEASE_SECONDS = 12.
CLIP_ID = re.compile(r"[0-9a-f]{12}")
FILENAMES = {"rgb.mp4": "video/mp4", "depth.zip": "application/zip", "frames.jsonl": "application/x-ndjson",
             "manifest.json": "application/json"}


def encoded(extension, array, settings):
    import cv2

    ok, data = cv2.imencode(extension, array, settings)
    if not ok:
        raise RuntimeError("相机帧编码失败")
    return data.tobytes()


def zipped_sample(packet):
    import cv2

    preview = preview_jpeg(packet, (384, 240), 70)
    metadata = {key: val for key, val in packet.items() if key not in ("color", "depth")}
    with BytesIO() as output:
        with ZipFile(output, "w", compression=ZIP_STORED) as archive:
            archive.writestr("rgb.jpg", encoded(".jpg", packet["color"], [cv2.IMWRITE_JPEG_QUALITY, 85]))
            archive.writestr("depth.png", encoded(".png", packet["depth"], [cv2.IMWRITE_PNG_COMPRESSION, 1]))
            archive.writestr("preview.jpg", encoded(".jpg", depth_preview(packet["depth"]), [cv2.IMWRITE_JPEG_QUALITY, 85]))
            archive.writestr("preview_pair.jpg", preview)
            archive.writestr("frame.json", json.dumps(metadata, allow_nan=False).encode("utf-8"))
        return output.getvalue()


class Clip:
    """Consume paired frames without blocking camera acquisition."""

    def __init__(self, folder, clip):
        self.folder, self.id = folder, clip
        folder.mkdir(parents=True, exist_ok=False)
        self.start_time = time.time()
        self.lease_until = time.monotonic() + LEASE_SECONDS
        self.frames = self.dropped = 0
        self.stop_event = threading.Event()
        self.queue = Queue(maxsize=12)
        self.result = None
        self.thread = threading.Thread(target=self.write, name="RgbdRecording")
        self.thread.start()

    def enqueue(self, packet, history):
        if self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait((packet, history))
        except Full:
            self.dropped += 1

    def state(self):
        return self.result or {"id": self.id, "state": "stopping" if self.stop_event.is_set() else "recording",
                               "frames": self.frames, "dropped": self.dropped, "started": self.start_time,
                               "files": []}

    def write(self):
        import cv2

        video = None
        fps = 10.
        error = ""
        try:
            with ExitStack() as resources:
                index = resources.enter_context((self.folder / "frames.jsonl").open("w", encoding="utf-8", buffering=1))
                depth = resources.enter_context(ZipFile(self.folder / "depth.zip", "w", compression=ZIP_STORED))
                while not self.stop_event.is_set() or not self.queue.empty():
                    try:
                        packet, history = self.queue.get(timeout=.25)
                    except Empty:
                        continue
                    if self.frames % 30 == 0 and shutil.disk_usage(self.folder).free < 256 * 1024**2:
                        raise OSError("树莓派剩余空间不足，已停止录制")
                    color = packet["color"]
                    if video is None:
                        height, width = color.shape[:2]
                        fps = float(packet["actual_stream_profiles"]["color"]["fps"])
                        video = cv2.VideoWriter(str(self.folder / "rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                fps, (width, height))
                        if not video.isOpened():
                            raise RuntimeError("树莓派无法打开彩色视频编码器")
                    image = encoded(".png", packet["depth"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    packet, note = associate_rgbd_packet(packet, history, "mapping_video", timeout=.04)
                    member = f"depth/{self.frames:08d}.png"
                    depth.writestr(member, image)
                    video.write(color)
                    row = {key: value for key, value in packet.items() if key not in ("color", "depth")}
                    row.update(frame=self.frames, color_video_time=self.frames / fps, depth_file=member,
                               pose_valid=not note, pose_note=note)
                    index.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    self.frames += 1
        except Exception as exc:
            error = str(exc)
        finally:
            if video is not None:
                video.release()
            self.stop_event.set()
            files = [name for name in FILENAMES if name != "manifest.json"
                     and self.frames and (self.folder / name).is_file() and (self.folder / name).stat().st_size]
            summary = {"id": self.id, "state": "error" if error else "sealed", "error": error,
                       "started": self.start_time, "finished": time.time(), "frames": self.frames,
                       "dropped": self.dropped, "color_nominal_fps": fps, "depth_unit": "millimeter",
                       "files": [*files, "manifest.json"]}
            try:
                atomic_write(self.folder / "manifest.json", json.dumps(summary, ensure_ascii=False).encode("utf-8"))
            except OSError as exc:
                summary.update(state="error", error=str(exc), files=files)
            self.result = summary


@contextmanager
def open_hardware(chassis_url):
    from jaka_robot.perception.camera import ColorDepthCamera
    from jaka_robot.perception.timing import PoseHistory

    if agent_state(8080) == "busy":
        raise RuntimeError("Agent 正在执行任务，请先结束其相机任务")
    check_camera_available()
    opener = build_opener(ProxyHandler({}))

    def measured_pose():
        xyz, timestamp = chassis_pose(read_status(opener, chassis_url))
        return list(xyz), timestamp, "robot_status_ts_interpolation"

    with ExitStack() as resources:
        camera = ColorDepthCamera(serial=CAMERA_SERIAL, strict_serial=True)
        resources.callback(camera.close)
        history = PoseHistory(measured_pose)
        history.start()
        resources.callback(history.stop)
        yield camera, history


class CameraRelay:
    def __init__(self, root, chassis_url, *, hardware=open_hardware, grab=capture_rgbd_packet):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.open = hardware
        self.grab = grab
        self.chassis_url = chassis_url
        self.condition = threading.Condition()
        self.demand = 0.
        self.latest = None
        self.preview = None
        self.generation = 0
        self.error = ""
        self.last_frame_at = 0.
        self.closed = False
        self.clip = None
        self.worker = threading.Thread(target=self.run, name="RgbdAcquisition")
        self.worker.start()

    def wanted(self, now):
        clip = self.clip
        if clip and now >= clip.lease_until:
            clip.stop_event.set()
        return self.demand > now or bool(clip and not clip.stop_event.is_set())

    def run(self):
        while True:
            with self.condition:
                while not self.closed and not self.wanted(time.monotonic()):
                    self.condition.wait(.25)
                if self.closed:
                    return
            try:
                with self.open(self.chassis_url) as (camera, history):
                    next_preview = 0.
                    while True:
                        with self.condition:
                            now = time.monotonic()
                            if self.closed or not self.wanted(now):
                                self.latest = self.preview = None
                                break
                        packet = self.grab(camera)
                        now = time.monotonic()
                        jpeg = preview_jpeg(packet, (320, 200), 62) if now >= next_preview else None
                        if jpeg is not None:
                            next_preview = now + .16
                        with self.condition:
                            self.generation += 1
                            self.latest = packet, history
                            self.last_frame_at = now
                            self.error = ""
                            if jpeg is not None:
                                self.preview = jpeg
                            if self.clip and self.wanted(now):
                                self.clip.enqueue(packet, history)
                            self.condition.notify_all()
            except Exception as exc:
                with self.condition:
                    self.error = str(exc)
                    self.latest = self.preview = None
                    self.condition.notify_all()
                    self.condition.wait(.35)

    def image(self):
        with self.condition:
            self.demand = time.monotonic() + 3.
            self.condition.notify_all()
            deadline = time.monotonic() + 2.5
            while not self.preview and not self.closed and time.monotonic() < deadline:
                self.condition.wait(max(0., deadline - time.monotonic()))
            if self.preview is None or time.monotonic() - self.last_frame_at > 1.:
                raise RuntimeError(self.error or "等待树莓派相机出帧")
            return self.preview

    def sample(self):
        with self.condition:
            self.demand = time.monotonic() + 4.
            self.condition.notify_all()
            generation = self.generation
            deadline = time.monotonic() + 2.8
        note = ""
        while time.monotonic() < deadline:
            with self.condition:
                while (self.latest is None or self.generation <= generation) and not self.closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError(note or self.error or "等待同步 RGB-D 图像")
                    self.condition.wait(remaining)
                if self.closed:
                    raise RuntimeError("相机服务已停止")
                packet, history = self.latest
                generation = self.generation
            paired, note = associate_rgbd_packet(packet, history, "mapping_workspace")
            if not note:
                return zipped_sample(paired)
        raise RuntimeError(note or "未获得可与底盘位姿关联的 RGB-D 帧")

    def clip_folder(self, batch, clip):
        if not (BATCH_ID.fullmatch(batch) and CLIP_ID.fullmatch(clip)):
            raise ValueError("录制编号无效")
        path = (self.root / batch / clip).resolve()
        if path.parent.parent != self.root:
            raise ValueError("录制路径无效")
        return path

    def record(self, action, batch, clip):
        folder = self.clip_folder(batch, clip)
        with self.condition:
            current = self.clip if self.clip and self.clip.folder == folder else None
            if action == "start" and current is None:
                if self.clip and self.clip.thread.is_alive():
                    raise RuntimeError("相机正在录制另一段视频")
                if not camera_ports():
                    raise RuntimeError("树莓派未识别到 RGB-D 相机")
                if shutil.disk_usage(self.root).free < 256 * 1024**2:
                    raise RuntimeError("树莓派剩余空间不足")
                self.clip = current = Clip(folder, clip)
                self.condition.notify_all()
            if current is None:
                return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if action == "keepalive":
                current.lease_until = time.monotonic() + LEASE_SECONDS
            if action == "stop":
                current.stop_event.set()
                self.condition.notify_all()
        if action == "stop":
            current.thread.join(timeout=4.)
        return current.state()

    def file(self, batch, clip, filename):
        folder = self.clip_folder(batch, clip)
        summary = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if filename not in FILENAMES or filename not in summary["files"]:
            raise FileNotFoundError("该文件尚未封存")
        return folder / filename

    def close(self):
        with self.condition:
            self.closed = True
            current = self.clip
            if current:
                current.stop_event.set()
            self.condition.notify_all()
        self.worker.join()
        if current:
            current.thread.join()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 8
    disable_nagle_algorithm = True

    def log_request(self, code="-", size="-"):
        if code != 200 or self.command == "POST" and not self.path.endswith("/keepalive") and self.path != "/sample":
            super().log_request(code, size)

    def data(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, status=200):
        self.data(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json", status)

    def permitted(self):
        if self.headers.get("X-Camera-Relay") == "1":
            return True
        self.json({"error": "请通过本机工作台访问相机"}, 403)
        return False

    def do_GET(self):
        if not self.permitted():
            return
        relay = self.server.relay
        try:
            if self.path == "/status":
                self.json({"connected": bool(camera_ports()), "serial": CAMERA_SERIAL, "error": relay.error})
            elif self.path == "/preview":
                self.data(relay.image(), "image/jpeg")
            else:
                match = re.fullmatch(r"/files/([^/]+)/([^/]+)/([a-z.]+)", self.path)
                if not match:
                    raise FileNotFoundError("没有该相机接口")
                disk = relay.file(*match.groups())
                with disk.open("rb") as source:
                    self.send_response(200)
                    self.send_header("Content-Type", FILENAMES[disk.name])
                    self.send_header("Content-Length", str(disk.stat().st_size))
                    self.end_headers()
                    shutil.copyfileobj(source, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError as exc:
            self.json({"error": str(exc)}, 404)
        except (OSError, RuntimeError, ValueError) as exc:
            self.json({"error": str(exc)}, 409)

    def do_POST(self):
        if not self.permitted():
            return
        relay = self.server.relay
        try:
            if self.path == "/sample":
                self.data(relay.sample(), "application/zip")
            else:
                match = re.fullmatch(r"/record/(start|stop|keepalive)/([^/]+)/([^/]+)", self.path)
                if not match:
                    raise FileNotFoundError("没有该录像接口")
                self.json(relay.record(*match.groups()))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError:
            self.json({"error": "没有此录像"}, 404)
        except (OSError, RuntimeError, ValueError) as exc:
            self.json({"error": str(exc)}, 409)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8184)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--chassis-url", default="http://192.168.10.10:9001/api/robot_status")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.relay = CameraRelay(args.data, args.chassis_url)
        print(f"RGB-D camera relay on 127.0.0.1:{args.port}, recordings: {args.data}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.relay.close()


if __name__ == "__main__":
    main()

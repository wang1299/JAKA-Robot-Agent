"""Loopback SSH client for the Pi RGB-D relay."""

from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile


CAMERA_FILES = {
    "rgb.mp4": "video/mp4", "depth.zip": "application/zip", "frames.jsonl": "application/x-ndjson",
    "manifest.json": "application/json",
}
SAMPLE_FILES = {"rgb.jpg", "depth.png", "preview.jpg", "preview_pair.jpg", "frame.json"}


class WorkspaceRGBD:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.opener = build_opener(ProxyHandler({}))
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.cached_status = {"connected": False}
        self.checked_at = float("-inf")
        self.owner = self.dataset = None

    def open(self, path, *, post=False, timeout=4):
        method = "POST" if post else "GET"
        req = Request(self.url + path, method=method, headers={"X-Camera-Relay": "1"})
        try:
            return self.opener.open(req, timeout=timeout)
        except HTTPError as exc:
            with exc:
                try:
                    error = json.load(exc).get("error")
                except (ValueError, AttributeError):
                    error = None
            raise RuntimeError(error or f"树莓派相机返回 HTTP {exc.code}") from exc
        except OSError as exc:
            raise RuntimeError("无法连接树莓派相机服务") from exc

    def status(self):
        with self.status_lock:
            if time.monotonic() - self.checked_at >= 1.8:
                try:
                    with self.open("/status", timeout=.65) as response:
                        self.cached_status = json.load(response)
                except (RuntimeError, ValueError) as exc:
                    self.cached_status = {"connected": False, "error": str(exc)}
                self.checked_at = time.monotonic()
            return self.cached_status.copy()

    def available(self):
        return self.status().get("connected") is True

    def preview(self):
        with self.open("/preview") as response:
            return response.read(2 * 1024**2)

    def claim_camera(self, owner, dataset):
        with self.lock:
            if self.owner is not None:
                raise RuntimeError("相机已被建图任务使用")
            self.owner, self.dataset = owner, dataset

    def release_camera(self, owner):
        with self.lock:
            if self.owner == owner:
                self.owner = self.dataset = None

    def request(self, operation, *, owner):
        with self.lock:
            if operation != "sample" or self.owner != owner or self.dataset is None:
                raise RuntimeError("当前批次无法采集树莓派图像")
            with self.open("/sample", post=True, timeout=6) as response:
                raw = response.read(13 * 1024**2 + 1)
            try:
                with ZipFile(BytesIO(raw)) as archive:
                    names = archive.infolist()
                    if (len(raw) > 13 * 1024**2 or len(names) != len(SAMPLE_FILES)
                            or set(item.filename for item in names) != SAMPLE_FILES
                            or sum(item.file_size for item in names) > 13 * 1024**2):
                        raise ValueError("树莓派返回的 RGB-D 采集包无效")
                    frame = json.loads(archive.read("frame.json"))
                    if not isinstance(frame, dict) or frame.get("depth_unit") != "millimeter" or frame.get("camera_serial") != os.getenv("JAKA_HEAD_CAM_SN", "SET_HEAD_CAMERA_SERIAL").strip():
                        raise ValueError("树莓派返回的相机序列或深度单位不匹配")
                    jpeg = archive.read("preview_pair.jpg")
                    with tempfile.TemporaryDirectory(prefix=".remote-rgbd-", dir=self.dataset.root) as directory:
                        work = Path(directory)
                        for name in ("rgb.jpg", "depth.png", "preview.jpg"):
                            (work / name).write_bytes(archive.read(name))
                        self.dataset.save(work, frame, exposure_timestamp=frame["rgb_timestamp"])
                    return {"jpeg": jpeg}
            except (BadZipFile, KeyError, TypeError) as exc:
                raise ValueError("树莓派返回的 RGB-D 采集包不完整") from exc

    def video(self, action, batch, clip):
        with self.open(f"/record/{action}/{batch}/{clip}", post=True, timeout=6) as response:
            return json.load(response)

    def file(self, batch, clip, filename):
        return self.open(f"/files/{batch}/{clip}/{filename}", timeout=12)

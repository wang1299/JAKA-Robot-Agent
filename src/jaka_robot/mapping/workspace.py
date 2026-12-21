"""Record read-only SLAM inputs and RGB-D keyframes in a single acquisition run."""

from collections import deque
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

from jaka_robot.mapping.rgbd.session import Dataset
from jaka_robot.mapping.archive import MapArchive


TOPICS = {
    "/scan": "sensor_msgs/LaserScan",
    "/sensors_fusion/odom": "nav_msgs/Odometry",
    "/tf": "tf2_msgs/TFMessage",
    "/tf_static": "tf2_msgs/TFMessage",
}


def stamp(message):
    value = message["header"]["stamp"]
    return float(value["secs"]) + float(value["nsecs"]) * 1e-9


def pose(position, orientation):
    x, y = float(position["x"]), float(position["y"])
    qx, qy, qz, qw = (float(orientation[name]) for name in ("x", "y", "z", "w"))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    if not all(map(math.isfinite, (x, y, yaw))):
        raise ValueError("无效位姿")
    return x, y, yaw


class MappingRun:
    def __init__(self, root, settings, camera_available):
        from jaka_robot.mapping.slam.laser import LaserSlam

        self.root = root
        self.dataset = Dataset(root / "received_frames")
        self.settings = settings
        self.camera_available = camera_available
        self.stop = threading.Event()
        self.manual = threading.Event()
        self.thread = None
        self.started = time.time()
        self.finished = None
        self.status = "starting"
        self.error = ""
        self.camera_error = ""
        self.camera_busy = False
        self.counts = dict.fromkeys(TOPICS, 0)
        self.last_scan = self.last_odom = 0
        self.position = None
        self.poses = deque(maxlen=90)
        self.extrinsics = {}
        self.scan = []
        self.pending_scans = deque(maxlen=8)
        self.last_grid_stamp = -math.inf
        self.slam = LaserSlam(settings.get("resolution", .05), loop_radius=settings.get("loop_radius", 1.35),
                              precise=settings.get("precise", False))
        self.marks = []
        self.inherited = []
        self.map_saved = False
        self.trajectory_saved = False
        self.trail = deque(maxlen=900)
        self.distance = 0.0
        self.photos = 0
        self.quality = None
        self.monitor = None
        self.preview = None
        self.manifest_written = False
        self.continued_from = None
        self.resume_pose = None
        self.loading_history = False
        self.video_lock = threading.Lock()
        self.video_clip = None
        self.video_checked_at = 0.
        self.recordings = []
        self.video_error = ""
        self.boxfusion_submit_error = ""
        self.log_size = 0

    def reset_stream(self):
        self.poses.clear()
        self.pending_scans.clear()
        self.extrinsics.clear()
        self.trail.clear()
        self.last_grid_stamp = -math.inf
        self.last_scan = self.last_odom = 0
        self.position = None
        self.scan = []

    def live_marks(self):
        # Keep drawings in a nearby keyframe's coordinates through pose-graph corrections.
        from jaka_robot.mapping.slam.laser import compose
        result = []
        for entry, frame, offsets in self.marks:
            poses = [compose(frame.pose, vertex) for vertex in offsets]
            record = dict(entry, vertices=[pose[:2].tolist() for pose in poses])
            if entry["kind"] == "point":
                record["yaw"] = float(poses[0][2])
            result.append(record)
        return result

    def export_marks(self, folder):
        if not self.marks:
            return
        from jaka_robot.mapping.archive import atomic_write
        path = folder / "annotations.json"
        rows = json.loads(path.read_bytes()) if path.exists() else []
        for row in self.live_marks():
            if any(old["kind"] == row["kind"] and old["name"] == row["name"] for old in rows):
                row["name"] = row["name"][:31] + "-" + row["id"][:8]
            rows.append(row)
        atomic_write(path, json.dumps(rows, ensure_ascii=False).encode())

    def replay(self, history):
        for path, seed in history:
            self.reset_stream()
            if seed is not None:
                self.slam.prepare_resume(seed)
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if self.stop.is_set():
                        raise RuntimeError("已取消续扫数据加载")
                    record = json.loads(line)["rosbridge"]
                    if record.get("topic") in TOPICS:
                        try:
                            self.update(record["topic"], record["msg"])
                        except (ValueError, TypeError, KeyError, OverflowError):
                            continue
            if self.slam.resume_seed is not None:
                raise ValueError("历史续扫批次未建立激光匹配")
        self.reset_stream()
        self.slam.prepare_resume(self.resume_pose)

    @property
    def active(self):
        return self.status in ("starting", "recording", "stopping")

    @property
    def grid(self):
        return self.slam.grid

    def pose_at(self, timestamp):
        for index in range(len(self.poses) - 1, -1, -1):
            before, base = self.poses[index]
            if before == timestamp:
                return base
            if before < timestamp and index + 1 < len(self.poses):
                after, target = self.poses[index + 1]
                if max(timestamp - before, after - timestamp) > .25:
                    return None
                ratio = (timestamp - before) / (after - before)
                return (base[0] + ratio * (target[0] - base[0]),
                        base[1] + ratio * (target[1] - base[1]),
                        base[2] + ratio * math.remainder(target[2] - base[2], math.tau))
        return None

    def integrate_pending(self):
        while self.pending_scans and self.poses:
            timestamp, frame, message = self.pending_scans[0]
            if timestamp > self.poses[-1][0] or frame not in self.extrinsics:
                return
            self.pending_scans.popleft()
            if timestamp <= self.last_grid_stamp:
                continue
            base = self.pose_at(timestamp)
            if base is not None:
                self.integrate_scan(timestamp, message, base, self.extrinsics[frame])
                self.last_grid_stamp = timestamp

    def integrate_scan(self, timestamp, message, base, extrinsic):
        offset_x, offset_y, offset_yaw = extrinsic
        start = float(message["angle_min"]) + offset_yaw
        increment = float(message["angle_increment"])
        low, high = float(message["range_min"]), float(message["range_max"])
        if not all(map(math.isfinite, (start, increment, low, high))) or not 0 <= low < high:
            return
        rays = [(start + index * increment, distance, distance < high)
                for index, distance in enumerate(message["ranges"])
                if isinstance(distance, (int, float)) and math.isfinite(distance) and low <= distance <= high]
        self.slam.feed(timestamp, base, (offset_x, offset_y), rays)
        if self.slam.resume_seed is not None:
            return
        x, y, yaw = self.slam.project_odometry(base)
        x, y = (x + offset_x * math.cos(yaw) - offset_y * math.sin(yaw),
                y + offset_x * math.sin(yaw) + offset_y * math.cos(yaw))
        self.scan = [
            [round(x + distance * math.cos(yaw + angle), 3), round(y + distance * math.sin(yaw + angle), 3)]
            for angle, distance, hit in rays if hit and distance <= self.grid.max_ray_m
        ]

    def update(self, topic, message):
        self.counts[topic] += 1
        if topic == "/sensors_fusion/odom":
            body = message["pose"]["pose"]
            current = pose(body["position"], body["orientation"])
            self.position = current
            self.last_odom = time.monotonic()
            self.poses.append((stamp(message), current))
            distance = math.dist(current[:2], self.trail[-1]) if self.trail else 0
            if not self.trail or distance >= .035:
                self.distance += distance
                self.trail.append(current[:2])
        elif topic == "/scan":
            self.last_scan = time.monotonic()
            self.pending_scans.append((stamp(message), message["header"]["frame_id"].lstrip("/"), message))
        else:
            for item in message["transforms"]:
                if item["header"]["frame_id"].lstrip("/") == "base_link":
                    value = item["transform"]
                    self.extrinsics[item["child_frame_id"].lstrip("/")] = pose(
                        value["translation"], value["rotation"])
        self.integrate_pending()

    def summary(self):
        now = time.monotonic()
        return {
            "id": self.root.name,
            "status": self.status,
            "started": self.started,
            "finished": self.finished,
            "error": self.error,
            "camera_error": self.camera_error,
            "camera_available": self.camera_available,
            "camera_busy": self.camera_busy,
            "scan_online": bool(self.last_scan and now - self.last_scan < 4),
            "odom_online": bool(self.last_odom and now - self.last_odom < 4),
            "counts": self.counts.copy(),
            "photos": self.photos,
            "quality": self.quality,
            "distance": round(self.distance, 2),
            "preview_available": self.preview is not None,
            "download_available": self.manifest_written,
            "map_saved": self.map_saved,
            "trajectory_saved": self.trajectory_saved,
            "slam": self.slam.summary(),
            "settings": self.settings.copy(),
            "continued_from": self.continued_from,
            "resume_pose": self.resume_pose,
            "video_clip": self.video_clip,
            "recordings": list(self.recordings),
            "video_error": self.video_error,
        }


class MappingWorkspace:
    def __init__(self, root, bridge_url, collector, camera_available, *, remote_rgbd=None, boxfusion=None):
        self.root = Path(root)
        self.archives = MapArchive(self.root)
        self.bridge_url = bridge_url
        self.collector = collector
        self.camera_available = camera_available
        self.rgbd = remote_rgbd
        self.boxfusion = boxfusion
        self.last_boxfusion = None
        if boxfusion is not None:
            markers = list(self.root.glob("*/boxfusion/job.json"))
            if markers:
                self.last_boxfusion = max(markers, key=lambda marker: marker.stat().st_mtime).parents[1]
        self.lock = threading.RLock()
        self.run = None

    def state(self):
        with self.lock:
            run = self.run
            capabilities = {"remote_rgbd": self.rgbd is not None, "timed_capture": True}
            if self.boxfusion:
                batch = run.root if run else self.last_boxfusion
                capabilities["boxfusion"] = self.boxfusion.state(batch) if batch else {"status": "idle"}
                if run and run.boxfusion_submit_error:
                    capabilities["boxfusion"] = {"status": "failed", "batch_id": run.root.name,
                                                 "message": run.boxfusion_submit_error}
            if run is None:
                return {"status": "idle", "camera_available": self.camera_available(), **capabilities}
            if run.loading_history:
                return {"status": run.status, "id": run.root.name, "started": run.started,
                        "camera_available": run.camera_available, "continued_from": run.continued_from,
                        **capabilities}
            position = (run.slam.project_odometry(run.position).tolist()
                        if run.position is not None and run.slam.resume_seed is None else None)
            trail = [frame.pose[:2].tolist() for frame in run.slam.keyframes[-900:]]
            if position is not None:
                trail.append(position[:2])
            return {**run.summary(), "grid": run.grid.geometry(), "path": str(run.root),
                    "position": position, "scan": run.scan, "trail": trail, "marks": run.live_marks(), **capabilities}

    def mark(self, settings):
        from jaka_robot.mapping.annotations import normalized_annotation
        from jaka_robot.mapping.slam.laser import relative
        with self.lock:
            run = self.run
            if (not run or run.status != "recording" or run.loading_history or run.stop.is_set()
                    or run.root.name != settings.get("batch") or run.slam.resume_seed is not None
                    or not run.slam.keyframes or run.slam.closures != settings.get("closures")):
                raise ValueError("采集状态或回环结果有变化，请核对后重新标注")
            if settings.get("undo"):
                if not run.marks or run.marks[-1][0]["id"] != settings["undo"]:
                    raise ValueError("标注已变化，请刷新后重试")
                run.marks.pop()
            else:
                entry = normalized_annotation(settings.get("item"), run.grid.geometry())
                if len(run.marks) >= 150 or len(run.marks) + len(run.inherited) >= 500:
                    raise ValueError("本次采集的标注已达上限")
                if any(row["kind"] == entry["kind"] and row["name"] == entry["name"]
                       for row in run.inherited + [mark[0] for mark in run.marks]):
                    raise ValueError("此图层已有同名标注")
                x, y = entry["vertices"][0]
                frame = min(run.slam.keyframes, key=lambda f: math.hypot(x - f.pose[0], y - f.pose[1]))
                offsets = [relative(frame.pose, [a, b, entry.get("yaw", 0.)]) for a, b in entry["vertices"]]
                run.marks.append((dict(entry, id=secrets.token_hex(8)), frame, offsets))
            return {"count": len(run.marks)}

    def start(self, settings):
        auto = settings.get("auto_capture", True)
        mode = settings.get("capture_mode", "pose")
        interval = settings.get("capture_interval_s", 3)
        distance = settings.get("distance_m", .35)
        turn = settings.get("turn_deg", 18)
        resolution = settings.get("resolution", .05)
        radius = settings.get("loop_radius", 1.35)
        precise = settings.get("precise", False)
        if type(radius) not in (float, int) or not .5 <= radius <= 2.5 or type(precise) is not bool:
            raise ValueError("请检查激光匹配模式和回环搜索半径")
        parent, seed = settings.get("continued_from"), settings.get("resume_pose")
        if type(interval) is not int or not 1 <= interval <= 60:
            raise ValueError("拍照间隔须为 1 到 60 秒的整数")
        if (not isinstance(auto, bool) or mode not in ("pose", "interval") or type(distance) not in (int, float) or
                type(turn) not in (int, float) or not .1 <= distance <= 2 or not 5 <= turn <= 90):
            raise ValueError("自动采样参数超出范围")
        if type(resolution) not in (int, float) or resolution not in (.03, .05, .10):
            raise ValueError("请选择 3、5 或 10 厘米的地图分辨率")
        with self.lock:
            if self.run and self.run.active:
                raise RuntimeError("已有建图采集任务")
            history = []
            if parent is not None:
                if (not isinstance(seed, list) or len(seed) != 3 or
                        any(type(value) not in (int, float) or not math.isfinite(value) for value in seed)):
                    raise ValueError("请选择续扫起点与朝向")
                manifest = self.archives.manifest(parent)
                if manifest.get("imported_from_chassis") or manifest.get("raster_source"):
                    raise ValueError("这张地图没有可回放的激光记录，请选择在工作台采集的批次")
                grid = manifest["occupancy_grid"]
                resolution = grid["resolution"]
                x, y = grid["origin"]
                if not (x <= seed[0] < x + grid["width"] * grid["resolution"] and
                        y <= seed[1] < y + grid["height"] * grid["resolution"]):
                    raise ValueError("续扫起点超出原地图范围")
                history = self.archives.history(parent)
                original = manifest.get("settings") or {}
                radius, precise = original.get("loop_radius", 1.35), original.get("precise", False)
            try:
                from websocket import create_connection, WebSocketTimeoutException
            except ImportError as exc:
                raise RuntimeError("缺少 WebSocket 采集依赖，请安装 websocket-client") from exc
            name = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
            try:
                run = MappingRun(self.root / name, dict(auto_capture=auto, capture_mode=mode,
                                 capture_interval_s=interval, distance_m=distance, turn_deg=turn,
                                 resolution=resolution, loop_radius=radius, precise=precise), self.camera_available())
                if parent:
                    from jaka_robot.mapping.annotations import MapAnnotations
                    run.inherited = MapAnnotations(self.archives).state(parent)["items"]
            except ImportError as exc:
                raise RuntimeError("缺少激光 SLAM 依赖，请安装 NumPy 和 SciPy") from exc
            run.continued_from, run.resume_pose = parent, seed
            run.loading_history = bool(history)
            self.collector.claim_camera(run.root.name, run.dataset)
            self.run = run
            run.thread = threading.Thread(target=self.record,
                                          args=(run, create_connection, WebSocketTimeoutException, history))
            try:
                run.thread.start()
            except Exception:
                self.collector.release_camera(run.root.name)
                self.run = None
                raise
            return self.state()

    def request_photo(self):
        with self.lock:
            run = self.run
            if run is None or run.status != "recording":
                raise RuntimeError("请先开始建图采集")
            if not run.camera_available:
                raise RuntimeError("未检测到头部 RGB-D 相机")
            if not run.last_odom or time.monotonic() - run.last_odom >= 4:
                raise RuntimeError("尚未收到有效里程计")
            if run.camera_busy or run.manual.is_set():
                raise RuntimeError("正在保存一组图像，请稍后")
            run.manual.set()

    def _apply_video(self, run, data):
        with self.lock:
            run.video_error = data.get("error", "")
            if data.get("state") in ("sealed", "error"):
                run.recordings.append(data)
                run.video_clip = None
            else:
                run.video_clip = data

    def start_video(self):
        if not self.rgbd:
            raise RuntimeError("本工作台尚未连接树莓派相机")
        with self.lock:
            run = self.run
        if run is None:
            raise RuntimeError("请先开始建图采集")
        with run.video_lock:
            with self.lock:
                if run.status != "recording" or run.stop.is_set():
                    raise RuntimeError("请先开始建图采集")
                if run.video_clip:
                    raise RuntimeError("当前批次正在录制")
            clip = secrets.token_hex(6)
            try:
                result = self.rgbd.video("start", run.root.name, clip)
            except (OSError, RuntimeError, ValueError):
                # A lost response may still have started the clip on the Pi.
                try:
                    self.rgbd.video("stop", run.root.name, clip)
                except (OSError, RuntimeError, ValueError):
                    pass
                raise
            self._apply_video(run, result)
            run.video_checked_at = time.monotonic()
            return result

    def stop_video(self, run=None, *, sealing=False):
        with self.lock:
            if run is None:
                run = self.run
        if self.rgbd is None or run is None:
            return None
        with run.video_lock:
            if not run.video_clip:
                return None
            clip = run.video_clip["id"]
            with self.lock:
                run.video_clip = {**run.video_clip, "state": "stopping"}
            try:
                result = self.rgbd.video("stop", run.root.name, clip)
                if sealing and result.get("state") == "stopping":
                    result = self.rgbd.video("stop", run.root.name, clip)
            except (OSError, RuntimeError, ValueError) as exc:
                if not sealing:
                    raise
                result = {**run.video_clip, "state": "unconfirmed",
                          "error": "未收到录像封存回执：" + str(exc)}
            if sealing and result.get("state") not in ("sealed", "error"):
                with self.lock:
                    run.recordings.append(result)
                    run.video_clip = None
                    run.video_error = result.get("error", "")
            else:
                self._apply_video(run, result)
            return result

    def video_tick(self, run):
        if not run.video_clip or time.monotonic() - run.video_checked_at < 2.3:
            return
        with run.video_lock:
            if run.video_clip is None:
                return
            run.video_checked_at = time.monotonic()
            try:
                action = "stop" if run.video_clip.get("state") == "stopping" else "keepalive"
                data = self.rgbd.video(action, run.root.name, run.video_clip["id"])
            except (OSError, RuntimeError, ValueError) as exc:
                with self.lock:
                    run.video_error = str(exc)
            else:
                self._apply_video(run, data)

    def stop(self):
        with self.lock:
            run = self.run
            if run and run.active:
                run.status = "stopping"
                run.stop.set()
            return self.state()

    def close(self):
        self.stop()
        if self.run and self.run.thread:
            self.run.thread.join()

    def checkpoint(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".scan-checkpoint-", dir=self.root) as work:
            name = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
            target = Path(work) / name
            target.mkdir()
            with self.lock:
                run = self.run
                if not run or run.status != "recording" or run.loading_history or not run.grid.revision or not run.log_size:
                    raise RuntimeError("收到有效激光并生成地图后才能保存检查点")
                if run.slam.resume_seed is not None:
                    raise RuntimeError("续扫起点尚未与原图匹配")
                run.grid.save(target)
                length, source = run.log_size, run.root / "rosbridge.jsonl"
                manifest = {"id": name, "status": "sealed", "finished": time.time(), "checkpoint_from": run.root.name,
                    "settings": run.settings.copy(),
                    "continued_from": run.continued_from, "resume_pose": run.resume_pose,
                    "occupancy_grid": {**run.grid.geometry(), "frame": "slam_map", "image": "map.png", "metadata": "map.yaml"}}
                with (target / "slam_trajectory.jsonl").open("w", encoding="utf-8") as trajectory:
                    for frame in run.slam.keyframes:
                        trajectory.write(json.dumps({"timestamp": frame.stamp, "slam_pose": frame.pose.tolist(),
                                                     "odom_pose": frame.odom.tolist()}) + "\n")
                if run.continued_from:
                    self.archives.inherit_edits(run.continued_from, target, run.grid.geometry())
                run.export_marks(target)
            with source.open("rb") as raw, (target / "rosbridge.jsonl").open("wb") as log:
                while length:
                    chunk = raw.read(min(length, 1024**2))
                    if not chunk:
                        raise OSError("检查点所需的激光记录不完整")
                    log.write(chunk)
                    length -= len(chunk)
            (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            os.rename(target, self.root / name)
            return {"id": name}

    def preview(self):
        with self.lock:
            return self.run.preview if self.run else None

    def grid_preview(self, name, revision):
        with self.lock:
            run = self.run
            if run is None or run.loading_history or name != run.root.name or run.grid.revision != revision:
                return None
            return run.grid.preview()

    def file(self, name, filename):
        path = self.root / name
        if (self.boxfusion and filename in ("zmq_scene_graph.json", "zmq_scene_graph.archive.json")
                and self.boxfusion.state(path)["status"] == "completed"):
            return self.boxfusion.result_dir(path) / filename
        if filename not in ("manifest.json", "rosbridge.jsonl", "metadata.jsonl", "map.png", "map.yaml",
                            "slam_trajectory.jsonl", "quality.jsonl"):
            return None
        if not (path / "manifest.json").is_file():
            return None
        return (path / "received_frames" if filename == "metadata.jsonl" else path) / filename

    def submit_boxfusion(self, name):
        if self.boxfusion is None:
            raise ValueError("工作台尚未配置 BoxFusion")
        batch = self.root / name
        with self.lock:
            job = self.boxfusion.submit(batch)
            if self.run and self.run.root == batch:
                self.run.boxfusion_submit_error = ""
            self.last_boxfusion = batch
            return job

    def record(self, run, connect, read_timeout, history=()):
        camera = None
        error = ""
        try:
            with (run.root / "rosbridge.jsonl").open("wb", buffering=0) as output:
                if history:
                    run.replay(history)
                    with self.lock:
                        run.loading_history = False
                connection = connect(self.bridge_url, timeout=4)
                try:
                    for topic, kind in TOPICS.items():
                        connection.send(json.dumps({"op": "subscribe", "topic": topic,
                                                    "type": kind, "queue_length": 10}))
                    connection.settimeout(.6)
                    with self.lock:
                        if not run.stop.is_set():
                            run.status = "recording"
                    if run.camera_available or self.rgbd:
                        from jaka_robot.mapping.capture_quality import Monitor
                        run.monitor = Monitor(run,self.lock)
                        run.monitor.thread.start()
                        camera = threading.Thread(target=self.capture, args=(run,))
                        camera.start()
                    while not run.stop.is_set():
                        try:
                            raw = connection.recv()
                        except read_timeout:
                            continue
                        if not raw:
                            raise RuntimeError("底盘数据连接已断开")
                        data = json.loads(raw)
                        topic = data.get("topic")
                        if data.get("op") != "publish" or topic not in TOPICS:
                            continue
                        raw = raw if isinstance(raw, str) else raw.decode("utf-8")
                        with self.lock:
                            output.write(('{"received_at":%.6f,"rosbridge":%s}\n' %
                                          (time.time(), raw.replace("\r", "").replace("\n", ""))).encode("utf-8"))
                            run.log_size = output.tell()
                            try:
                                run.update(topic, data["msg"])
                            except (ValueError, TypeError, KeyError, OverflowError):
                                continue
                finally:
                    connection.shutdown()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            run.stop.set()
            if camera:
                camera.join()
            if run.monitor:
                run.monitor.finish()
            if self.rgbd:
                self.stop_video(run, sealing=True)
            self.collector.release_camera(run.root.name)
            with self.lock:
                run.loading_history = False
                if not error and run.slam.resume_seed is not None:
                    error = "没有在续扫起点匹配到原地图，请核对位置与朝向"
                run.error = error
                run.status = "error" if error else "sealed"
                run.finished = time.time()
                if run.grid.revision:
                    try:
                        run.grid.save(run.root)
                        if not error and run.continued_from:
                            self.archives.inherit_edits(run.continued_from, run.root, run.grid.geometry())
                        run.export_marks(run.root)
                        run.map_saved = True
                        with (run.root / "slam_trajectory.jsonl").open("w", encoding="utf-8") as output:
                            for frame in run.slam.keyframes:
                                output.write(json.dumps({"timestamp": frame.stamp, "slam_pose": frame.pose.tolist(),
                                                         "odom_pose": frame.odom.tolist()}) + "\n")
                        run.trajectory_saved = True
                    except (OSError, ValueError) as exc:
                        run.error = "占据地图保存失败：" + str(exc)
                        run.status = "error"
                manifest = {
                    **run.summary(), "schema": "jaka-mapping-acquisition-v1",
                    "lidar_log": "rosbridge.jsonl", "rgbd_folder": "received_frames",
                    "rgbd_pose_frame": "chassis_reported_map",
                    "slam_trajectory": "slam_trajectory.jsonl" if run.trajectory_saved else None,
                    "occupancy_grid": {**run.grid.geometry(), "frame": "slam_map",
                                       "image": "map.png", "metadata": "map.yaml"} if run.map_saved else None,
                    "slam_optimized": run.slam.closures > 0, "scene_graph_generated": False,
                }
                try:
                    pending = run.root / "manifest.tmp"
                    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
                    pending.replace(run.root / "manifest.json")
                    run.manifest_written = True
                except OSError as exc:
                    run.error = f"封存失败：{exc}"
                    run.status = "error"
            if (self.boxfusion and run.status == "sealed" and run.trajectory_saved
                    and run.manifest_written and run.photos):
                try:
                    self.submit_boxfusion(run.root.name)
                except (OSError, ValueError, RuntimeError) as exc:
                    with self.lock:
                        run.boxfusion_submit_error = str(exc)

    def capture(self, run):
        last_pose = None
        backoff = 0
        interval = run.settings["capture_interval_s"] if run.settings.get("capture_mode") == "interval" else None
        next_capture = None
        while not run.stop.wait(.2):
            if self.rgbd:
                self.video_tick(run)
                available = self.camera_available()
                with self.lock:
                    run.camera_available = available
            with self.lock:
                if not run.camera_available:
                    continue
                position = run.position
                now = time.monotonic()
                if not position or now - run.last_odom >= 4:
                    continue
                force = run.manual.is_set()
                due = last_pose is None
                if interval is not None:
                    due = next_capture is None or now >= next_capture
                elif last_pose is not None:
                    distance = math.dist(position[:2], last_pose[:2])
                    turn = abs(math.remainder(position[2] - last_pose[2], math.tau))
                    due = (distance >= run.settings["distance_m"] or
                           math.degrees(turn) >= run.settings["turn_deg"])
                if not force and (not run.settings["auto_capture"] or not due or now < backoff):
                    continue
                run.manual.clear()
                run.camera_busy = True
            try:
                result = self.collector.request("sample", owner=run.root.name)
                with self.lock:
                    run.preview = result["jpeg"]
                    run.photos += 1
                    if run.monitor:
                        run.monitor.event.set()
                    run.camera_error = ""
                last_pose = position
            except (OSError, ValueError, RuntimeError) as exc:
                with self.lock:
                    run.camera_error = str(exc)
            finally:
                finished = time.monotonic()
                if interval is None:
                    backoff = finished + 1.2
                elif run.settings["auto_capture"]:
                    if next_capture is None:
                        next_capture = now
                    if next_capture <= finished:
                        # Keep the schedule and skip slots that passed while saving.
                        next_capture += (math.floor((finished - next_capture) / interval) + 1) * interval
                with self.lock:
                    run.camera_busy = False

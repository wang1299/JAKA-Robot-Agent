"""Manual step state machine and the original received_frames file contract."""

import hashlib
import json
import logging
import math
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from jaka_robot.mapping.agent_interlock import agent_state


FRAME_KEYS = ("frame_id", "timestamp", "rgb_path", "depth_path", "pose_4x4", "chassis_xyz")
MEDIA = {"rgb": ("rgb", ".jpg", "image/jpeg"),
         "depth": ("depth", ".png", "image/png"),
         "preview": ("depth_preview", ".jpg", "image/jpeg")}
IDLE = ("idle", "stopped")
MOVES = ("forward", "left", "right")
LOG = logging.getLogger("rgbd_step.motion")


class StoppedOutsideTarget(RuntimeError):
    """The chassis has already stopped, but the commanded pose was not reached."""


class CommandRejected(RuntimeError):
    """The controller responded and declined the command."""


def read_status(opener, url):
    with opener.open(url, timeout=1) as response:
        data = json.load(response)
    if data.get("status") not in ("OK", "SUCCEEDED"):
        raise RuntimeError("底盘状态接口未确认成功")
    return data["results"]


def chassis_pose(status):
    pose = status["current_pose"]
    xyz = tuple(float(pose[key]) for key in ("x", "y", "theta"))
    if not all(math.isfinite(value) for value in xyz):
        raise ValueError("底盘位姿包含无效数值")
    stamp = status.get("ts")
    if type(stamp) not in (int, float) or not -.005 <= time.time() - stamp <= .2:
        raise ValueError("底盘没有提供新鲜的测量时间")
    return xyz, stamp


class Chassis:
    def __init__(self, status_url, agent_port=8080):
        endpoint = urlsplit(status_url)
        self.base = f"{endpoint.scheme}://{endpoint.netloc}"
        self.status_url = status_url
        self.opener = build_opener(ProxyHandler({}))
        self.agent_port = agent_port

    def status(self):
        return read_status(self.opener, self.status_url)

    def check_exclusive_control(self):
        if agent_state(self.agent_port, self.opener) == "busy":
            raise RuntimeError("Agent 正在使用底盘，请结束它的任务后再移动")

    def origin(self):
        self.check_exclusive_control()
        status = self.status()
        if status.get("estop_state") not in (False, 0, "false", "0"):
            raise RuntimeError("底盘急停状态未解除")
        if status.get("running_status") not in IDLE or status.get("move_status") == "running":
            raise RuntimeError("底盘仍在运行，请停稳后再移动")
        return chassis_pose(status)[0], status.get("current_floor")

    def command(self, path):
        with self.opener.open(self.base + path, timeout=3) as response:
            data = json.load(response)
        if data.get("status") not in ("OK", "SUCCEEDED"):
            raise CommandRejected(f"底盘拒绝命令：{data.get('error_message') or data.get('status')}")

    def move(self, target, floor, stopped):
        started = time.monotonic()
        if stopped.is_set():
            raise RuntimeError("本次移动已取消")
        before = self.status()
        start_pose, start_stamp = chassis_pose(before)
        if (before.get("running_status") not in IDLE or before.get("move_status") == "running"
                or before.get("estop_state") not in (False, 0, "false", "0")
                or before.get("current_floor") != floor):
            raise RuntimeError("下发移动前底盘状态已变化，请确认停稳后再试")
        if stopped.is_set():
            raise RuntimeError("本次移动已取消")
        coordinates = ",".join(f"{value:.6f}" for value in target)
        observed_motion = False
        settled_since = None
        try:
            self.command(f"/api/move?location={coordinates}&distance_tolerance=0.005&theta_tolerance=0.01")
            LOG.info("move accepted origin=%s target=%s floor=%s", start_pose, target, floor)
            while time.monotonic() - started < 90:
                if stopped.wait(.12):
                    raise RuntimeError("本次移动已取消")
                status = self.status()
                if status.get("estop_state") not in (False, 0, "false", "0"):
                    raise RuntimeError("移动过程中触发了底盘急停")
                if status.get("current_floor") != floor:
                    raise RuntimeError("移动期间底盘楼层发生变化")
                measured, stamp = chassis_pose(status)
                if stamp <= start_stamp:
                    continue
                distance, angle = pose_error(measured, target)
                travelled, rotated = pose_error(measured, start_pose)
                move = status.get("move_status")
                idle = status.get("running_status") in IDLE
                observed_motion |= not idle or move == "running" or travelled > .01 or rotated > .02
                reached = distance <= .02 and angle <= .035
                # The chassis can report success after settling a few cm away.
                if move == "succeeded":
                    reached = distance <= .05 and angle <= .07
                if idle and move in ("idle", "stopped", "succeeded"):
                    target_changed = bool(status.get("move_target")) and status.get("move_target") != before.get("move_target")
                    if reached and (observed_motion or target_changed):
                        LOG.info("move completed status=%s error_m=%.3f error_deg=%.2f", move, distance, math.degrees(angle))
                        return
                    now = time.monotonic()
                    if observed_motion:
                        settled_since = now if settled_since is None else settled_since
                        if now - settled_since >= 1.2:
                            raise StoppedOutsideTarget(
                                f"底盘已停稳，距目标仍差 {distance * 100:.1f} 厘米、{math.degrees(angle):.1f}°，本次未采集")
                    elif now - started >= 6:
                        raise RuntimeError("底盘未开始本次移动，请检查目标是否可达")
                else:
                    settled_since = None
                if time.monotonic() - started > .5 and idle and move in ("failed", "canceled"):
                    raise RuntimeError(f"底盘移动结束，状态 {move}")
            raise TimeoutError("底盘移动超时")
        except (CommandRejected, StoppedOutsideTarget):
            raise
        except Exception as error:
            try:
                self.command("/api/move/cancel")
            except Exception as cancel_error:
                raise RuntimeError(f"{error}；无法确认取消移动，请检查底盘状态") from cancel_error
            raise


def pose_error(actual, target):
    distance = math.hypot(actual[0] - target[0], actual[1] - target[1])
    angle = abs((actual[2] - target[2] + math.pi) % (2 * math.pi) - math.pi)
    return distance, angle


def target_pose(origin, action, forward, turn):
    x, y, yaw = origin
    if action == "forward":
        return x + forward * math.cos(yaw), y + forward * math.sin(yaw), yaw
    if action == "left":
        return x, y, yaw + turn
    if action == "right":
        return x, y, yaw - turn
    raise ValueError("未知移动方向")


class Dataset:
    def __init__(self, root):
        self.root = root.resolve()
        self.metadata = self.root / "metadata.jsonl"
        self.pending_clear = self.root / ".clear-records.jsonl"
        self.evidence = self.root / "evidence"
        for folder, _, _ in MEDIA.values():
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        self.evidence.mkdir(exist_ok=True)

    def rows(self):
        try:
            source = self.metadata.open(encoding="utf-8")
        except FileNotFoundError:
            return []
        with source:
            return [json.loads(line) for line in source if line.strip()]

    def clear_snapshot(self):
        pending = self.pending_clear.exists()
        index = self.pending_clear if pending else self.metadata
        try:
            raw = index.read_bytes()
        except FileNotFoundError:
            raw = b""
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        return rows, hashlib.sha256(raw).hexdigest(), pending

    def delete_confirmed_rows(self, rows, pending):
        if not rows and not pending:
            return
        if pending and self.metadata.exists():
            raise ValueError("发现新的采集索引和未完成的清理，请核对数据目录")
        for folder in ("rgb", "depth", "depth_preview", "evidence"):
            directory = self.root / folder
            if directory.resolve() != directory:
                raise ValueError(f"采集子目录指向其他位置：{folder}")
        paths = set()
        for row in rows:
            for kind in ("rgb", "depth"):
                source = Path(row[kind + "_path"].replace("\\", "/"))
                suffix = MEDIA[kind][1]
                if source.parent.name != kind or source.suffix.lower() != suffix or not source.stem:
                    raise ValueError("索引中的图像路径异常，清理已中止")
                paths.add(self.root / kind / source.name)
                if kind == "rgb":
                    paths.add(self.root / "depth_preview" / (source.stem + ".jpg"))
                    paths.add(self.evidence / (source.stem + ".json"))
        if not pending:
            # Atomic handover: readers see an empty dataset and the journal survives a restart.
            self.metadata.replace(self.pending_clear)
        for path in paths:
            path.unlink(missing_ok=True)
        self.pending_clear.unlink()

    def save(self, work, sample, *, exposure_timestamp=None):
        if self.pending_clear.exists():
            raise ValueError("上次清理尚未完成，请在采集记录中继续清理")
        rows = self.rows()
        saved_at = time.time()
        stamp = saved_at if exposure_timestamp is None else exposure_timestamp
        if not math.isfinite(stamp):
            raise ValueError("图像曝光时间无效")
        # A second browser can save an earlier exposure after a newer one.
        # Frame IDs follow save order; timestamps and poses belong to the exposure.
        if exposure_timestamp is None and rows and stamp <= rows[-1]["timestamp"]:
            raise RuntimeError("这帧时间早于或等于上一组，请重新取景")
        stem = f"{stamp:.6f}"
        base = self.root.name
        row = dict(frame_id=rows[-1]["frame_id"] + 1 if rows else 0, timestamp=stamp,
                   rgb_path=f"{base}/rgb/{stem}.jpg", depth_path=f"{base}/depth/{stem}.png",
                   pose_4x4=sample["pose_4x4"], chassis_xyz=sample["chassis_xyz"])
        finals = {self.root / folder / (stem + suffix): work / (name + suffix)
                  for name, (folder, suffix, _) in MEDIA.items()}
        evidence = work / "evidence.json"
        evidence.write_text(json.dumps({**sample, "frame_id":row["frame_id"], "saved_at":saved_at},
                                       ensure_ascii=False, allow_nan=False), encoding="utf-8")
        finals[self.evidence / (stem + ".json")] = evidence
        created = []
        try:
            if any(path.exists() for path in finals):
                raise RuntimeError("这个保存时间已有文件，请重试")
            for target, source in finals.items():
                # Preserve pending files so a disk error still allows save/skip.
                os.link(source, target)
                created.append(target)
                with source.open("r+b") as stream:
                    os.fsync(stream.fileno())
            next_metadata = work / "metadata.jsonl"
            with next_metadata.open("w", encoding="utf-8") as output:
                for item in [*rows, row]:
                    output.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(next_metadata, self.metadata)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        return row

    def frame_path(self, row, name):
        stem = Path(row["rgb_path"]).stem
        folder, suffix, _ = MEDIA[name]
        return self.root / folder / (stem + suffix)

    def evidence_for(self, row):
        path = self.evidence / (Path(row["rgb_path"]).stem + ".json")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}


class StepSession:
    def __init__(self, dataset, chassis, sample, live, forward=.5, turn=math.pi / 3):
        self.dataset = dataset
        self.chassis = chassis
        self.sample = sample
        self.live = live
        self.forward = forward
        self.turn = turn
        self.lock = threading.Lock()
        self.transition = threading.Lock()
        self.stopped = threading.Event()
        self.token = secrets.token_urlsafe(24)
        self.phase = "idle"
        self.previous = None
        self.pending = None
        self.live_wanted = False

    def discard(self):
        pending, self.pending = self.pending, None
        self.previous = None
        if pending is not None:
            pending[0].cleanup()

    def preview(self, enable):
        if enable and self.pending is not None:
            raise RuntimeError("请先处理待保存的采集组")
        if enable:
            self.live.start()
        else:
            self.live.stop()
        self.live_wanted = enable

    def stage(self):
        self.phase = "capturing"
        self.live.stop()
        work = tempfile.TemporaryDirectory(prefix=".pending-", dir=self.dataset.root)
        try:
            packet = self.sample(Path(work.name))
            if self.stopped.is_set():
                raise RuntimeError("已取消本轮采集")
        except Exception:
            work.cleanup()
            raise
        self.pending = work, packet

    def run(self, action):
        with self.transition:
            if not self.lock.acquire(blocking=False):
                raise RuntimeError("正在执行上一项操作")
            self.stopped.clear()
        try:
            if action in ("live-on", "live-off"):
                self.preview(action == "live-on")
                return {}
            if action in MOVES or action == "sample":
                if self.pending is not None:
                    raise RuntimeError("请先保存、撤回或跳过当前组")
                if action in MOVES:
                    self.phase = "moving"
                    pose, floor = self.chassis.origin()
                    self.chassis.move(target_pose(pose, action, self.forward, self.turn), floor, self.stopped)
                    self.previous = pose, floor
                self.stage()
                return {}
            if action in ("save", "skip", "undo") and self.pending is None:
                if action != "undo" or self.previous is None:
                    raise RuntimeError("当前没有待处理的采集组")
            if action == "save":
                work, sample = self.pending
                record = self.dataset.save(Path(work.name), sample)
                self.discard()
                return {"frame_id": record["frame_id"]}
            if action == "undo":
                if self.previous is None:
                    raise RuntimeError("这次采集没有移动步骤")
                self.phase = "returning"
                goal, floor = self.previous
                _, current_floor = self.chassis.origin()
                if current_floor != floor:
                    raise RuntimeError("底盘当前楼层与上一步不同")
                self.chassis.move(goal, floor, self.stopped)
            if action in ("skip", "undo", "stop"):
                self.discard()
                return {}
            raise ValueError("未知采集操作")
        finally:
            with self.transition:
                try:
                    if self.stopped.is_set():
                        self.discard()
                        self.live_wanted = False
                        self.live.stop()
                    self.phase = "review" if self.pending is not None else "idle"
                    if self.phase == "idle" and self.live_wanted and not self.live.active:
                        try:
                            self.live.start()
                        except (OSError, RuntimeError):
                            self.live_wanted = False
                finally:
                    self.lock.release()

    def stop(self):
        with self.transition:
            self.stopped.set()
            if self.lock.acquire(blocking=False):
                try:
                    self.discard()
                    self.preview(False)
                    self.phase = "idle"
                finally:
                    self.lock.release()

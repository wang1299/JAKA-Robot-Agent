"""Task lifecycle, control interlocks, recording and execution."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from contextvars import copy_context
from types import SimpleNamespace

from jaka_robot.agent.map_tools import MapEvidence
from jaka_robot.agent.memory import validate_map_update_settings
from jaka_robot.agent.routing import _find_object_candidates
from jaka_robot.agent.runner import ToolInputError
from jaka_robot.agent.runtime import (
    TaskCancelled,
    TaskDriver,
    cancellation_scope,
    check_cancelled,
    guarded_call,
)
from jaka_robot.agent.skills import prepare_skill
from jaka_robot.navigation.manual_drive import ManualDrive
from jaka_robot.perception.journal import evidence, perception_scope
from jaka_robot.scene_graph.names import CATEGORY_ZH_MAP
from jaka_robot.web.common import (
    FIND_SNAPSHOT_CONFIRM_FRAMES,
    FIND_SNAPSHOT_INTERVAL_SECONDS,
    FIND_SNAPSHOT_MAX_ERRORS,
    HEAD_CAMERA_SN,
    HERE,
    LOGGER,
    PATROL_POSE_DISTANCE_TOLERANCE_M,
    PATROL_POSE_THETA_TOLERANCE_RAD,
    TASK_VIDEO_ENABLED,
    TASK_VIDEO_FPS,
    TASK_VIDEO_MAX_WIDTH,
    TRACK_HISTORY_PATH,
    VIDEO_DIR,
    WELCOME_AFFIRMATIVE_WORDS,
    WELCOME_NEGATIVE_WORDS,
    WELCOME_SNAPSHOT_INTERVAL_SECONDS,
    _ensure_explicit_observation_steps,
    _fallback_clarification,
    _log_exception,
    _step_target_ids,
)


# ======================================================================
#  机器人任务状态机: Qwen 规划 → 人工确认 → 后台确定性执行
# ======================================================================
class TaskVideoRecorder:
    """任务旁路录像器：失败只记日志，不影响导航、观察和寻物主流程。"""

    def __init__(self, task_id: str, driver, fps: float = TASK_VIDEO_FPS, max_width: int = TASK_VIDEO_MAX_WIDTH, archive=None, media_scope=None, perception=None):
        self.task_id = task_id
        self.driver = driver
        self.fps = float(fps)
        self.max_width = int(max_width)
        self.video_id = uuid.uuid4().hex
        self.path = VIDEO_DIR / f"{self.video_id}.mp4"
        self.url = f"/videos/{self.video_id}.mp4"
        self.archive = archive
        self.perception = perception
        self.perception_identity = {**(media_scope or {}), 'task_id': task_id}
        if archive and media_scope:
            self.path = archive.allocate(self.url, media_scope['conversation_id'], media_scope['turn_id'],
                                         'videos', task_id, {'fps':self.fps})
        self.started_at = None
        self.finished_at = None
        self.frame_count = 0
        self.error = None
        self._stop = threading.Event()
        self._pause_requested = threading.Event()
        self._paused = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"TaskVideo-{self.video_id[:8]}")
        self._thread.start()

    def request_stop(self):
        self._stop.set()
        self._pause_requested.clear()

    def stop(self, timeout=None):
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def pause(self, timeout=5.0):
        """等待录像线程退出相机抓帧区，供到点转向和正式拍照独占相机。"""
        thread = self._thread
        if thread is None or not thread.is_alive():
            return True
        if not self._pause_requested.is_set():
            self._paused.clear()
        self._pause_requested.set()
        return self._paused.wait(timeout=max(0.1, float(timeout)))

    def resume(self, timeout=2.0):
        self._pause_requested.clear()
        deadline = time.monotonic() + max(0.1, float(timeout))
        while self._paused.is_set() and self._thread is not None and self._thread.is_alive():
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)

    def snapshot(self):
        return {
            "id": self.video_id,
            "url": self.url,
            "path": str(self.path),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "frame_count": self.frame_count,
            "error": self.error,
        }

    def _run(self):
        with perception_scope(self.perception, **self.perception_identity):
            evidence('video_started', owner='video')
            try:
                self._run_recording()
            finally:
                evidence('video_stopped', owner='video', frames=self.frame_count,
                         reason=self.error, state='failed' if self.error else 'stopped')

    def _run_recording(self):
        writer = None
        try:
            import cv2

            interval = 1.0 / max(0.5, self.fps)
            while not self._stop.is_set():
                if self._pause_requested.is_set():
                    self._paused.set()
                    evidence('video_paused', owner='video', action='录像线程已退出相机读取区，允许正式观察使用相机')
                    while self._pause_requested.is_set() and not self._stop.is_set():
                        self._stop.wait(0.05)
                    self._paused.clear()
                    if not self._stop.is_set():
                        evidence('video_resumed', owner='video', action='录像线程已恢复共享相机读取')
                    continue
                started = time.time()
                if not hasattr(self.driver, "grab_color_frame"):
                    self.error = "driver has no grab_color_frame"
                    return
                frame = self.driver.grab_color_frame()
                if self._stop.is_set():
                    break
                if frame is None:
                    time.sleep(interval)
                    continue
                height, width = frame.shape[:2]
                if width > self.max_width:
                    scale = self.max_width / float(width)
                    width = self.max_width
                    height = max(1, round(height * scale))
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
                    if not writer.isOpened():
                        self.error = "cv2.VideoWriter open failed"
                        return
                    LOGGER.info("[video] recording started task_id=%r path=%s fps=%.1f size=%dx%d",
                                self.task_id, self.path, self.fps, width, height)
                writer.write(frame)
                self.frame_count += 1
                delay = interval - (time.time() - started)
                if delay > 0:
                    self._stop.wait(delay)
        except Exception as exc:
            if not isinstance(exc, TaskCancelled):
                self.error = str(exc)
                _log_exception("[video] recording failed", exc, include_traceback=True, task_id=self.task_id)
        finally:
            self.finished_at = time.time()
            self._paused.set()
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            LOGGER.info("[video] recording stopped task_id=%r path=%s frames=%d error=%r",
                        self.task_id, self.path, self.frame_count, self.error)
            if self.archive:
                try:
                    self.archive.record(self.url, status='failed' if self.error else 'finished',
                                        started_at=self.started_at,finished_at=self.finished_at,
                                        frame_count=self.frame_count,error=self.error)
                except Exception:
                    LOGGER.exception('[media] video index update failed')


class TaskSafetyError(RuntimeError):
    """An expected execution blocker, not an internal HTTP server failure."""


def _estop_flag(value):
    """Normalize documented boolean encodings; missing/invalid is not safe."""
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "0", "1"):
        return value.strip().lower() in ("true", "1")
    return None


class RobotTaskManager:
    """维护唯一活动任务; 所有可变状态通过 lock 快照给网页轮询。"""

    def __init__(self, web_state):
        self.web = web_state
        self.lock = threading.RLock()
        self.task = None
        self.thread = None
        self.driver = None
        self.chassis_status_lock = threading.Lock()
        self.manual_drive = None
        self.hardware_driver = None
        self._capture_workers = []
        self.video_recorder = None
        self.mock_pose = [0.0, 0.0, 0.0]
        self.track = []
        self.track_started_at = time.time()
        self.saved_tracks = self._load_saved_tracks()

    def _load_saved_tracks(self):
        try:
            value = json.loads(TRACK_HISTORY_PATH.read_text(encoding="utf-8"))
            tracks = value.get("tracks", []) if isinstance(value, dict) else value
            if not isinstance(tracks, list):
                return []
            return [track for track in tracks if isinstance(track, dict) and isinstance(track.get("points"), list)][:20]
        except FileNotFoundError:
            return []
        except Exception as exc:
            print(f"[track] 忽略无效轨迹文件: {exc}")
            return []

    def _save_tracks_file(self):
        temp = TRACK_HISTORY_PATH.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"tracks": self.saved_tracks}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(TRACK_HISTORY_PATH)

    @staticmethod
    def _clean_track(points):
        cleaned = []
        for point in points:
            try:
                current = [float(point[0]), float(point[1]), float(point[2] if len(point) > 2 else 0.0)]
            except (TypeError, ValueError, IndexError):
                continue
            if not all(math.isfinite(value) for value in current):
                continue
            if cleaned:
                distance = math.hypot(current[0] - cleaned[-1][0], current[1] - cleaned[-1][1])
                angle = abs((current[2] - cleaned[-1][2] + math.pi) % (2 * math.pi) - math.pi)
                if distance < 0.02 and angle < math.radians(3):
                    continue
            cleaned.append(current)
        return cleaned

    def tracks_snapshot(self):
        with self.lock:
            return {
                "tracks": copy.deepcopy(self.saved_tracks),
                "current_points": len(self._clean_track(self.track)),
            }

    def save_current_track(self, name=""):
        with self.lock:
            points = self._clean_track(self.track)
            if len(points) < 2:
                raise ValueError("当前轨迹有效点不足，机器人移动后再保存")
            distance = sum(
                math.hypot(right[0] - left[0], right[1] - left[1])
                for left, right in zip(points, points[1:])
            )
            created_at = time.time()
            item = {
                "id": uuid.uuid4().hex,
                "name": str(name or time.strftime("轨迹 %m-%d %H:%M", time.localtime(created_at)))[:40],
                "created_at": created_at,
                "map_name": self.web.graph_snapshot().get("name"),
                "point_count": len(points),
                "distance_m": round(distance, 3),
                "points": points,
            }
            self.saved_tracks.insert(0, item)
            self.saved_tracks = self.saved_tracks[:20]
            self._save_tracks_file()
            self.track = []
            self.track_started_at = time.time()
            return copy.deepcopy(item)

    def delete_saved_track(self, track_id):
        with self.lock:
            before = len(self.saved_tracks)
            self.saved_tracks = [track for track in self.saved_tracks if str(track.get("id")) != str(track_id)]
            if len(self.saved_tracks) == before:
                raise ValueError("轨迹不存在")
            self._save_tracks_file()
            return self.tracks_snapshot()

    def clear_current_track(self):
        with self.lock:
            self.track = []
            self.track_started_at = time.time()
            return self.tracks_snapshot()

    def snapshot(self):
        with self.lock:
            task = copy.deepcopy(self.task)
            recorder = self.video_recorder
        if task is not None and recorder is not None:
            task["video"] = recorder.snapshot()
        return task

    def _update(self, **values):
        with self.lock:
            if self.task is not None:
                if self.task.get("cancel_requested"):
                    # Only worker cleanup may acknowledge completed cancellation.
                    values.pop("finished_at", None)
                    values["status"] = "canceling"
                self.task.update(values)
                self._persist_task()

    def _update_step(self, index, **values):
        with self.lock:
            if self.task is not None and 0 <= index < len(self.task["steps"]):
                self.task["steps"][index].update(values)
                self._persist_task()

    def _persist_task(self):
        store = getattr(self.web, 'conversation_store', None)
        if store and self.task and self.task.get('conversation_id'):
            if self.task.get('status') == 'planned' and not self.task.get('map_snapshot'):
                self.task['map_snapshot'] = self.web.graph_snapshot().get('snapshot')
            store.task(copy.deepcopy(self.task))
            archive = getattr(self.web, 'media_archive', None)
            if archive:
                archive.task_record(self.task)

    def bind_conversation(self, task_id, conversation_id, turn_id=None):
        with self.lock:
            if not self.task or self.task['id'] != task_id:
                raise ValueError('任务已经变化，请重新规划')
            if self.task.get('conversation_id') not in (None, conversation_id):
                raise ValueError('任务不能转移到其他会话')
            if turn_id and self.task.get('turn_id') not in (None, turn_id):
                raise ValueError('任务不能转移到其他轮对话')
            self.task['conversation_id'] = conversation_id
            self.task['turn_id'] = turn_id or self.task.get('turn_id') or task_id
            self._persist_task()
            return copy.deepcopy(self.task)

    def _media_scope(self):
        check_cancelled()
        task = self.snapshot() or {}
        if task.get('conversation_id') and task.get('turn_id'):
            return {key:task[key] for key in ('conversation_id','turn_id')} | {'task_id':task['id']}
        return None

    def _capture_path(self, capture_id, kind='observations', **metadata):
        if getattr(self.web, 'media_archive', None):
            return self.web.new_capture_path(capture_id, self._media_scope(), kind, metadata)
        return self.web.capture_path(capture_id)

    def _capture(self, kind='observations', **metadata):
        if getattr(self.web, 'media_archive', None):
            return self.web.capture(media_scope=self._media_scope(), kind=kind, metadata=metadata)
        return self.web.capture()

    def _record_capture(self, capture_id, **metadata):
        archive = getattr(self.web, 'media_archive', None)
        if archive:
            archive.record(f'/captures/{capture_id}.jpg', **metadata)

    def _objects(self):
        return self.web.graph_snapshot()["objects"]

    def _mock_plan(self, instruction: str, objects: list) -> dict:
        """仅 --mock 使用的界面测试计划; 真机模式始终由 Qwen plan_task 生成。"""
        valid_ids = {obj["ann_id"] for obj in objects}
        explicit_ids = [
            int(value)
            for value in re.findall(r"(?:ann_id\s*[=:：]\s*|#|编号\s*)(\d+)", instruction, re.I)
            if int(value) in valid_ids
        ]
        mentioned = list(dict.fromkeys(explicit_ids))
        if not mentioned:
            for obj in objects:
                names = [obj.get("category_zh", ""), obj.get("category", ""), str(obj.get("ann_id"))]
                if any(name and name in instruction for name in names):
                    mentioned.append(obj["ann_id"])
        if not mentioned:
            mentioned = [objects[0]["ann_id"]]
        observe = any(word in instruction for word in ("看", "观察", "状态", "检查", "寻找", "找"))
        patrol = any(word in instruction.lower() for word in ("巡视", "巡逻", "patrol")) and len(mentioned) >= 2
        need_return = False  # Mock text is not an authorization to append travel.
        steps = []
        if patrol:
            steps.append({
                "type": "patrol", "target_ann_ids": mentioned, "count": -1,
                "reason": "循环拍照并对比各点位是否出现环境变化",
            })
        else:
            for ann_id in mentioned:
                steps.append({"type": "navigate", "target_ann_id": ann_id, "use_viewpoint": False, "reason": "前往目标"})
                if observe:
                    steps.append({"type": "observe", "target_ann_id": ann_id, "question": instruction, "fine_adjust": False})
        if need_return:
            steps.append({"type": "return"})
        return {"understanding": instruction, "steps": steps, "need_return": need_return}

    def plan(self, instruction: str) -> dict:
        if getattr(self.web, "mapping", None) and self.web.mapping.is_busy():
            raise RuntimeError("机器人正在执行自动建图，请先停止建图任务")
        with self.lock:
            if self.is_busy():
                raise RuntimeError("已有任务正在执行，请先停止当前任务")
        graph = self.web.graph_snapshot()
        objects = graph["objects"]
        if self.web.mock:
            plan = self._mock_plan(instruction, objects)
        else:
            from jaka_robot.agent.planner import plan_task

            plan = plan_task(instruction, objects)
        LOGGER.info(
            "[plan] generated instruction=%r map=%r plan=%s",
            instruction,
            graph.get("name"),
            json.dumps(plan, ensure_ascii=False, separators=(",", ":")),
        )
        if _ensure_explicit_observation_steps(plan, instruction):
            LOGGER.warning(
                "[plan] model omitted observe; repaired explicit observation step instruction=%r plan=%s",
                instruction,
                json.dumps(plan, ensure_ascii=False, separators=(",", ":")),
            )
        clarification = _fallback_clarification(instruction, plan, objects)
        if clarification:
            candidate_ids = list(dict.fromkeys(clarification.get("candidate_ann_ids") or []))
            candidates = []
            for ann_id in candidate_ids:
                obj = next((value for value in objects if value["ann_id"] == ann_id), None)
                if not obj:
                    continue
                xy = obj.get("nav_xy") or obj["floor_xy"]
                candidates.append({
                    "ann_id": ann_id,
                    "name": obj.get("category_zh") or obj.get("category") or f"目标{ann_id}",
                    "position": obj.get("position") or "",
                    "x": float(xy[0]),
                    "y": float(xy[1]),
                })
            if len(candidates) < 2:
                raise RuntimeError("目标澄清候选不足，请重新描述目标")
            task = {
                "id": uuid.uuid4().hex,
                "instruction": instruction,
                "understanding": plan.get("understanding") or clarification.get("question"),
                "status": "needs_clarification",
                "created_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "current_step": None,
                "steps": [],
                "plan": plan,
                "route_points": [],
                "observations": [],
                "logs": [],
                "error": None,
                "cancel_requested": False,
                "map_name": graph["name"],
                "map_snapshot": graph.get('snapshot') or MapEvidence(graph).version,
                "clarification": {
                    "question": str(clarification.get("question") or "请选择具体目标"),
                    "candidate_ann_ids": [value["ann_id"] for value in candidates],
                },
                "candidates": candidates,
            }
            with self.lock:
                self.task = task
            return copy.deepcopy(task)
        return self._publish_plan(instruction, graph, plan)

    def _publish_plan(self, instruction, graph, plan):
        """Shared pending-task builder; never starts the robot."""
        objects = graph["objects"]
        if plan.get("need_return") and not any(step.get("type") == "return" for step in plan.get("steps", [])):
            plan["steps"].append({"type": "return"})
        if not plan.get("steps"):
            raise RuntimeError("小卡 没有生成可执行步骤")
        names = {obj["ann_id"]: obj.get("category_zh") or obj.get("category") for obj in objects}
        steps = []
        route_points = []
        patrol_step = next((step for step in plan.get("steps", []) if step.get("type") == "patrol"), None)
        for index, step in enumerate(plan.get("steps", [])):
            item = copy.deepcopy(step)
            item.update({
                "index": index,
                "status": "pending",
                "target_names": [names.get(ann_id, str(ann_id)) for ann_id in _step_target_ids(step)],
            })
            steps.append(item)
            if step.get("type") not in ("navigate", "cruise", "patrol"):
                continue
            for visit_order, ann_id in enumerate(_step_target_ids(step)):
                obj = next((value for value in objects if value["ann_id"] == ann_id), None)
                if obj:
                    display_xy = obj.get("nav_xy") or obj["floor_xy"]
                    route_points.append({
                        "ann_id": ann_id,
                        "step_index": index,
                        "visit_order": visit_order,
                        "x": display_xy[0],
                        "y": display_xy[1],
                    })
        task = {
            "id": uuid.uuid4().hex,
            "kind": "patrol" if patrol_step else "robot_task",
            "instruction": instruction,
            "understanding": plan.get("understanding") or instruction,
            "status": "planned",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "current_step": None,
            "current_target_ann_id": None,
            "steps": steps,
            "plan": plan,
            "route_points": route_points,
            "observations": [],
            "logs": [],
            "error": None,
            "cancel_requested": False,
            "map_name": graph["name"],
            "map_snapshot": graph.get('snapshot') or MapEvidence(graph).version,
            "video": None,
        }
        if patrol_step:
            task.update({
                "patrol_round": 0,
                "patrol_count": int(patrol_step.get("count", -1)),
                "patrol_baselines": {},
                "patrol_comparisons": [],
                "patrol_status_by_ann": {
                    str(ann_id): "pending" for ann_id in _step_target_ids(patrol_step)
                },
                "anomaly": None,
                "result_text": "",
            })
        with self.lock:
            self.task = task
        return copy.deepcopy(task)

    def plan_skill(self, skill_id, instruction, reference=None, expected_map_snapshot=None, **parameters):
        """One adapter for robot skill proposals; confirmation still uses execute()."""
        if getattr(self.web, "mapping", None) and self.web.mapping.is_busy():
            raise RuntimeError("机器人正在建图，请先停止建图任务")
        with self.lock:
            if self.is_busy():
                raise RuntimeError("已有任务正在执行，请先停止当前任务")
            graph = self.web.graph_snapshot()
            map_snapshot = MapEvidence(graph).version
            if expected_map_snapshot is not None and expected_map_snapshot != map_snapshot:
                raise ValueError("地图已更新，请刷新地图后重新选择巡逻点")
            skill, args, plan = prepare_skill(skill_id, {"instruction": instruction, **parameters}, graph, reference)
            if skill.requires_reference:
                if not isinstance(reference, dict):
                    raise ValueError("参考图片无效")
                path = self.web.reference_path(reference.get("reference_id"), reference.get("suffix"))
                if not path.is_file():
                    raise ValueError("参考图片不存在或已过期，请重新上传")
            if skill_id == "welcome":
                self.plan_welcome(args["instruction"], reference, args["pickup_ann_id"], args["return_ann_id"], announce=False)
            elif skill_id == "find_object":
                self.plan_find_object(args["instruction"], reference, announce=False)
            else:
                self._publish_plan(args["instruction"], graph, plan)
            self.task["skill"] = {"id": skill.id, "name": skill.name, "version": 1,
                                  "completion": skill.completion, "failure_policy": skill.failure_policy,
                                  "map_snapshot": map_snapshot}
            return copy.deepcopy(self.task)

    def plan_find_object(self, instruction: str, reference: dict, *, announce=True) -> dict:
        """为上传参考图生成确定性的逐点寻物任务，不依赖通用任务规划模型。"""
        if getattr(self.web, "mapping", None) and self.web.mapping.is_busy():
            raise RuntimeError("机器人正在执行自动建图，请先停止建图任务")
        with self.lock:
            if self.is_busy():
                raise RuntimeError("已有任务正在执行，请先停止当前任务")
        graph = self.web.graph_snapshot()
        target_label = self.web.find_target_label(instruction, reference)
        candidates = _find_object_candidates(graph["objects"], target_label)
        if not candidates:
            raise ToolInputError("当前地图没有适合寻找该物品的台面或家具，可先指定一个地点查看。")
        start_xy = None
        try:
            status = self.robot_status()
            if status.get("online") and status.get("pose"):
                start_xy = (float(status["pose"]["x"]), float(status["pose"]["y"]))
        except Exception:
            pass
        if start_xy is not None:
            ordered = []
            remaining = list(candidates)
            cursor = start_xy
            while remaining:
                nearest = min(
                    remaining,
                    key=lambda obj: math.hypot(
                        float((obj.get("nav_xy") or obj["floor_xy"])[0]) - cursor[0],
                        float((obj.get("nav_xy") or obj["floor_xy"])[1]) - cursor[1],
                    ),
                )
                remaining.remove(nearest)
                ordered.append(nearest)
                point = nearest.get("nav_xy") or nearest["floor_xy"]
                cursor = (float(point[0]), float(point[1]))
            candidates = ordered
        steps = []
        route_points = []
        route_distance = 0.0
        route_cursor = start_xy
        for index, obj in enumerate(candidates):
            ann_id = obj["ann_id"]
            name = obj.get("category_zh") or obj.get("category") or f"目标{ann_id}"
            xy = obj.get("nav_xy") or obj["floor_xy"]
            steps.append({
                "type": "find_object",
                "target_ann_id": ann_id,
                "index": index,
                "status": "pending",
                "target_names": [name],
                "reason": "在可放置物品的点位寻找参考物",
            })
            route_points.append({
                "ann_id": ann_id, "step_index": index, "visit_order": index,
                "x": xy[0], "y": xy[1], "verdict": "candidate",
            })
            if route_cursor is not None:
                route_distance += math.hypot(float(xy[0]) - route_cursor[0], float(xy[1]) - route_cursor[1])
            route_cursor = (float(xy[0]), float(xy[1]))
        task = {
            "id": uuid.uuid4().hex,
            "kind": "find_object",
            "instruction": instruction,
            "understanding": (
                f"已为{target_label}选出 {len(candidates)} 个适合放置的巡检点，机器人沿路线前往时"
                f"每 {int(FIND_SNAPSHOT_INTERVAL_SECONDS)} 秒抓拍一次，"
                "单帧高置信匹配后立即停止。"
            ),
            "status": "planned",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "current_step": None,
            "current_target_ann_id": None,
            "steps": steps,
            "plan": {"steps": copy.deepcopy(steps), "need_return": False},
            "route_points": route_points,
            "observations": [],
            "logs": [],
            "error": None,
            "cancel_requested": False,
            "map_name": graph["name"],
            "map_snapshot": graph.get('snapshot') or MapEvidence(graph).version,
            "reference": copy.deepcopy(reference),
            "target_label": target_label,
            "candidate_ann_ids": [obj["ann_id"] for obj in candidates],
            "checked_ann_ids": [],
            "candidate_status": {str(obj["ann_id"]): "candidate" for obj in candidates},
            "planned_route_m": round(route_distance, 2) if start_xy is not None else None,
            "search_attempts": [],
            "snapshot_count": 0,
            "snapshot_interval_seconds": FIND_SNAPSHOT_INTERVAL_SECONDS,
            "snapshot_confirmation_frames": FIND_SNAPSHOT_CONFIRM_FRAMES,
            "current_search_stage": None,
            "match": None,
            "result_text": "",
            "video": None,
        }
        with self.lock:
            self.task = task
        if announce:
            self.web.speak(f"确认要开始寻找这个{target_label}吗？")
        return copy.deepcopy(task)

    def plan_welcome(
        self,
        instruction: str,
        reference: dict,
        pickup_ann_id: int,
        return_ann_id: int,
        *, announce=True,
    ) -> dict:
        """生成“前往接人点等待目标人物，确认后带回指定点”的迎宾任务。"""
        if getattr(self.web, "mapping", None) and self.web.mapping.is_busy():
            raise RuntimeError("机器人正在执行自动建图，请先停止建图任务")
        with self.lock:
            if self.is_busy():
                raise RuntimeError("已有任务正在执行，请先停止当前任务")

        graph = self.web.graph_snapshot()
        objects = {int(obj["ann_id"]): obj for obj in graph["objects"]}
        if pickup_ann_id not in objects:
            raise ValueError(f"接人点 #{pickup_ann_id} 不在当前地图中")
        if return_ann_id not in objects:
            raise ValueError(f"返回点 #{return_ann_id} 不在当前地图中")
        if pickup_ann_id == return_ann_id:
            raise ValueError("接人点和返回点不能是同一个地图目标")

        def point_value(ann_id):
            obj = objects[ann_id]
            xy = obj.get("nav_xy") or obj.get("floor_xy")
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                raise ValueError(f"地图目标 #{ann_id} 没有可用导航坐标")
            return obj, (float(xy[0]), float(xy[1]))

        pickup, pickup_xy = point_value(pickup_ann_id)
        return_point, return_xy = point_value(return_ann_id)
        pickup_name = pickup.get("category_zh") or pickup.get("category") or f"目标{pickup_ann_id}"
        return_name = (
            return_point.get("category_zh")
            or return_point.get("category")
            or f"目标{return_ann_id}"
        )
        steps = [
            {
                "type": "navigate",
                "target_ann_id": pickup_ann_id,
                "index": 0,
                "status": "pending",
                "target_names": [pickup_name],
                "reason": "前往接人点并正对所选地图目标",
            },
            {
                "type": "wait_guest",
                "target_ann_id": pickup_ann_id,
                "index": 1,
                "status": "pending",
                "target_names": [pickup_name],
                "reason": (
                    f"每 {WELCOME_SNAPSHOT_INTERVAL_SECONDS:g} 秒抓拍识别目标人物，"
                    "发现疑似目标后展示现场照片，等待主人在网页确认"
                ),
            },
            {
                "type": "navigate",
                "target_ann_id": return_ann_id,
                "index": 2,
                "status": "pending",
                "target_names": [return_name],
                "reason": "主人在网页确认后带领客人前往送客点",
            },
        ]
        task = {
            "id": uuid.uuid4().hex,
            "kind": "welcome",
            "instruction": instruction,
            "understanding": (
                f"前往{pickup_name}等待参考照片中的人物；发现疑似目标后展示现场照片，"
                f"等待主人在网页确认后带领客人前往{return_name}；拒绝后继续等待。"
            ),
            "status": "planned",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "current_step": None,
            "current_target_ann_id": None,
            "current_stage": "等待执行",
            "steps": steps,
            "plan": {"steps": copy.deepcopy(steps), "need_return": False},
            "route_points": [
                {
                    "ann_id": pickup_ann_id,
                    "step_index": 0,
                    "visit_order": 0,
                    "x": pickup_xy[0],
                    "y": pickup_xy[1],
                    "role": "pickup",
                },
                {
                    "ann_id": return_ann_id,
                    "step_index": 2,
                    "visit_order": 1,
                    "x": return_xy[0],
                    "y": return_xy[1],
                    "role": "return",
                },
            ],
            "observations": [],
            "logs": [],
            "error": None,
            "cancel_requested": False,
            "map_name": graph["name"],
            "map_snapshot": graph.get('snapshot') or MapEvidence(graph).version,
            "reference": copy.deepcopy(reference),
            "pickup_ann_id": pickup_ann_id,
            "pickup_name": pickup_name,
            "return_ann_id": return_ann_id,
            "return_name": return_name,
            "snapshot_interval_seconds": WELCOME_SNAPSHOT_INTERVAL_SECONDS,
            "snapshot_count": 0,
            "rejected_count": 0,
            "unclear_count": 0,
            "last_heard_text": "",
            "result_text": "",
            "video": None,
        }
        with self.lock:
            self.task = task
        if announce:
            self.web.speak(f"迎宾路线已设置，接人点是{pickup_name}，返回点是{return_name}。")
        return copy.deepcopy(task)

    def execute(self, task_id: str):
        with self.web.map_transition_lock:
            return self._execute_locked(task_id)

    @staticmethod
    def _check_manual_safety(status):
        if not isinstance(status, dict) or _estop_flag(status.get('estop_state')) is not False:
            raise TaskSafetyError('底盘处于急停或无法确认急停状态，请现场检查')

    def _manual_driver(self):
        if self.web.mock:
            return SimpleNamespace(
                robot_status=lambda: {'estop_state': False, 'running_status': 'idle', 'move_status': 'idle'},
                joy_control=lambda linear, angular: None,
            )
        from jaka_robot.navigation.chassis import JakaTCPDriver

        # Do not replay an unacknowledged velocity on another transport.
        return JakaTCPDriver(proto='http', timeout=0.18)

    def start_manual(self, conversation_id, settings):
        settings = validate_map_update_settings(settings)
        with self.web.map_transition_lock, self.lock:
            if self.is_busy() or self.web.mapping.is_busy():
                raise TaskSafetyError('机器人正在执行任务，请等待任务结束')
            store = self.web.conversation_store
            store.conversation(conversation_id)
            prior = self.task if self.task and self.task['status'] in ('planned', 'needs_clarification') else None
            if prior and prior.get('conversation_id') != conversation_id:
                raise TaskSafetyError('另一个会话有待确认的任务，请先处理该任务')
            if settings['enabled'] and not self.web.mock:
                readiness = self.web.map_updates.readiness()
                if not readiness['ready'] and not readiness['validation_capture_only']:
                    raise TaskSafetyError(readiness['reason'])
            graph = self.web.graph_snapshot()
            driver = self._manual_driver()
            with self.chassis_status_lock:
                try:
                    sampled_at = time.monotonic()
                    chassis = driver.robot_status()
                except Exception as exc:
                    raise TaskSafetyError('无法读取底盘状态，请检查连接') from exc
                self._check_manual_safety(chassis)
                if (chassis.get('running_status') not in ('idle', 'stopped')
                        or chassis.get('move_status') not in ('idle', 'stopped', 'succeeded', 'canceled', 'cancelled', 'failed')):
                    raise TaskSafetyError('底盘尚未停稳，请等待停车')
                drive = ManualDrive(driver, self._check_manual_safety, initial_status=chassis, sampled_at=sampled_at)
                self.manual_drive = drive

            now = time.time()
            task_id, turn_id = uuid.uuid4().hex, uuid.uuid4().hex
            self.task = {
                'id': task_id, 'kind': 'manual_drive', 'conversation_id': conversation_id, 'turn_id': turn_id,
                'instruction': '自由移动', 'status': 'running', 'created_at': now, 'started_at': now,
                'steps': [], 'route_points': [], 'observations': [], 'logs': [], 'cancel_requested': False,
                'map_name': graph['name'], 'map_snapshot': graph['snapshot'],
                'map_update_settings': {**settings, 'base_map_revision': graph.get('map_revision')},
            }
            message = {'id': turn_id, 'role': 'assistant', 'text': '', 'state': 'done',
                       'createdAt': now * 1000, 'taskId': task_id}
            try:
                if prior:
                    store.task({**prior, 'status': 'superseded', 'finished_at': now})
                self._persist_task()
                store.message(conversation_id, message)
                self.thread = threading.Thread(target=self._run, daemon=True, name='RobotManualDrive')
                self.thread.start()
            except Exception:
                with self.chassis_status_lock:
                    self.manual_drive = None
                self.task.update(status='error', finished_at=time.time(), error='未能启动自由移动')
                try:
                    self._persist_task()
                except Exception:
                    LOGGER.exception('Unable to persist the failed manual drive startup')
                raise
            return {'task': self.snapshot(), 'message': message, 'control_token': drive.token}

    def manual_command(self, task_id, token, payload):
        with self.lock:
            drive = self.manual_drive
            if drive is None or self.task['id'] != task_id or token != drive.token:
                return {'active': False}
            if 'completed' in payload:
                if type(payload['completed']) is not bool:
                    raise ValueError('结束方式无效')
                drive.finish(payload['completed'])
                return {'active': False}
            return drive.update(payload.get('direction'), payload.get('sequence'))

    def _execute_locked(self, task_id: str):
        if getattr(self.web, "mapping", None) and self.web.mapping.is_busy():
            raise RuntimeError("机器人正在执行自动建图，请先停止建图任务")
        with self.lock:
            if not self.task or self.task["id"] != task_id:
                raise ValueError("任务不存在或已被替换")
            if self.task["status"] != "planned":
                raise RuntimeError(f"任务当前状态不能执行: {self.task['status']}")
            if self.is_busy():
                raise RuntimeError("上一任务仍在收尾，请稍后再执行")
            if self.task.get("map_name") != self.web.graph_snapshot().get("name"):
                raise RuntimeError("规划后地图已切换，请重新生成任务计划")
            if self.task.get('map_snapshot') and self.task['map_snapshot'] != self.web.graph_snapshot()['snapshot']:
                raise RuntimeError('规划后地图内容已更新，请重新生成任务计划')
            skill_snapshot = (self.task.get("skill") or {}).get("map_snapshot")
            if skill_snapshot and skill_snapshot != MapEvidence(self.web.graph_snapshot()).version:
                raise RuntimeError("规划后地图内容已变化，请重新生成技能计划")
            # Fail closed before spawning any execution/video/camera thread.
            status = self.robot_status()
            if status.get("online") is not True:
                raise TaskSafetyError("底盘离线或无法读取状态，未启动任务")
            if status.get("estop_state") is True:
                raise TaskSafetyError("底盘处于急停状态，未启动任务。请现场确认安全并检查急停装置；系统不会自动解除急停")
            if status.get("estop_state") is not False:
                raise TaskSafetyError("无法确认底盘急停状态，未启动任务，请先检查底盘连接")
            settings = self.web.conversation_store.map_update_settings(self.task['conversation_id'])
            self.task['map_update_settings'] = {**settings, 'base_map_revision': self.web.graph_snapshot().get('map_revision')}
            self.task.update({"status": "running", "started_at": time.time()})
            self._persist_task()
            self.thread = threading.Thread(target=self._run, daemon=True, name="RobotWebTask")
            self.thread.start()
        return self.snapshot()

    def cancel(self, task_id: str):
        with self.lock:
            if not self.task or self.task["id"] != task_id:
                raise ValueError("任务不存在")
            if self.task["status"] == "planned":
                self.task.update({"status": "canceled", "finished_at": time.time()})
                self._persist_task()
                return self.snapshot()
            if self.task["status"] not in ("running", "canceling"):
                return self.snapshot()
            self.task.update({"status": "canceling", "cancel_requested": True})
            if self.manual_drive is not None:
                self.manual_drive.finish(False)
            self._persist_task()
            driver = self.driver
            for stop_event, _ in getattr(self, "_capture_workers", []):
                stop_event.set()
            if self.video_recorder is not None:
                self.video_recorder.request_stop()
        if driver is not None:
            try:
                driver.cancel_move()
            except Exception as exc:
                self._update(error=f"取消指令失败: {exc}")
        return self.snapshot()

    def _canceled(self):
        with self.lock:
            return bool(self.task and self.task.get("cancel_requested"))

    def _task_cancel_check(self):
        task_id = (self.snapshot() or {}).get("id")
        def canceled():
            with self.lock:
                return (not self.task or self.task.get("id") != task_id
                        or bool(self.task.get("cancel_requested")))
        return canceled

    def _task_camera_driver(self):
        return TaskDriver(self._hardware_camera_driver(), self._task_cancel_check(), self.lock)

    def is_busy(self):
        with self.lock:
            thread = getattr(self, "thread", None)
            return bool((self.task and self.task.get("status") in ("running", "canceling"))
                        or (thread is not None and thread.is_alive()))

    def _start_video_recording(self, driver):
        if self.web.mock or not TASK_VIDEO_ENABLED or driver is None:
            return None
        if not hasattr(driver, "grab_color_frame"):
            return None
        task = self.snapshot() or {}
        archive = getattr(self.web, 'media_archive', None)
        recorder = TaskVideoRecorder(task.get("id") or uuid.uuid4().hex, driver,
                                     archive=archive, media_scope=self._media_scope() if archive else None,
                                     perception=getattr(self.web, 'perception', None))
        with self.lock:
            check_cancelled()
            self.video_recorder = recorder
            if self.task is not None:
                self.task["video"] = recorder.snapshot()
        recorder.start()
        with self.lock:
            if self.task is not None:
                self.task["video"] = recorder.snapshot()
        return recorder

    def _stop_video_recording(self):
        with self.lock:
            recorder = self.video_recorder
            self.video_recorder = None
        if recorder is None:
            return
        recorder.stop()
        with self.lock:
            if self.task is not None:
                self.task["video"] = recorder.snapshot()

    def _pause_video_recording(self):
        with self.lock:
            recorder = self.video_recorder
        if recorder is None:
            return True
        paused = recorder.pause(timeout=5.0)
        if not paused:
            LOGGER.error("[video] recorder did not pause before arrival orientation")
        return paused

    def _resume_video_recording(self):
        with self.lock:
            recorder = self.video_recorder
        if recorder is not None:
            recorder.resume()

    def _run(self):
        task = self.snapshot() or {}
        with perception_scope(getattr(self.web, 'perception', None),
                              **{key: task.get(key) for key in ('conversation_id','turn_id')}, task_id=task.get('id')):
            evidence('task_started', owner='task')
            with cancellation_scope(self._task_cancel_check()):
                self._run_scoped()
            evidence('task_finished', owner='task', state=(self.snapshot() or {}).get('status'))

    def _run_scoped(self):
        task_at_start = self.snapshot() or {}
        drive = self.manual_drive if task_at_start.get('kind') == 'manual_drive' else None
        LOGGER.info(
            "[task] started task_id=%r kind=%r steps=%d mode=%s",
            task_at_start.get("id"),
            task_at_start.get("kind"),
            len(task_at_start.get("steps") or []),
            "mock" if self.web.mock else "hardware",
        )
        try:
            updater = getattr(self.web, 'map_updates', None)
            if updater and (task_at_start.get('map_update_settings') or {}).get('enabled'):
                try:
                    if self.web.mock:
                        raise ValueError('模拟模式不采集或提交真实地图数据')
                    shared_status = {'status_source': drive.pose_status} if drive else {}
                    updater.begin(task_at_start, self._hardware_camera_driver(), **shared_status)
                except Exception as map_error:
                    LOGGER.exception('[map-update] capture startup failed; robot task continues')
                    self._update(map_update={'status': 'blocked', 'error': str(map_error), 'frame_count': 0})
            if drive is not None:
                status, reason = drive.run()
                self._update(status=status, finished_at=time.time(), error=reason)
            elif self.web.mock:
                self._run_mock()
            else:
                self._run_hardware()
        except TaskCancelled:
            LOGGER.info("[task] canceled; discarded outstanding result task_id=%s", task_at_start.get("id"))
        except Exception as exc:
            task = self.snapshot() or {}
            stage = task.get("current_search_stage") or task.get("current_stage")
            _log_exception(
                "[task] execution failed",
                exc,
                task_id=task.get("id"),
                kind=task.get("kind"),
                step=task.get("current_step"),
                target_ann_id=task.get("current_target_ann_id"),
                stage=stage,
            )
            public_error = str(exc)
            if stage and stage not in public_error:
                public_error = f"{stage}: {public_error}"
            self._update(
                status="error",
                error=public_error,
                current_stage=stage,
                finished_at=time.time(),
            )
        else:
            finished = self.snapshot() or {}
            LOGGER.info(
                "[task] finished task_id=%r status=%r error=%r",
                finished.get("id"), finished.get("status"), finished.get("error"),
            )
        finally:
            # Remain canceling until every producer has stopped using the camera.
            for stop_event, _ in self._capture_workers:
                stop_event.set()
            for _, thread in self._capture_workers:
                thread.join()
            self._capture_workers.clear()
            self._stop_video_recording()
            with self.lock:
                self.driver = None
                if (self.task and self.task.get("cancel_requested")
                        and not (drive and self.task.get('status') == 'error')):
                    self.task.update(status="canceled", finished_at=time.time(),
                                     current_stage="任务已取消", current_search_stage=None)
                self._persist_task()

            if getattr(self.web, 'map_updates', None):
                try:
                    final_task = self.snapshot() or {}
                    self.web.map_updates.finish(task_at_start.get('id'), final_task.get('status'),
                        capture_arrival=not self.web.mock, cancel_check=self._task_cancel_check())
                except Exception:
                    LOGGER.exception('[map-update] task finalization failed; robot result unchanged')
            if drive is not None:
                with self.chassis_status_lock:
                    self.manual_drive = None

    def _hardware_camera_driver(self):
        """Web 服务内复用相机管线，避免任务结束时释放 Orbbec SDK 导致进程崩溃。"""
        from jaka_robot.navigation.chassis import CameraBackedDriver

        with self.lock:
            if self.hardware_driver is None:
                self.hardware_driver = CameraBackedDriver(
                    camera_factory=self._camera_factory,
                    keep_camera_open=True,
                    warmup_frames=max(0, int(os.getenv("JAKA_WEB_WARMUP_FRAMES", "30"))),
                )
            return self.hardware_driver

    def close(self):
        """只在整个 Web 服务退出时释放常驻相机。"""
        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self.lock:
            driver = self.hardware_driver
            self.hardware_driver = None
            self.driver = None
        if driver is not None and hasattr(driver, "close_camera"):
            try:
                driver.close_camera(force=True)
            except Exception as exc:
                print(f"[task] 关闭相机失败: {exc}")

    def _mock_move(self, target_xy):
        start = self.mock_pose[:2]
        for index in range(1, 11):
            if self._canceled():
                return "canceled"
            ratio = index / 10
            self.mock_pose[0] = start[0] + (target_xy[0] - start[0]) * ratio
            self.mock_pose[1] = start[1] + (target_xy[1] - start[1]) * ratio
            self.track.append(self.mock_pose[:])
            self.track = self.track[-500:]
            time.sleep(0.12)
        return "succeeded"

    def _mock_observation(self, step):
        source = HERE / "shot.jpg"
        capture_id = uuid.uuid4().hex
        if source.exists():
            shutil.copyfile(source, self._capture_path(capture_id, ann_id=step.get('target_ann_id')))
            self._record_capture(capture_id)
            image_url = f"/captures/{capture_id}.jpg"
        else:
            image_url = None
        observation = {
            "ann_id": step.get("target_ann_id"),
            "text": "模拟观察完成：已到达目标附近并拍摄现场画面。",
            "image_url": image_url,
        }
        with self.lock:
            self.task["observations"].append(observation)
        return observation

    @staticmethod
    def _public_find_observation(comparison):
        """将模型内部比对说明转换成用户能直接理解的结果，不暴露拼图布局。"""
        if comparison.get("found") is True:
            return "已在当前现场确认找到与参考图外观一致的目标物品。"
        if comparison.get("found") is not False:
            return "当前照片识别结果格式错误，无法判断是否找到参考图中的物品。"
        return "未在当前现场发现与参考图外观匹配的目标物品。"

    def _find_object_match_value(self, ann_id, image_url, comparison, objects):
        obj = objects[ann_id]
        xy = obj.get("nav_xy") or obj["floor_xy"]
        name = obj.get("category_zh") or obj.get("category") or f"目标{ann_id}"
        return {
            "ann_id": ann_id,
            "name": name,
            "position": obj.get("position") or "",
            "x": float(xy[0]),
            "y": float(xy[1]),
            "image_url": image_url,
            "text": self._public_find_observation(comparison),
            "model_reason": str(comparison.get("reason") or "").strip()[:500],
            "confidence": str(comparison.get("confidence") or ""),
            "found": comparison.get("found") if type(comparison.get("found")) is bool else None,
            "verdict": ("match" if comparison.get("found") is True else
                        "miss" if comparison.get("found") is False else "uncertain"),
        }

    def _set_find_verdict(self, ann_id, verdict):
        """把寻物核验结论同步到任务步骤、候选状态和地图路线。"""
        with self.lock:
            if not self.task:
                return
            self.task.setdefault("candidate_status", {})[str(ann_id)] = verdict
            for point in self.task.get("route_points") or []:
                if str(point.get("ann_id")) == str(ann_id):
                    point["verdict"] = verdict

    def _announce_find_observation(self, observation, comparison):
        check_cancelled()
        location = str(observation.get("name") or "当前点位")
        location = CATEGORY_ZH_MAP.get(location.strip().lower(), location)
        if re.search(r'[A-Za-z]', location) or not re.search(r'[\u4e00-\u9fff]', location):
            location = '当前物体'
        where = f"前往{location}途中" if observation.get("in_transit") else f"到达{location}"
        if comparison.get("found") is True:
            self.web.speak(f"{where}，找到参考图中的物体。")
        elif comparison.get("found") is False:
            self.web.speak(f"{where}，未找到参考图中的物体。")
        else:
            self.web.speak(f"{where}，暂时无法确认参考图中的物体。")

    def _finish_find_object_match(self, index, match):
        check_cancelled()
        if match.get("in_transit"):
            result_text = (
                f"已在前往{match['name']}途中找到目标（抓拍坐标 "
                f"{match['x']:.2f}, {match['y']:.2f}）。"
            )
        else:
            result_text = (
                f"已找到目标，位于{match['name']}（#{match['ann_id']}，"
                f"坐标 {match['x']:.2f}, {match['y']:.2f}；{match['position']}）。"
            )
        with self.lock:
            for later in self.task["steps"][index + 1:]:
                if later.get("status") == "pending":
                    later.update({"status": "skipped", "finished_at": time.time()})
                    ann_id = later.get("target_ann_id")
                    self.task.setdefault("candidate_status", {})[str(ann_id)] = "skipped"
                    for point in self.task.get("route_points") or []:
                        if str(point.get("ann_id")) == str(ann_id):
                            point["verdict"] = "skipped"
            self.task.update({
                "match": match,
                "result_text": result_text,
                "status": "succeeded",
                "current_step": None,
                "current_target_ann_id": None,
                "finished_at": time.time(),
            })

    def _finish_find_object_no_match(self):
        with self.lock:
            check_cancelled()
            checked = len(self.task.get("checked_ann_ids") or [])
            uncertain = sum(value == "uncertain" for value in self.task.get("candidate_status", {}).values())
            if uncertain:
                result_text = (
                    f"已检查 {checked} 个候选点，其中 {uncertain} 个点的识别结果无效；"
                    "其余点未找到目标，但不能确认目标不存在。"
                )
            else:
                result_text = f"已完成 {checked} 个候选点的行进中抓拍与到点核验，仍未发现可信匹配。"
            self.task.update({
                "result_text": result_text,
                "status": "inconclusive" if uncertain else "not_found",
                "current_step": None,
                "current_target_ann_id": None,
                "current_search_stage": None,
                "finished_at": time.time(),
            })

    def _run_find_object_mock(self):
        objects = {obj["ann_id"]: obj for obj in self._objects()}
        for index, step in enumerate(self.task["steps"]):
            if self._canceled():
                self._update(status="canceled", finished_at=time.time())
                return
            ann_id = step["target_ann_id"]
            LOGGER.info(
                "[find] candidate start task_id=%r index=%d/%d ann_id=%r name=%r",
                (self.snapshot() or {}).get("id"), index + 1, len(self.task["steps"]),
                ann_id, step.get("target_names"),
            )
            self._update(current_step=index, current_target_ann_id=ann_id)
            self._set_find_verdict(ann_id, "active")
            self._update_step(index, status="running", started_at=time.time())
            stop_event = threading.Event()
            probe_result = {}
            probe_thread = self._start_reference_snapshot_loop(
                None, ann_id, objects, stop_event, probe_result, stage="行进中抓拍检测",
            )
            try:
                status = self._mock_move(objects[ann_id]["floor_xy"])
            finally:
                stop_event.set()
                probe_thread.join(timeout=30.0)
                if probe_thread.is_alive():
                    probe_result.setdefault("error", "行进中抓拍线程未能在 30 秒内停止")
            if status != "succeeded":
                LOGGER.error(
                    "[find] navigation failed task_id=%r ann_id=%r status=%r",
                    (self.snapshot() or {}).get("id"), ann_id, status,
                )
                self._update_step(index, status=status, finished_at=time.time())
                self._update(status="canceled" if status == "canceled" else "aborted", finished_at=time.time())
                return
            if probe_result.get("error"):
                raise RuntimeError(str(probe_result["error"]))
            match = probe_result.get("match")
            if match is not None:
                with self.lock:
                    self.task["checked_ann_ids"].append(ann_id)
                self._set_find_verdict(ann_id, "match")
                self._update_step(index, status="succeeded", finished_at=time.time())
                self._announce_find_observation(match, probe_result.get("comparison") or match)
                self._finish_find_object_match(index, match)
                return
            if self._canceled():
                self._update_step(index, status="canceled", finished_at=time.time())
                self._update(status="canceled", current_step=None, current_target_ann_id=None, finished_at=time.time())
                return
            match, observation, canceled = self._search_reference_at_point(None, ann_id, objects)
            if canceled:
                self._update_step(index, status="canceled", finished_at=time.time())
                self._update(status="canceled", current_step=None, current_target_ann_id=None, finished_at=time.time())
                return
            if observation is None:
                raise RuntimeError(f"在候选点 #{ann_id} 没有生成有效寻物画面")
            with self.lock:
                self.task["checked_ann_ids"].append(ann_id)
            self._set_find_verdict(ann_id, observation["verdict"])
            self._update_step(index, status="uncertain" if observation["verdict"] == "uncertain" else "succeeded", finished_at=time.time())
            self._announce_find_observation(observation, observation)
            if match is not None:
                self._finish_find_object_match(index, match)
                return
        self._finish_find_object_no_match()

    def _patrol_spec(self):
        """返回巡逻步骤序号、目标列表和轮数；网页巡逻只接受一个完整多点步骤。"""
        for index, step in enumerate(self.task.get("steps") or []):
            if step.get("type") == "patrol":
                target_ids = list(dict.fromkeys(step.get("target_ann_ids") or []))
                if len(target_ids) < 2:
                    raise RuntimeError("巡逻至少需要两个不同点位")
                count = int(step.get("count", -1))
                return index, target_ids, count
        raise RuntimeError("巡逻任务缺少 patrol 步骤")

    def _patrol_location(self, ann_id, objects):
        obj = objects[ann_id]
        return obj.get("category_zh") or obj.get("category") or f"目标{ann_id}"

    def _patrol_capture_value(self, ann_id, capture_id, round_no, objects):
        return {
            "ann_id": ann_id,
            "name": self._patrol_location(ann_id, objects),
            "capture_id": capture_id,
            "image_url": f"/captures/{capture_id}.jpg",
            "round": round_no,
            "captured_at": time.time(),
        }

    def _set_patrol_baseline(self, ann_id, value):
        check_cancelled()
        with self.lock:
            self.task.setdefault("patrol_baselines", {})[str(ann_id)] = value
            self.task.setdefault("patrol_status_by_ann", {})[str(ann_id)] = "baseline"
            if value.get("capture_pose"):
                self.task.setdefault("patrol_observation_poses", {}).setdefault(
                    str(ann_id), copy.deepcopy(value["capture_pose"]),
                )
            self._persist_task()

    @staticmethod
    def _read_patrol_pose(driver):
        check_cancelled()
        pose = tuple(driver.get_pose())
        if len(pose) != 3:
            raise RuntimeError("巡逻无法读取有效的机器人位姿，已停止观察比较")
        x, y, theta = map(float, pose)
        if not all(math.isfinite(v) for v in (x, y, theta)):
            raise RuntimeError("巡逻机器人位姿无效，已停止观察比较")
        return {"x": x, "y": y, "theta": (theta + math.pi) % (2 * math.pi) - math.pi}

    @staticmethod
    def _check_patrol_pose(actual, expected, ann_id):
        distance = math.hypot(actual["x"] - expected["x"], actual["y"] - expected["y"])
        angle = abs((actual["theta"] - expected["theta"] + math.pi) % (2 * math.pi) - math.pi)
        if distance > PATROL_POSE_DISTANCE_TOLERANCE_M or angle > PATROL_POSE_THETA_TOLERANCE_RAD:
            raise RuntimeError(
                f"巡逻点 #{ann_id} 观察位姿不一致：位置误差 {distance:.3f}m、"
                f"朝向误差 {math.degrees(angle):.1f}°；已停止巡逻，未进行异常比较"
            )

    def _return_to_patrol_pose(self, driver, ann_id, pose):
        """只导航到首轮保存的绝对位姿，不重新选点或面向物体中心。"""
        check_cancelled()
        if not isinstance(pose, dict) or any(
            not isinstance(pose.get(k), (int, float)) or not math.isfinite(pose[k])
            for k in ("x", "y", "theta")
        ):
            raise RuntimeError(f"巡逻点 #{ann_id} 缺少有效首轮观察位姿，请重新开始巡逻")
        driver.move_location(
            pose["x"], pose["y"], pose["theta"],
            distance_tolerance=PATROL_POSE_DISTANCE_TOLERANCE_M,
            theta_tolerance=PATROL_POSE_THETA_TOLERANCE_RAD,
        )
        status = driver.wait_until_settled()
        check_cancelled()
        if status == "succeeded":
            self._check_patrol_pose(self._read_patrol_pose(driver), pose, ann_id)
        with self.lock:
            self.task.setdefault("logs", []).append({
                "step_type": "navigate", "target_ann_id": ann_id,
                "detail": f"回到首轮观察位姿 ({pose['x']:.3f},{pose['y']:.3f},θ={pose['theta']:.4f})",
                "status": status,
            })
        return status

    def _capture_patrol_at_pose(self, driver, ann_id, round_no, objects, expected=None):
        """直接采集固定视角照片；不再让观察模型改变位置或朝向。"""
        check_cancelled()
        before = self._read_patrol_pose(driver)
        if expected is not None:
            self._check_patrol_pose(before, expected, ann_id)
        capture_id = uuid.uuid4().hex
        path = self._capture_path(capture_id, ann_id=ann_id, round=round_no)
        captured_at = time.time()
        driver.capture(str(path))
        check_cancelled()
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"巡逻点 #{ann_id} 未生成有效观察画面")
        after = self._read_patrol_pose(driver)
        self._check_patrol_pose(after, before, ann_id)
        if expected is not None:
            self._check_patrol_pose(after, expected, ann_id)
        self._record_capture(capture_id, captured_at=captured_at, capture_pose=before)
        current = self._patrol_capture_value(ann_id, capture_id, round_no, objects)
        current.update(capture_pose=before, captured_at=captured_at)
        return current, path

    def _record_patrol_comparison(self, baseline, current, comparison):
        check_cancelled()
        abnormal = bool(comparison.get("changed")) and comparison.get("confidence") in ("high", "medium")
        value = {
            "ann_id": current["ann_id"],
            "name": current["name"],
            "round": current["round"],
            "before_image_url": baseline["image_url"],
            "after_image_url": current["image_url"],
            "changed": bool(comparison.get("changed")),
            "abnormal": abnormal,
            "confidence": str(comparison.get("confidence") or "low"),
            "summary": str(comparison.get("summary") or "未发现明确变化。"),
            "changes": copy.deepcopy(comparison.get("changes") or []),
            "compared_at": time.time(),
        }
        with self.lock:
            self.task.setdefault("patrol_comparisons", []).append(value)
            self.task["patrol_comparisons"] = self.task["patrol_comparisons"][-30:]
            self.task.setdefault("patrol_status_by_ann", {})[str(current["ann_id"])] = (
                "anomaly" if abnormal else "normal"
            )
            if not abnormal:
                self.task.setdefault("patrol_baselines", {})[str(current["ann_id"])] = current
        return value

    def _finish_patrol_anomaly(self, step_index, value):
        check_cancelled()
        changes = "；".join(
            f"{item.get('item') or '物体'}：{item.get('detail') or item.get('type') or '发生变化'}"
            for item in value.get("changes") or []
        )
        result = f"巡逻已在{value['name']}（#{value['ann_id']}）停止：{value['summary']}"
        if changes:
            result += f" 变化明细：{changes}。"
        self._update_step(step_index, status="anomaly", finished_at=time.time())
        self._update(
            status="anomaly", anomaly=value, result_text=result,
            current_step=None, current_target_ann_id=value["ann_id"], finished_at=time.time(),
        )
        self.web.speak("发现异常")

    def _finish_patrol_normal(self, step_index, rounds):
        check_cancelled()
        result = f"已完成 {rounds} 轮多点巡逻，没有发现可信环境变化。"
        self._update_step(step_index, status="succeeded", finished_at=time.time())
        self._update(
            status="succeeded", result_text=result,
            current_step=None, current_target_ann_id=None, finished_at=time.time(),
        )

    def _run_patrol_mock(self):
        """模拟两轮多点巡逻；第二轮第二个点产生一次异常，便于离线验收完整界面。"""
        step_index, target_ids, count = self._patrol_spec()
        objects = {obj["ann_id"]: obj for obj in self._objects()}
        max_rounds = count + 1 if count > 0 else 2
        self._update_step(step_index, status="running", started_at=time.time())
        for round_no in range(1, max_rounds + 1):
            self._update(patrol_round=round_no, current_step=step_index)
            for visit_index, ann_id in enumerate(target_ids):
                if self._canceled():
                    self._update_step(step_index, status="canceled", finished_at=time.time())
                    self._update(status="canceled", current_target_ann_id=None, finished_at=time.time())
                    return
                self._update(current_target_ann_id=ann_id)
                self.task["patrol_status_by_ann"][str(ann_id)] = "active"
                status = self._mock_move(objects[ann_id].get("nav_xy") or objects[ann_id]["floor_xy"])
                if status != "succeeded":
                    self._update_step(step_index, status=status, finished_at=time.time())
                    self._update(status="canceled" if status == "canceled" else "aborted", finished_at=time.time())
                    return
                if round_no == 1:
                    self.web.speak(f"到达{self._patrol_location(ann_id, objects)}")
                capture_id, _ = self._capture(ann_id=ann_id, round=round_no)
                current = self._patrol_capture_value(ann_id, capture_id, round_no, objects)
                baseline = self.task.get("patrol_baselines", {}).get(str(ann_id))
                if baseline is None:
                    self._set_patrol_baseline(ann_id, current)
                    continue
                comparison = guarded_call(self.web.compare_patrol_images,
                    self.web.capture_path(baseline["capture_id"]),
                    self.web.capture_path(current["capture_id"]),
                    current["name"],
                )
                if count < 0 and round_no == 2 and visit_index == 1:
                    comparison = {
                        "changed": True, "confidence": "high",
                        "summary": "模拟发现点位内新增了一个遗留物品。",
                        "changes": [{"type": "added", "item": "纸箱", "detail": "基线图中没有，本次画面中出现"}],
                    }
                value = self._record_patrol_comparison(baseline, current, comparison)
                if value["abnormal"]:
                    self._finish_patrol_anomaly(step_index, value)
                    return
                self.web.speak("无异常")
        self._finish_patrol_normal(step_index, max_rounds)

    @staticmethod
    def _welcome_voice_intent(text: str) -> str:
        """将一次迎宾回答分为肯定、否定或未听清；否定词必须优先于“是”。"""
        normalized = re.sub(r"[\s，。！？、,.!?；;：:]+", "", str(text or "").lower())
        if not normalized:
            return "unclear"
        if any(word in normalized for word in WELCOME_NEGATIVE_WORDS):
            return "negative"
        if any(word in normalized for word in WELCOME_AFFIRMATIVE_WORDS):
            return "affirmative"
        return "unclear"

    def _wait_cancellable(self, seconds: float) -> bool:
        """等待指定时间；任务被取消时提前返回 False。"""
        deadline = time.monotonic() + max(0.0, float(seconds))
        while time.monotonic() < deadline:
            if self._canceled():
                return False
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        return not self._canceled()

    def confirm_welcome_guest(self, task_id, confirmation_id, accepted, conversation_id):
        """Only the owning conversation may decide on the currently displayed photo."""
        if type(accepted) is not bool:
            raise ValueError("请明确确认或拒绝本次人物识别")
        with self.lock:
            task = self.task or {}
            pending = task.get("guest_confirmation") or {}
            if task.get("id") != task_id or task.get("kind") != "welcome":
                raise ValueError("迎宾任务不存在或已被替换")
            if task.get("conversation_id") != conversation_id:
                raise ValueError("请在发起迎宾任务的会话中确认")
            if (task.get("status") != "running" or task.get("cancel_requested")
                    or task.get("current_step") != 1):
                raise ValueError("当前任务不再等待人物确认")
            if not confirmation_id or pending.get("id") != confirmation_id or pending.get("status") != "pending":
                raise ValueError("这张照片的确认已处理或已失效，请刷新任务")
            pending.update(status="accepted" if accepted else "rejected", decided_at=time.time())
            task["current_stage"] = "主人已确认，准备前往送客点" if accepted else "主人拒绝本次识别，继续等待目标人物"
            self._persist_task()
            LOGGER.info("[welcome] web confirmation task_id=%s accepted=%s", task_id, accepted)
            return self.snapshot()

    def _wait_welcome_confirmation(self, observation):
        """Pause detection and motion until a photo-specific web decision or cancellation."""
        check_cancelled()
        if not observation.get("image_url"):
            raise RuntimeError("缺少现场照片，不能请求迎宾确认")
        confirmation_id = uuid.uuid4().hex
        with self.lock:
            if self._canceled():
                return False
            task_id = self.task["id"]
            self._update(guest_confirmation={
                "id": confirmation_id, "status": "pending",
                "image_url": observation["image_url"],
                "captured_at": observation.get("captured_at"), "requested_at": time.time(),
            }, current_stage="发现疑似目标客人，等待主人在网页确认")
        self.web.speak("小卡识别到目标客人，等待主人确认中")
        while True:
            with self.lock:
                task = self.task or {}
                pending = task.get("guest_confirmation") or {}
                if (task.get("id") != task_id or task.get("cancel_requested")
                        or task.get("status") != "running" or pending.get("id") != confirmation_id):
                    return False
                if pending.get("status") == "accepted":
                    self._update_step(1, status="succeeded", finished_at=time.time())
                    return True
                if pending.get("status") == "rejected":
                    self._update(rejected_count=int(task.get("rejected_count") or 0) + 1)
                    return False
            if not self._wait_cancellable(0.2):
                return False

    def _capture_welcome_snapshot(self, driver, objects):
        """迎宾点抓拍一帧并计分；高置信命中后发布照片供主人确认。"""
        task = self.snapshot() or {}
        ann_id = int(task["pickup_ann_id"])
        capture_id = uuid.uuid4().hex
        capture_path = None
        task_id = task.get("id")
        try:
            if driver is None:
                capture_id, capture_path = self._capture('snapshots', ann_id=ann_id, stage='迎宾点人物检测')
            else:
                capture_path = self._capture_path(capture_id, 'snapshots', ann_id=ann_id, stage='迎宾点人物检测')
                driver.capture(str(capture_path))
        except TaskCancelled:
            raise
        except Exception as exc:
            _log_exception(
                "[welcome] camera capture failed",
                exc,
                include_traceback=False,
                task_id=task_id,
                ann_id=ann_id,
                capture_path=str(capture_path),
            )
            raise RuntimeError(f"迎宾抓拍失败: {exc}") from exc

        self._record_capture(capture_id, captured_at=time.time())
        try:
            comparison = guarded_call(self.web.compare_person_reference, task.get("reference") or {}, capture_path)
        except TaskCancelled:
            raise
        except Exception as exc:
            _log_exception(
                "[welcome] person comparison failed",
                exc,
                include_traceback=False,
                task_id=task_id,
                ann_id=ann_id,
                capture_path=str(capture_path),
            )
            raise RuntimeError(f"迎宾人物识别失败: {exc}") from exc

        obj = objects[ann_id]
        xy = obj.get("nav_xy") or obj["floor_xy"]
        matched = (
            bool(comparison.get("found"))
            and str(comparison.get("confidence") or "").lower() == "high"
        )
        observation = {
            "ann_id": ann_id,
            "name": obj.get("category_zh") or obj.get("category") or f"目标{ann_id}",
            "x": float(xy[0]),
            "y": float(xy[1]),
            "image_url": f"/captures/{capture_id}.jpg",
            "text": (
                "现场发现与参考图外观相似的人物，请主人核对照片并确认。"
                if matched
                else "本次抓拍未确认发现目标人物。"
            ),
            "found": bool(comparison.get("found")),
            "confidence": str(comparison.get("confidence") or "low"),
            "match_score": float(comparison.get("score") or 0.0),
            "match_breakdown": copy.deepcopy(comparison.get("comparisons") or {}),
            "contradictions": copy.deepcopy(comparison.get("contradictions") or []),
            "candidate_region": str(comparison.get("candidate_region") or ""),
            "model_reason": str(comparison.get("reason") or "")[:500],
            "captured_at": time.time(),
            "stage": "迎宾点人物检测",
        }
        self._record_capture(capture_id, analysis=comparison)
        with self.lock:
            if self.task:
                check_cancelled()
                self.task["snapshot_count"] = int(self.task.get("snapshot_count") or 0) + 1
                if matched:
                    self.task.setdefault("observations", []).append(observation)
                    self.task["observations"] = self.task["observations"][-12:]
        LOGGER.info(
            "[welcome] person probe task_id=%r ann_id=%r found=%s confidence=%r "
            "score=%.2f schema_valid=%s publish=%s image=%s",
            task_id,
            ann_id,
            bool(comparison.get("found")),
            comparison.get("confidence"),
            float(comparison.get("score") or 0.0),
            bool(comparison.get("schema_valid")),
            matched,
            capture_path,
        )
        return matched, observation, comparison

    def _run_welcome_mock(self):
        objects = {int(obj["ann_id"]): obj for obj in self._objects()}
        pickup_ann_id = int(self.task["pickup_ann_id"])
        return_ann_id = int(self.task["return_ann_id"])
        self._update(current_step=0, current_target_ann_id=pickup_ann_id, current_stage="前往接人点")
        self._update_step(0, status="running", started_at=time.time())
        pickup_xy = objects[pickup_ann_id].get("nav_xy") or objects[pickup_ann_id]["floor_xy"]
        status = self._mock_move(pickup_xy)
        self._update_step(0, status=status, finished_at=time.time())
        if status != "succeeded":
            self._update(status="canceled" if status == "canceled" else "aborted", finished_at=time.time())
            return

        self._update(current_step=1, current_stage="已到接人点，等待目标人物")
        self._update_step(1, status="running", started_at=time.time())
        accepted = False
        while not self._canceled() and not accepted:
            if not self._wait_cancellable(WELCOME_SNAPSHOT_INTERVAL_SECONDS):
                break
            source = HERE / "shot.jpg"
            if not source.exists():
                reference = self.task.get("reference") or {}
                source = self.web.reference_path(reference["reference_id"], reference["suffix"])
            capture_id = uuid.uuid4().hex
            capture_path = self._capture_path(capture_id, 'snapshots', stage='模拟迎宾检测')
            shutil.copyfile(source, capture_path)
            self._record_capture(capture_id)
            observation = {
                "ann_id": pickup_ann_id,
                "name": self.task.get("pickup_name"),
                "image_url": f"/captures/{capture_id}.jpg",
                "text": "模拟发现目标人物，等待主人在网页确认。",
                "found": True,
                "confidence": "high",
                "stage": "迎宾点人物检测",
                "captured_at": time.time(),
            }
            with self.lock:
                self.task["snapshot_count"] = int(self.task.get("snapshot_count") or 0) + 1
                self.task["observations"].append(observation)
            accepted = self._wait_welcome_confirmation(observation)
        if self._canceled():
            self._update_step(1, status="canceled", finished_at=time.time())
            self._update(status="canceled", finished_at=time.time())
            return

        self.web.speak("好的，请跟我来。")
        self._update(current_step=2, current_target_ann_id=return_ann_id, current_stage="带领客人返回")
        self._update_step(2, status="running", started_at=time.time())
        return_xy = objects[return_ann_id].get("nav_xy") or objects[return_ann_id]["floor_xy"]
        status = self._mock_move(return_xy)
        self._update_step(2, status=status, finished_at=time.time())
        if status == "succeeded":
            result = (
                f"已在{self.task.get('pickup_name')}接到目标人物，"
                f"并带领其返回{self.task.get('return_name')}。"
            )
            self._update(
                status="succeeded",
                current_step=None,
                current_target_ann_id=None,
                current_stage="迎宾任务完成",
                result_text=result,
                finished_at=time.time(),
            )
        else:
            self._update(
                status="canceled" if status == "canceled" else "aborted",
                error=status,
                finished_at=time.time(),
            )

    def _run_mock(self):
        if self.task.get("kind") == "welcome":
            self._run_welcome_mock()
            return
        if self.task.get("kind") == "find_object":
            self._run_find_object_mock()
            return
        if self.task.get("kind") == "patrol":
            self._run_patrol_mock()
            return
        objects = {obj["ann_id"]: obj for obj in self._objects()}
        start_pose = self.mock_pose[:]
        for index, step in enumerate(self.task["steps"]):
            if self._canceled():
                self._update(status="canceled", finished_at=time.time())
                return
            self._update(current_step=index)
            self._update_step(index, status="running", started_at=time.time())
            status = "succeeded"
            if step["type"] in ("navigate", "cruise"):
                for ann_id in _step_target_ids(step):
                    status = self._mock_move(objects[ann_id]["floor_xy"])
                    if status != "succeeded":
                        break
            elif step["type"] == "observe":
                self._mock_observation(step)
            elif step["type"] == "return":
                status = self._mock_move(start_pose[:2])
            elif step["type"] == "cancel":
                status = "canceled"
            self._update_step(index, status=status, finished_at=time.time())
            if status != "succeeded":
                self._update(status="canceled" if status == "canceled" else "aborted", finished_at=time.time())
                return
        self._update(status="succeeded", current_step=None, finished_at=time.time())

    def _camera_factory(self):
        try:
            from jaka_robot.perception.camera import ColorDepthCamera

            updater = getattr(self.web, 'map_updates', None)
            mapping_config = updater.config if updater and updater.readiness()['ready'] else None
            try:
                cam = ColorDepthCamera(serial=HEAD_CAMERA_SN, strict_serial=True, mapping_config=mapping_config)
            except Exception:
                if not mapping_config:
                    raise
                LOGGER.exception('[map-update] calibrated RGB-D profile unavailable; retain normal camera')
                cam = ColorDepthCamera(serial=HEAD_CAMERA_SN, strict_serial=True)
        except Exception as depth_error:
            print(f"[task] 头部相机深度不可用({depth_error}), 回退同一头部相机的纯彩色流")
            from jaka_robot.perception.camera import ColorCamera

            cam = ColorCamera(serial=HEAD_CAMERA_SN, strict_serial=True)
        return cam

    def _save_observation(self, step, log):
        ann_id = step.get("target_ann_id")
        source = HERE / f"obs_ann{ann_id}.png"
        image_url = None
        if source.exists():
            capture_id = uuid.uuid4().hex
            import cv2

            image = cv2.imread(str(source))
            if image is not None:
                cv2.imwrite(str(self._capture_path(capture_id, ann_id=ann_id)), image)
                self._record_capture(capture_id, observation=log.observation or '')
                image_url = f"/captures/{capture_id}.jpg"
        value = {"ann_id": ann_id, "text": log.observation or "", "image_url": image_url,
                 "observed_at": time.time(), "task_id": self.task.get('id'),
                 "source_type": "task_observation_not_live"}
        with self.lock:
            self.task["observations"].append(value)
            self._persist_task()
        return value

    def _append_executor_logs(self, executor, start_index):
        with self.lock:
            self.task["logs"].extend([
                {
                    "step_type": item.step_type,
                    "target_ann_id": item.target_ann_id,
                    "detail": item.detail,
                    "observation": item.observation,
                    "status": item.status,
                }
                for item in executor.log[start_index:]
            ])

    def _capture_reference_snapshot(self, driver, reference, ann_id, objects, stage, publish_mode="none", **motion):
        """抓拍一帧并与参考图比对；publish_mode 控制是否进入前端任务流。

        - match: 单帧命中时立即入前端
        - always: 不论命中与否都入前端（用于到点后的正式核验）
        - none: 暂不写前端（用于行进中累计连续命中）
        """
        self._update(current_search_stage=stage)
        capture_id = uuid.uuid4().hex
        kind = 'observations' if publish_mode == 'always' else 'snapshots'
        capture_path = None
        task_id = (self.snapshot() or {}).get("id")
        captured_pose = None
        try:
            if driver is None:
                capture_id, capture_path = self._capture(kind, ann_id=ann_id, stage=stage, **motion)
            else:
                capture_path = self._capture_path(capture_id, kind, ann_id=ann_id, stage=stage, **motion)
                capture = getattr(driver, 'capture_reference', driver.capture)
                capture(str(capture_path))
                if str(stage).startswith("行进中"):
                    try:
                        captured_pose = tuple(map(float, driver.get_pose()))
                    except Exception as exc:
                        LOGGER.warning(
                            "[snapshot] failed to read capture pose task_id=%r ann_id=%r error=%s",
                            task_id, ann_id, exc,
                        )
        except TaskCancelled:
            raise
        except Exception as exc:
            _log_exception(
                "[snapshot] camera capture failed",
                exc,
                include_traceback=False,
                task_id=task_id,
                ann_id=ann_id,
                stage=stage,
                capture_path=str(capture_path),
            )
            raise RuntimeError(f"{stage}时未能取得相机画面，请检查相机连接后重试。") from exc
        self._record_capture(capture_id, captured_at=time.time(), capture_pose=captured_pose)
        # 视觉比对只接收参考图本身，不传物品名称或地图位置，避免模型被
        # “水杯”“白板附近”等文字先验诱导成类别匹配或定向猜测。
        model_reference = dict(reference or {})
        try:
            try:
                comparison = guarded_call(self.web.compare_reference, model_reference, capture_path)
            except ValueError as exc:
                if "寻物识别结果格式异常" not in str(exc):
                    raise
                LOGGER.warning("[snapshot] invalid reference result; retrying same photos task_id=%r ann_id=%r", task_id, ann_id)
                try:
                    comparison = guarded_call(self.web.compare_reference, model_reference, capture_path)
                except ValueError as retry_exc:
                    if "寻物识别结果格式异常" not in str(retry_exc):
                        raise
                    LOGGER.warning("[snapshot] invalid reference result after retry; verdict unknown task_id=%r ann_id=%r", task_id, ann_id)
                    comparison = {
                        "found": None, "confidence": "low", "schema_valid": False,
                        "reason": "同一组照片的两次识别结果均格式错误，无法判断是否找到。",
                    }
        except TaskCancelled:
            raise
        except Exception as exc:
            _log_exception(
                "[snapshot] reference comparison failed",
                exc,
                include_traceback=False,
                task_id=task_id,
                ann_id=ann_id,
                stage=stage,
                capture_path=str(capture_path),
                reference_id=(reference or {}).get("reference_id"),
            )
            raise RuntimeError(f"{stage}时无法完成图像比对，请稍后重试。") from exc
        observation = self._find_object_match_value(
            ann_id, f"/captures/{capture_id}.jpg", comparison, objects,
        )
        if captured_pose is not None:
            pose_x, pose_y, pose_theta = captured_pose
            observation.update({
                "in_transit": True,
                "capture_pose": {"x": pose_x, "y": pose_y, "theta": pose_theta},
                "x": pose_x,
                "y": pose_y,
                "position": f"行进中抓拍坐标({pose_x:.2f},{pose_y:.2f})",
            })
        matched = observation["verdict"] == "match"
        self._record_capture(capture_id, analysis=comparison, matched=matched)
        attempt = {
            **copy.deepcopy(observation),
            "stage": stage,
            "captured_at": time.time(),
            **motion,
        }
        with self.lock:
            if self.task:
                self.task["snapshot_count"] = int(self.task.get("snapshot_count") or 0) + 1
                should_publish = publish_mode == "always" or (publish_mode == "match" and matched)
                check_cancelled()
                if should_publish:
                    self.task.setdefault("search_attempts", []).append(attempt)
                    self.task["search_attempts"] = self.task["search_attempts"][-12:]
        LOGGER.info(
            "[snapshot] reference probe task_id=%r ann_id=%r stage=%r found=%s confidence=%r publish=%s image=%s",
            task_id, ann_id, stage, bool(comparison.get("found")),
            comparison.get("confidence"), bool(publish_mode == "always" or (publish_mode == "match" and matched)), capture_path,
        )
        return {
            "capture_id": capture_id,
            "capture_path": capture_path,
            "observation": observation,
            "comparison": comparison,
            "matched": matched,
            "attempt": attempt,
        }

    def _start_reference_snapshot_loop(self, driver, ann_id, objects, stop_event, result, stage="行进中抓拍检测"):
        """后台周期抓拍；明确命中即发布，到点交接保留在途结果，取消仍丢弃。"""
        reference = copy.deepcopy(self.task.get("reference") or {})
        task_id = (self.snapshot() or {}).get("id")

        def worker():
            consecutive_errors = 0
            # 线程由移动命令发送后的回调启动；再等满一个采样周期，让首帧确实来自途中。
            if stop_event.wait(FIND_SNAPSHOT_INTERVAL_SECONDS):
                return
            while not stop_event.is_set() and not self._canceled():
                cycle_started = time.monotonic()
                try:
                    probe = self._capture_reference_snapshot(
                        driver, reference, ann_id, objects, stage, publish_mode="none",
                    )
                except TaskCancelled:
                    break
                except Exception as exc:
                    if stop_event.is_set() or self._canceled():
                        break
                    consecutive_errors += 1
                    LOGGER.warning(
                        "[snapshot] reference probe failed task_id=%r ann_id=%r errors=%d/%d error=%s",
                        task_id, ann_id, consecutive_errors, FIND_SNAPSHOT_MAX_ERRORS, exc,
                    )
                    if consecutive_errors >= FIND_SNAPSHOT_MAX_ERRORS:
                        result["error"] = (
                            f"连续 {consecutive_errors} 次抓拍识别失败，已停止本次寻物：{exc}"
                        )
                        stop_event.set()
                        try:
                            if driver is not None:
                                driver.cancel_move()
                        except Exception:
                            pass
                        break
                else:
                    consecutive_errors = 0
                    # 到点 stop_event 只停止新增采集，不否决已经在处理的命中。
                    # 取消、失败或任务替换则不能发布结果或触发后续动作。
                    if self._canceled():
                        break
                    with self.lock:
                        if (not self.task or self.task.get("id") != task_id
                                or self.task.get("status") != "running"):
                            break
                    if stop_event.is_set() and not probe.get("matched"):
                        break
                    if probe.get("matched"):
                        with self.lock:
                            check_cancelled()
                            if (self._canceled() or not self.task
                                    or self.task.get("id") != task_id
                                    or self.task.get("status") != "running"):
                                break
                            if self.task:
                                self.task.setdefault("search_attempts", []).append(probe["attempt"])
                                self.task["search_attempts"] = self.task["search_attempts"][-12:]
                        LOGGER.info(
                            "[snapshot] single-frame match confirmed task_id=%r ann_id=%r "
                            "publish=True image=%s",
                            task_id, ann_id, probe["capture_path"],
                        )
                        already_stopped = stop_event.is_set()
                        result["match"] = probe["observation"]
                        result["comparison"] = probe["comparison"]
                        stop_event.set()
                        try:
                            if driver is not None and not already_stopped:
                                driver.cancel_move()
                        except Exception:
                            pass
                        break
                remaining = FIND_SNAPSHOT_INTERVAL_SECONDS - (time.monotonic() - cycle_started)
                if remaining > 0:
                    stop_event.wait(remaining)

        context = copy_context()
        def run_worker():
            try:
                context.run(worker)
            except TaskCancelled:
                pass
        thread = threading.Thread(target=run_worker, daemon=True, name=f"FindSnapshot-{ann_id}")
        with self.lock:
            check_cancelled()
            self._capture_workers.append((stop_event, thread))
            thread.start()
        return thread

    def _search_reference_at_point(self, driver, ann_id, objects):
        """到达目标点后做一次正式核验；由 observations 在前端只展示一次。"""
        if self._canceled():
            return None, None, True
        probe = self._capture_reference_snapshot(
            driver, self.task.get("reference") or {}, ann_id, objects,
            "到达点目标核验", publish_mode="always",
        )
        check_cancelled()
        observation = probe["observation"]
        matched = bool(probe["matched"])
        return observation if matched else None, observation, False

    def _run_patrol_hardware(self):
        """逐点导航并维护每个点的视觉基线；发现可信变化后立即停止巡逻。"""
        from jaka_robot.navigation.executor import PlanExecutor

        step_index, target_ids, count = self._patrol_spec()
        objects = {obj["ann_id"]: obj for obj in self._objects()}
        driver = self._task_camera_driver()
        with self.lock:
            self.driver = driver
        self._start_video_recording(driver)
        executor = PlanExecutor(self._objects(), driver)
        self._update_step(step_index, status="running", started_at=time.time())
        round_no = 0
        while count < 0 or round_no < count + 1:
            round_no += 1
            self._update(patrol_round=round_no, current_step=step_index)
            for ann_id in target_ids:
                if self._canceled():
                    self._update_step(step_index, status="canceled", finished_at=time.time())
                    self._update(status="canceled", current_target_ann_id=None, finished_at=time.time())
                    return
                self._update(current_target_ann_id=ann_id)
                with self.lock:
                    self.task["patrol_status_by_ann"][str(ann_id)] = "active"
                before_log = len(executor.log)
                fixed_pose = None
                if round_no == 1:
                    status = executor._do_navigate({
                        "type": "navigate", "target_ann_id": ann_id,
                        "use_viewpoint": bool(objects[ann_id].get("viewpoint")),
                        "_announce_arrival": False,
                    })
                else:
                    fixed_pose = copy.deepcopy(self.task.get("patrol_observation_poses", {}).get(str(ann_id)))
                    status = self._return_to_patrol_pose(driver, ann_id, fixed_pose)
                self._append_executor_logs(executor, before_log)
                if status != "succeeded":
                    self._update_step(step_index, status=status, finished_at=time.time())
                    if status in ("failed", "timeout"):
                        try:
                            driver.cancel_move()
                        except Exception:
                            pass
                    self._update(
                        status="canceled" if status == "canceled" else "aborted",
                        error=f"巡逻点 #{ann_id} 导航状态: {status}", finished_at=time.time(),
                    )
                    return

                if round_no == 1:
                    self.web.speak(f"到达{self._patrol_location(ann_id, objects)}")
                    before_observe = len(executor.log)
                    observe_status = executor._do_observe({
                        "type": "observe", "target_ann_id": ann_id,
                        "question": "确认巡逻目标在画面中，并拍摄适合与历史基线比较的现场环境。",
                        "fine_adjust": True, "_announce_observation": False,
                    })
                    self._append_executor_logs(executor, before_observe)
                    if observe_status != "succeeded":
                        self._update_step(step_index, status=observe_status, finished_at=time.time())
                        self._update(
                            status="error", current_target_ann_id=ann_id,
                            error=f"巡逻点 #{ann_id} 到点后未找到目标，已停止巡逻。",
                            finished_at=time.time(),
                        )
                        return
                current, capture_path = self._capture_patrol_at_pose(
                    driver, ann_id, round_no, objects, expected=fixed_pose,
                )
                baseline = self.task.get("patrol_baselines", {}).get(str(ann_id))
                if baseline is None:
                    self._set_patrol_baseline(ann_id, current)
                    continue
                comparison = guarded_call(self.web.compare_patrol_images,
                    self.web.capture_path(baseline["capture_id"]), capture_path, current["name"],
                )
                value = self._record_patrol_comparison(baseline, current, comparison)
                if value["abnormal"]:
                    self._finish_patrol_anomaly(step_index, value)
                    return
                self.web.speak("无异常")
        self._finish_patrol_normal(step_index, round_no)

    def _run_welcome_navigation(self, executor, step_index, ann_id, stage):
        """执行迎宾任务的一段导航，并同步任务步骤和执行日志。"""
        self._update(
            current_step=step_index,
            current_target_ann_id=ann_id,
            current_stage=stage,
        )
        self._update_step(step_index, status="running", started_at=time.time())
        before = len(executor.log)
        status = executor._do_navigate({
            "type": "navigate",
            "target_ann_id": ann_id,
            "use_viewpoint": False,
        })
        self._append_executor_logs(executor, before)
        self._update_step(step_index, status=status, finished_at=time.time())
        return status

    def _run_welcome_hardware(self):
        """前往接人点识别人像；主人在网页确认现场照片后前往送客点。"""
        from jaka_robot.navigation.executor import PlanExecutor

        objects = {int(obj["ann_id"]): obj for obj in self._objects()}
        pickup_ann_id = int(self.task["pickup_ann_id"])
        return_ann_id = int(self.task["return_ann_id"])
        driver = self._task_camera_driver()
        with self.lock:
            self.driver = driver
        self._start_video_recording(driver)
        executor = PlanExecutor(self._objects(), driver)

        status = self._run_welcome_navigation(
            executor, 0, pickup_ann_id, "前往接人点"
        )
        if status != "succeeded":
            if status in ("failed", "timeout"):
                try:
                    driver.cancel_move()
                except Exception:
                    pass
            self._update(
                status="canceled" if status == "canceled" else "aborted",
                error=status,
                finished_at=time.time(),
            )
            return
        if self._canceled():
            self._update(status="canceled", finished_at=time.time())
            return

        self._update(
            current_step=1,
            current_target_ann_id=pickup_ann_id,
            current_stage="已到接人点，等待目标人物",
        )
        self._update_step(1, status="running", started_at=time.time())
        consecutive_errors = 0
        accepted = False
        if not self._wait_cancellable(WELCOME_SNAPSHOT_INTERVAL_SECONDS):
            self._update_step(1, status="canceled", finished_at=time.time())
            self._update(status="canceled", finished_at=time.time())
            return
        while not self._canceled() and not accepted:
            cycle_started = time.monotonic()
            try:
                matched, _observation, _comparison = self._capture_welcome_snapshot(
                    driver, objects
                )
                consecutive_errors = 0
                self._update(last_detection_error=None)
            except Exception as exc:
                consecutive_errors += 1
                self._update(
                    current_stage="人物识别暂时失败，正在继续重试",
                    last_detection_error=str(exc),
                )
                LOGGER.warning(
                    "[welcome] person probe retry task_id=%r errors=%d error=%s",
                    (self.snapshot() or {}).get("id"),
                    consecutive_errors,
                    exc,
                )
                matched = False

            if self._canceled():
                break
            if matched:
                accepted = self._wait_welcome_confirmation(_observation)
                if accepted:
                    break

            remaining = WELCOME_SNAPSHOT_INTERVAL_SECONDS - (
                time.monotonic() - cycle_started
            )
            if remaining > 0 and not self._wait_cancellable(remaining):
                break

        if self._canceled():
            self._update_step(1, status="canceled", finished_at=time.time())
            self._update(
                status="canceled",
                current_stage="迎宾任务已取消",
                finished_at=time.time(),
            )
            return

        self.web.speak("好的，请跟我来。")
        status = self._run_welcome_navigation(
            executor, 2, return_ann_id, "带领客人返回"
        )
        if status != "succeeded":
            if status in ("failed", "timeout"):
                try:
                    driver.cancel_move()
                except Exception:
                    pass
            self._update(
                status="canceled" if status == "canceled" else "aborted",
                error=status,
                finished_at=time.time(),
            )
            return

        result = (
            f"已在{self.task.get('pickup_name')}接到目标人物，"
            f"并带领其返回{self.task.get('return_name')}。"
        )
        self._update(
            status="succeeded",
            current_step=None,
            current_target_ann_id=None,
            current_stage="迎宾任务完成",
            result_text=result,
            finished_at=time.time(),
        )
        self.web.speak("已到达，请慢走。")

    def _run_hardware(self):
        if self.task.get("kind") == "welcome":
            self._run_welcome_hardware()
            return
        if self.task.get("kind") == "find_object":
            self._run_find_object_hardware()
            return
        if self.task.get("kind") == "patrol":
            self._run_patrol_hardware()
            return
        from jaka_robot.navigation.chassis import JakaTCPDriver
        from jaka_robot.navigation.executor import PlanExecutor

        plan = self.task["plan"]
        need_camera = any(step.get("type") == "observe" for step in plan.get("steps", []))
        driver = (self._task_camera_driver() if (need_camera or TASK_VIDEO_ENABLED)
                  else TaskDriver(JakaTCPDriver(), self._task_cancel_check(), self.lock))
        with self.lock:
            self.driver = driver
        self._start_video_recording(driver)
        executor = PlanExecutor(self._objects(), driver)
        plan_steps = plan.get("steps", [])
        for index, step in enumerate(plan_steps):
            if self._canceled():
                self._update(status="canceled", finished_at=time.time())
                return
            self._update(current_step=index)
            self._update_step(index, status="running", started_at=time.time())
            before = len(executor.log)
            step_type = step["type"]
            if step_type == "navigate":
                status = executor._do_navigate(step)
            elif step_type == "cruise":
                status = executor._do_cruise(step)
            elif step_type == "observe":
                status = executor._do_observe(step)
            elif step_type == "return":
                status = executor._do_return()
            elif step_type == "cancel":
                executor._do_cancel()
                status = "canceled"
            else:
                status = "failed"
            check_cancelled()
            new_logs = executor.log[before:]
            with self.lock:
                self.task["logs"].extend([
                    {
                        "step_type": item.step_type,
                        "target_ann_id": item.target_ann_id,
                        "detail": item.detail,
                        "observation": item.observation,
                        "status": item.status,
                    }
                    for item in new_logs
                ])
            observe_logs = [item for item in new_logs if item.step_type == "observe"]
            if observe_logs:
                fallback_ann_id = step.get("target_ann_id")
                if fallback_ann_id is None and step_type == "cruise":
                    ids = list(step.get("target_ann_ids") or [])
                    fallback_ann_id = ids[-1] if ids else None
                observation_step = step if step_type == "observe" else {
                    "target_ann_id": fallback_ann_id,
                }
                self._save_observation(observation_step, observe_logs[-1])
            self._update_step(index, status=status, finished_at=time.time())
            if status != "succeeded":
                if status in ("failed", "timeout"):
                    try:
                        driver.cancel_move()
                    except Exception:
                        pass
                final = "canceled" if status == "canceled" else "aborted"
                error = status
                if status == "not_found" and observe_logs:
                    error = observe_logs[-1].observation or "到点后未找到目标"
                self._update(status=final, error=error, finished_at=time.time())
                return
        self._update(status="succeeded", current_step=None, finished_at=time.time())

    def _run_find_object_hardware(self):
        """真机按拟物体地图候选点逐点导航，每个候选点只拍一张核验参考物。"""
        from jaka_robot.navigation.executor import PlanExecutor

        objects = {obj["ann_id"]: obj for obj in self._objects()}
        driver = self._task_camera_driver()
        with self.lock:
            self.driver = driver
        self._start_video_recording(driver)
        executor = PlanExecutor(self._objects(), driver)
        for index, step in enumerate(self.task["steps"]):
            if self._canceled():
                self._update(status="canceled", finished_at=time.time())
                return
            ann_id = step["target_ann_id"]
            self._update(current_step=index, current_target_ann_id=ann_id)
            self._set_find_verdict(ann_id, "active")
            self._update_step(index, status="running", started_at=time.time())
            before = len(executor.log)
            stop_event = threading.Event()
            probe_result = {}
            probe_thread = None

            def start_transit_snapshots_after_move_command():
                nonlocal probe_thread
                self._resume_video_recording()
                self._update(current_search_stage="行进中抓拍检测")
                probe_thread = self._start_reference_snapshot_loop(
                    driver, ann_id, objects, stop_event, probe_result,
                    stage="行进中抓拍检测",
                )

            def stop_transit_snapshots_before_facing():
                stop_event.set()
                if probe_thread is not None:
                    probe_thread.join(timeout=30.0)
                if probe_thread is not None and probe_thread.is_alive():
                    raise RuntimeError("行进中抓拍线程未能在 30 秒内停止，已取消到点朝向修正")
                if not self._pause_video_recording():
                    raise RuntimeError("任务录像线程未能停止相机抓帧，已取消到点朝向修正")
                self._update(current_search_stage="到达目标点，正在正对目标")

            try:
                status = executor._do_navigate({
                    "type": "navigate", "target_ann_id": ann_id, "use_viewpoint": False,
                    "_announce_arrival": False,
                    "_on_motion_started": start_transit_snapshots_after_move_command,
                    "_on_translation_arrived": stop_transit_snapshots_before_facing,
                })
            finally:
                stop_event.set()
                if probe_thread is not None:
                    probe_thread.join(timeout=30.0)
                if probe_thread is not None and probe_thread.is_alive():
                    probe_result.setdefault("error", "行进中抓拍线程未能在 30 秒内停止")
            with self.lock:
                self.task["logs"].extend([
                    {
                        "step_type": item.step_type,
                        "target_ann_id": item.target_ann_id,
                        "detail": item.detail,
                        "observation": item.observation,
                        "status": item.status,
                    }
                    for item in executor.log[before:]
                ])
            check_cancelled()
            if probe_result.get("error"):
                self._update_step(index, status="failed", finished_at=time.time())
                self._update(
                    status="aborted", error=str(probe_result["error"]),
                    current_step=None, current_target_ann_id=None, current_search_stage=None,
                    finished_at=time.time(),
                )
                return
            match = probe_result.get("match")
            if match is not None:
                with self.lock:
                    self.task["checked_ann_ids"].append(ann_id)
                self._set_find_verdict(ann_id, "match")
                self._update_step(index, status="succeeded", finished_at=time.time())
                self._announce_find_observation(match, probe_result.get("comparison") or match)
                self._finish_find_object_match(index, match)
                return
            if status != "succeeded":
                self._update_step(index, status=status, finished_at=time.time())
                if status in ("failed", "timeout"):
                    try:
                        driver.cancel_move()
                    except Exception:
                        pass
                self._update(status="canceled" if status == "canceled" else "aborted", error=status, finished_at=time.time())
                return
            LOGGER.info("[find] navigation succeeded task_id=%r ann_id=%r", (self.snapshot() or {}).get("id"), ann_id)
            if self._canceled():
                self._update(status="canceled", finished_at=time.time())
                return
            match, observation, canceled = self._search_reference_at_point(driver, ann_id, objects)
            if canceled:
                self._update(status="canceled", finished_at=time.time())
                return
            if observation is None:
                raise RuntimeError(f"在候选点 #{ann_id} 没有生成有效寻物画面")
            with self.lock:
                self.task["checked_ann_ids"].append(ann_id)
            self._set_find_verdict(ann_id, observation["verdict"])
            self._update_step(index, status="uncertain" if observation["verdict"] == "uncertain" else "succeeded", finished_at=time.time())
            self._announce_find_observation(observation, observation)
            if match is not None:
                self._finish_find_object_match(index, match)
                return
        self._update(current_search_stage=None)
        self._finish_find_object_no_match()

    def robot_status(self) -> dict:
        if self.web.mock:
            return {
                "online": True,
                "pose": {"x": self.mock_pose[0], "y": self.mock_pose[1], "theta": self.mock_pose[2]},
                "move_status": self.task.get("status") if self.task else "idle",
                "estop_state": False,
                "track": copy.deepcopy(self.track),
            }
        try:
            from jaka_robot.navigation.chassis import JakaTCPDriver

            with self.chassis_status_lock:
                drive = self.manual_drive
                status = drive.status_snapshot() if drive else JakaTCPDriver().robot_status()
            if status is None:
                raise RuntimeError('自由移动底盘状态暂不可用')
            pose = status.get("current_pose") or {}
            point = [pose.get("x", 0.0), pose.get("y", 0.0), pose.get("theta", 0.0)]
            with self.lock:
                cleaned = self._clean_track([self.track[-1], point] if self.track else [point])
                if cleaned and (not self.track or len(cleaned) > 1):
                    self.track.append(cleaned[-1])
                self.track = self.track[-500:]
                track = copy.deepcopy(self.track)
            return {
                "online": True,
                "pose": {"x": point[0], "y": point[1], "theta": point[2]},
                "move_status": status.get("move_status"),
                "estop_state": _estop_flag(status.get("estop_state")),
                "battery": status.get("battery") or status.get("battery_percent"),
                "track": track,
            }
        except Exception as exc:
            return {"online": False, "error": str(exc), "track": copy.deepcopy(self.track)}

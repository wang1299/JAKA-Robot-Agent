"""Shared web settings, request validation, graph normalization and response parsing."""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urljoin

from jaka_robot.agent.routing import _json_text, _parse_model_json_object
from jaka_robot.paths import FRONTEND, PROJECT_ROOT
from jaka_robot.scene_graph.names import category_display_label, object_display_name

# ======================================================================
#  配置
# ======================================================================
HERE = PROJECT_ROOT
CAPTURE_DIR = HERE / "web_captures"
VIDEO_DIR = HERE / "web_videos"
MAP_ICON_DIR = FRONTEND / "assets" / "map_icons"
SLAM_CONFIG_PATH = HERE / "slam_calibration.json"
TRACK_HISTORY_PATH = HERE / "robot_tracks.json"
MAPPING_RUNS_DIR = HERE / "mapping_runs"
MAPPING_SERVER = os.getenv("JAKA_MAPPING_SERVER", "tcp://127.0.0.1:5560").strip()
MAPPING_RESULT_TIMEOUT = float(os.getenv("JAKA_MAPPING_RESULT_TIMEOUT", "1800"))
# 当前观察/录像统一使用头部相机。DG 是头部相机；VF 备注为手部相机。
HEAD_CAMERA_SN = os.getenv("JAKA_HEAD_CAM_SN", "SET_HEAD_CAMERA_SERIAL").strip()
HAND_CAMERA_SN = os.getenv("JAKA_HAND_CAM_SN", "SET_HAND_CAMERA_SERIAL").strip()
MAX_BODY_BYTES = 20 * 1024 * 1024
MAX_REFERENCE_BYTES = 6 * 1024 * 1024
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_AUDIO_SECONDS = 30
TASK_VIDEO_ENABLED = os.getenv("JAKA_RECORD_TASK_VIDEO", "1").strip().lower() not in {"0", "false", "no", "off"}
TASK_VIDEO_FPS = max(0.5, min(15.0, float(os.getenv("JAKA_TASK_VIDEO_FPS", "5"))))
TASK_VIDEO_MAX_WIDTH = max(320, int(os.getenv("JAKA_TASK_VIDEO_MAX_WIDTH", "960")))
# 巡逻复访必须复现首轮拍照位姿；超差则停止比较，不把视角差异报为环境异常。
PATROL_POSE_DISTANCE_TOLERANCE_M = 0.08
PATROL_POSE_THETA_TOLERANCE_RAD = math.radians(3)
FIND_SNAPSHOT_INTERVAL_SECONDS = max(0.5, float(os.getenv("JAKA_FIND_SNAPSHOT_INTERVAL_SECONDS", "1")))
FIND_SNAPSHOT_ATTEMPTS_PER_POINT = max(1, int(os.getenv("JAKA_FIND_SNAPSHOT_ATTEMPTS_PER_POINT", "2")))
FIND_SNAPSHOT_MAX_ERRORS = max(1, int(os.getenv("JAKA_FIND_SNAPSHOT_MAX_ERRORS", "3")))
# 行进中寻物采用单帧高置信触发；保留任务字段值 1 供前端/API 展示。
FIND_SNAPSHOT_CONFIRM_FRAMES = 1
WELCOME_SNAPSHOT_INTERVAL_SECONDS = max(
    0.5, float(os.getenv("JAKA_WELCOME_SNAPSHOT_INTERVAL_SECONDS", "1"))
)
WELCOME_QUESTION = os.getenv("JAKA_WELCOME_QUESTION", "你是小卡的朋友吗").strip() or "你是小卡的朋友吗"
WELCOME_PERSON_SYSTEM = (
    "你是迎宾机器人的严格人物外观比对器。图片1是目标人物参考图，图片2是现场广角图。"
    "采用瘦身CoT：先定位图片2中最可能的一个候选人物，再分别核对衣着、头脸与发型、配饰、体型。"
    "不要根据地点、性别、年龄或常见衣服颜色猜测身份。人物太小、模糊或遮挡时，必须明确写无法核对；"
    "普通黑色上衣、短发、戴眼镜等常见单项相似不能单独证明是同一人。"
    "本阶段只输出简短的观察与比对摘要，不输出JSON、found或confidence。"
)
WELCOME_PERSON_USER = (
    "请按“候选定位、衣着、头脸发型、配饰、体型、明确冲突”六项做简短比对。"
    "每个外观项目都要分别说明参考图和现场候选实际看到了什么；看不清就写无法核对。"
)
WELCOME_PERSON_JSON_SYSTEM = (
    "你是人物图像比对结果格式化器。把上一阶段的观察摘要转换成唯一一个合法JSON对象。"
    "只能使用摘要中明确写出的可见证据，不得补充、猜测或改变结论。"
    "JSON 示例中的‘参考图衣着’‘现场衣着’‘候选位置或无’等只是占位符，绝不能原样输出；"
    "无法从摘要确定的字段写‘无法核对’，相应比较写 unknown。"
    "match表示两边可见细节一致，mismatch表示有明确冲突，unknown表示任一边无法核对。"
    "只输出JSON，不要分析、Markdown、代码块、前后缀或多个JSON。"
)
WELCOME_PERSON_JSON_SCHEMA = (
    '{"candidate_visible":true,"candidate_region":"候选位置或无",'
    '"reference_upper_clothing":"参考图衣着",'
    '"candidate_upper_clothing":"现场衣着","upper_clothing":"match|mismatch|unknown",'
    '"reference_face_hair":"参考图头脸发型",'
    '"candidate_face_hair":"现场头脸发型","face_hair":"match|mismatch|unknown",'
    '"reference_accessories":"参考图配饰",'
    '"candidate_accessories":"现场配饰","accessories":"match|mismatch|unknown",'
    '"reference_body_shape":"参考图体型",'
    '"candidate_body_shape":"现场体型","body_shape":"match|mismatch|unknown",'
    '"contradictions":["明确冲突，没有则为空数组"],"reason":"简短依据"}'
)
WELCOME_PRESENCE_PROMPT = (
    "只查看这一张现场照片，不要考虑参考图或之前的对话。画面里是否存在真实的人？"
    "海报、标识、反光和人形图案都不是人。看不清时按无人处理。"
    '仅返回 JSON：{"person_visible":false,"person_count":0,'
    '"visible_evidence":"实际可见的人体部位和衣着；无人则为空"}'
)
WELCOME_RETRY_PROMPT = (
    "图1是目标人物参考照，图2是现场照片。只根据这两张图里的真实可见细节比对人物。"
    "先分别观察两图，不根据地点猜测身份。返回一个JSON对象，包含以下字段："
    "candidate_visible（布尔）、candidate_region（图2人物的具体位置）、"
    "reference_upper_clothing、candidate_upper_clothing、upper_clothing、"
    "reference_face_hair、candidate_face_hair、face_hair、"
    "reference_accessories、candidate_accessories、accessories、"
    "reference_body_shape、candidate_body_shape、body_shape、"
    "contradictions（字符串数组）、reason。四个对比字段只能填match、mismatch或unknown。"
    "描述字段必须写各图实际看到的颜色、款式或部位，绝不能写字段名、模板占位词或泛称；"
    "看不清写‘无法核对’并将比较设为unknown。不确定时不要猜测。仅输出JSON。"
)
WELCOME_AFFIRMATIVE_WORDS = (
    "是的", "是", "对的", "对", "没错", "我是", "我就是", "就是", "嗯",
    "好的", "好", "可以", "没问题",
)
WELCOME_NEGATIVE_WORDS = (
    "不是", "不对", "没有", "认错", "找错", "错了", "不认识", "不行", "不好",
    "否", "不是我", "我不是",
)
CAPTURE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SLAM_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
REFERENCE_IMAGE_TYPES = {
    ".png": ("image/png", b"\x89PNG\r\n\x1a\n"),
    ".jpg": ("image/jpeg", b"\xff\xd8"),
    ".jpeg": ("image/jpeg", b"\xff\xd8"),
    ".webp": ("image/webp", b"RIFF"),
}
MAP_ICON_NAMES = {
    "chair", "plant", "shrub", "case", "table", "coffeetable", "desk", "cabinet",
    "door", "window", "poster", "elevator", "light", "object", "pickup", "dropoff",
}
AUDIO_CONTENT_TYPES = {
    "audio/webm": ".webm",
    "audio/mp4": ".m4a",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
}


class AudioRequestError(ValueError):
    """可直接映射为 HTTP 状态码的手机音频请求错误。"""

    def __init__(self, message: str, status: HTTPStatus):
        super().__init__(message)
        self.status = status


def _decode_mobile_audio(audio_bytes: bytes) -> tuple[bytes, int]:
    """通过 ffmpeg 把浏览器录音转换为 16 kHz 单声道 PCM16。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("服务器未安装 ffmpeg，无法解码手机录音")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-t", str(MAX_AUDIO_SECONDS + 1),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        "-f", "s16le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(
            command,
            input=audio_bytes,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("手机录音解码超时") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        hint = detail[-1][:200] if detail else "未知格式错误"
        raise RuntimeError(f"手机录音解码失败：{hint}")
    pcm = result.stdout
    if not pcm:
        raise AudioRequestError("录音中没有可识别的音频", HTTPStatus.UNPROCESSABLE_ENTITY)
    duration_ms = round(len(pcm) / (2 * 16000) * 1000)
    if duration_ms > MAX_AUDIO_SECONDS * 1000:
        raise AudioRequestError(
            f"录音时长不能超过 {MAX_AUDIO_SECONDS} 秒",
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )
    return pcm, duration_ms
DEFAULT_SLAM_IMAGE_URL = "http://192.168.10.10:8809/maps/demo/3/map.png"
SLAM_IMAGE_URL = os.getenv("JAKA_SLAM_IMAGE_URL", DEFAULT_SLAM_IMAGE_URL).strip()
SLAM_YAML_URL = os.getenv("JAKA_SLAM_YAML_URL", urljoin(SLAM_IMAGE_URL, "map.yaml")).strip()
SLAM_FETCH_TIMEOUT = float(os.getenv("JAKA_SLAM_FETCH_TIMEOUT", "5"))

# 后端日志同时输出到终端和文件；网页端只显示面向用户的简短错误。
LOG_PATH = HERE / "robot_web.log"
LOGGER = logging.getLogger("jaka_vision")
if not LOGGER.handlers:
    LOGGER.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8", delay=True)
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)
    LOGGER.propagate = False


def _log_exception(context: str, exc: BaseException, include_traceback: bool = True, **fields):
    """记录可定位的后端异常，不把图片内容或 API 密钥写入日志。"""
    response = getattr(exc, "response", None)
    if response is not None:
        fields.setdefault("http_status", getattr(response, "status_code", None))
        headers = getattr(response, "headers", None)
        if headers:
            fields.setdefault("request_id", headers.get("x-request-id") or headers.get("request-id"))
        body = getattr(response, "text", None)
        if body:
            # 服务端有时只返回一行 Internal Server Error；保留有限长度便于定位，避免日志被图片/HTML撑爆。
            fields.setdefault("response_body", str(body)[:2000])
    if response is not None and body:
        fields.setdefault("response_body", str(body)[:2000])
    fields.setdefault("exception_type", type(exc).__name__)
    details = " ".join(f"{key}={value!r}" for key, value in fields.items() if value is not None)
    message = f"{context}: {exc}"
    if details:
        message += f" | {details}"
    LOGGER.error(message)
    if include_traceback:
        LOGGER.error("Traceback follows:\n%s", "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def _vision_completion(client, **kwargs):
    """调用视觉模型；结构化输出参数被服务端拒绝时自动无该参数重试一次。"""
    response_format = kwargs.pop("response_format", {"type": "json_object"})
    try:
        return client.chat.completions.create(response_format=response_format, **kwargs)
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
        if status != 500:
            raise
        LOGGER.warning("[vision] structured request returned HTTP 500; retrying without response_format")
        return client.chat.completions.create(**kwargs)

def _clean_old_captures(max_age_days=14, pinned=()):
    """启动时清理过旧图片(best-effort), 避免树莓派磁盘无限增长。"""
    if not CAPTURE_DIR.exists():
        return
    cutoff = time.time() - max_age_days * 86400
    patterns = {"*.jpg", *(f"*{suffix}" for suffix in REFERENCE_IMAGE_TYPES)}
    for pattern in patterns:
        for path in CAPTURE_DIR.glob(pattern):
            try:
                if not {f"/captures/{path.name}", f"/references/{path.name}"}.intersection(pinned) and path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass


def _image_size(path: Path) -> tuple[int, int]:
    """只用标准库读取 PNG/JPEG 尺寸，避免树莓派额外安装 Pillow。"""
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return int(width), int(height)
    if suffix in (".jpg", ".jpeg") and data.startswith(b"\xff\xd8"):
        index = 2
        while index + 9 < len(data):
            if data[index] != 0xFF:
                index += 1
                continue
            marker = data[index + 1]
            index += 2
            if marker in (0xD8, 0xD9):
                continue
            if index + 2 > len(data):
                break
            length = struct.unpack(">H", data[index:index + 2])[0]
            if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                if index + 7 > len(data):
                    break
                height, width = struct.unpack(">HH", data[index + 3:index + 7])
                return int(width), int(height)
            index += max(2, length)
    raise ValueError("SLAM 图片必须是有效的 PNG 或 JPEG")


def _parse_slam_yaml(text: str) -> dict:
    """解析底盘 map.yaml 的简单键值；仅提取地图配准必需字段。"""
    values = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    try:
        resolution = float(values["resolution"])
        origin = json.loads(values["origin"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("map.yaml 缺少有效的 resolution/origin") from exc
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("map.yaml resolution 必须是正数")
    if not isinstance(origin, list) or len(origin) < 3:
        raise ValueError("map.yaml origin 必须是 [x,y,yaw]")
    try:
        origin = [float(origin[0]), float(origin[1]), float(origin[2])]
    except (TypeError, ValueError) as exc:
        raise ValueError("map.yaml origin 含非数值") from exc
    if not all(math.isfinite(value) for value in origin):
        raise ValueError("map.yaml origin 必须是有限数值")
    return {
        "resolution": resolution,
        "origin": origin,
        "image": values.get("image", "map.png").strip("'\""),
        "map_type": values.get("map_type", ""),
        "create_time": values.get("create_time"),
        "modify_time": values.get("modify_time"),
    }


# ======================================================================
#  拟物体地图: 兼容 planner 格式和 ZMQ geometry 格式
# ======================================================================
def _normalized_ann_id(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _normalize_graph(data: dict, name="scene_graph.json") -> dict:
    """任意场景图 → planner 可用结构; 无二维世界坐标的对象不进入导航地图。"""
    raw = data.get("objects", [])
    objects = list(raw.values()) if isinstance(raw, dict) else list(raw or [])
    normalized = []
    for source in objects:
        if not isinstance(source, dict):
            continue
        obj = copy.deepcopy(source)
        geometry = obj.get("geometry") or {}
        center = obj.get("floor_xy") or geometry.get("center_world")
        if not isinstance(center, list) or len(center) < 2:
            continue
        try:
            x, y = float(center[0]), float(center[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        obj["ann_id"] = _normalized_ann_id(obj.get("ann_id"))
        obj["category"] = obj.get("category") or "Unknown"
        obj["category_label_zh"] = obj.get("category_label_zh") or category_display_label(obj["category"])
        # Presentation only: raw category, names, geometry and map hashes stay intact.
        obj["category_zh"] = object_display_name(obj)
        obj["func_desc"] = obj.get("func_desc") or ""
        obj["position"] = obj.get("position") or f"世界系({x:.1f},{y:.1f})"
        obj["floor_xy"] = [x, y]
        obj.setdefault("viewpoint", None)
        obj.setdefault("marker", None)
        if not obj.get("box3d"):
            center3 = geometry.get("center_world") or [x, y, 0.0]
            half = geometry.get("aabb_half_sizes_world") or [0.25, 0.25, 0.25]
            if len(center3) >= 3 and len(half) >= 3:
                obj["box3d"] = {
                    "center": [float(center3[0]), float(center3[1]), float(center3[2])],
                    "size": [float(half[0]) * 2, float(half[1]) * 2, float(half[2]) * 2],
                    "yaw": 0.0,
                }
        normalized.append(obj)
    if not normalized:
        raise ValueError(f"{name} 中没有带 floor_xy/center_world 的有效物体")
    portals = []
    raw_portals = data.get('doorways') or {}
    for portal in (raw_portals.values() if isinstance(raw_portals, dict) else raw_portals):
        if not isinstance(portal, dict) or portal.get('lifecycle') == 'deleted':
            continue
        center = portal.get('floor_xy') or (portal.get('geometry') or {}).get('center_world')
        if not isinstance(center, list) or len(center) < 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in center[:2]):
            continue
        if not isinstance(portal.get('portal_id'), str):
            continue
        nav_id = portal.get('navigation_ann_id')
        navigation_enabled = (portal.get('navigation_mode') == 'approach' and type(nav_id) is int and nav_id >= 0)
        if navigation_enabled:
            existing = next((obj for obj in normalized if obj['ann_id'] == nav_id), None)
            if existing and existing.get('source_portal_id') != portal['portal_id']:
                raise ValueError('门洞导航编号与现有对象冲突')
            if not existing:
                # An explicitly configured approach target, not proof the opening
                # is traversable. Existing accessible-point planning is retained.
                target = copy.deepcopy(portal)
                target.update(ann_id=nav_id, source_portal_id=portal['portal_id'],
                    category_zh=object_display_name(portal, category_label='门洞'),
                    floor_xy=list(center[:2]), lifecycle='active',
                    func_desc='门洞附近观察目标；通行未验证，不表示可穿越或进入。')
                target.pop('doorways', None)
                target.pop('navigation_pose', None)
                target = _normalize_graph({'objects':[target]}, name)['objects'][0]
                normalized.append(target)
        portals.append({'portal_id':portal['portal_id'], 'category':portal.get('category') or 'Doorway',
            'category_zh':object_display_name(portal, category_label='门洞'),
            'floor_xy':center[:2], 'anchor_ann_id':portal.get('anchor_ann_id'),
            'member_ids':portal.get('member_ids') or [], 'status':portal.get('status'),
            'navigation_ann_id':nav_id if navigation_enabled else None,
            'navigation_mode':'approach' if navigation_enabled else None,
            'traversability':portal.get('traversability') or 'not_verified', 'display_only':not navigation_enabled})
    return {
        "name": name,
        "frame": data.get("frame") or data.get("video_id") or "robot_map",
        "coordinate_frame_id": data.get("coordinate_frame_id"),
        "map_revision": data.get("map_revision"),
        "objects": normalized,
        "doorways": portals,
        "func_relationships": data.get("func_relationships") or (data.get("relationships") or {}).get("functional", []),
        "pos_relationships": data.get("pos_relationships") or (data.get("relationships") or {}).get("positional", []),
    }


def _step_target_ids(step: dict) -> list:
    if step.get("type") in ("cruise", "patrol"):
        return list(step.get("target_ann_ids") or [])
    target = step.get("target_ann_id")
    return [] if target is None else [target]


def _fallback_clarification(instruction: str, plan: dict, objects: list):
    """模型漏问时兜底: 同名的单目标导航必须先让用户选定 ann_id。"""
    if plan.get("clarification"):
        return plan["clarification"]
    object_by_id = {obj["ann_id"]: obj for obj in objects}
    explicit_ids = {
        int(value)
        for value in re.findall(r"(?:ann_id\s*[=:：]\s*|#|编号\s*)(\d+)", instruction, re.I)
    }
    for step in plan.get("steps", []):
        if step.get("type") not in ("navigate", "observe"):
            continue
        chosen = object_by_id.get(step.get("target_ann_id"))
        if not chosen:
            continue
        category_zh = str(chosen.get("category_zh") or "").strip().lower()
        category = str(chosen.get("category") or "").strip().lower()
        siblings = [
            obj for obj in objects
            if (category_zh and str(obj.get("category_zh") or "").strip().lower() == category_zh)
            or (category and str(obj.get("category") or "").strip().lower() == category)
        ]
        if len(siblings) < 2 or explicit_ids.intersection(obj["ann_id"] for obj in siblings):
            continue
        aliases = [value for value in (category_zh, category) if value]
        if not any(alias in instruction.lower() for alias in aliases):
            continue
        described = []
        for obj in siblings:
            fields = [str(obj.get("position") or ""), str(obj.get("func_desc") or "")]
            if obj.get("marker") is not None:
                fields.append(f"marker={obj['marker']}")
            if any(len(field) >= 2 and field in instruction for field in fields):
                described.append(obj["ann_id"])
        if len(set(described)) == 1:
            continue
        name = chosen.get("category_zh") or chosen.get("category") or "目标"
        return {
            "question": f"地图中有 {len(siblings)} 个{name}，请选择要前往哪一个。",
            "candidate_ann_ids": [obj["ann_id"] for obj in siblings],
        }
    return None


OBSERVATION_INTENT_WORDS = (
    "观察", "查看", "看一下", "看一看", "检查", "拍照", "现场情况", "现场环境", "汇报",
)


def _ensure_explicit_observation_steps(plan: dict, instruction: str) -> bool:
    """把模型遗漏的到点观察补成显式步骤，保证任务卡片与真实执行一致。"""
    if not any(word in str(instruction) for word in OBSERVATION_INTENT_WORDS):
        return False
    steps = list(plan.get("steps") or [])
    navigate_indexes = [index for index, step in enumerate(steps) if step.get("type") == "navigate"]
    if not navigate_indexes or any(step.get("type") == "observe" for step in steps):
        return False

    observe_all = any(word in str(instruction) for word in ("分别观察", "逐个观察", "依次观察", "每个"))
    target_indexes = set(navigate_indexes if observe_all else navigate_indexes[-1:])
    repaired = []
    for index, step in enumerate(steps):
        repaired.append(step)
        if index not in target_indexes:
            continue
        ann_id = step.get("target_ann_id")
        repaired.append({
            "type": "observe",
            "target_ann_id": ann_id,
            "focus": "目标当前状态及周围环境",
            "question": str(instruction),
            "fine_adjust": False,
            "capture_only": True,
        })
    plan["steps"] = repaired
    return True


PERSON_MATCH_WEIGHTS = {
    "upper_clothing": 0.40,
    "face_hair": 0.30,
    "accessories": 0.10,
    "body_shape": 0.20,
}


def _parse_welcome_presence_result(raw: str) -> dict:
    """The independent scene-only gate fails closed on malformed/ambiguous output."""
    value = _parse_model_json_object(raw)
    count = value.get("person_count") if isinstance(value, dict) else None
    evidence = str(value.get("visible_evidence") or "").strip() if isinstance(value, dict) else ""
    visible = bool(
        isinstance(value, dict)
        and value.get("person_visible") is True
        and type(count) is int and count >= 1
        and evidence and evidence not in {"实际可见的人体部位和衣着；无人则为空", "有人", "人"}
    )
    return {"person_visible": visible, "person_count": count if type(count) is int else 0,
            "visible_evidence": evidence[:200], "schema_valid": isinstance(value, dict)}


def _parse_person_reference_result(raw: str) -> dict:
    """从逐项外观比对计算人物置信度；不信任模型自报的 found/confidence。"""
    text = _json_text(raw).strip()
    value = None
    candidates = [text]
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace:last_brace + 1])
    for candidate in candidates:
        repaired = re.sub(r'"\s*:\s*=\s*', '":', candidate)
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        try:
            parsed = json.loads(repaired)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            value = parsed
            break
    if value is None:
        value = _parse_model_json_object(text)
    fallback = {
        "found": False,
        "candidate_visible": False,
        "candidate_region": "",
        "confidence": "low",
        "score": 0.0,
        "reason": "模型未返回完整的人物逐项比对，不能确认目标人物。",
        "comparisons": {},
        "contradictions": [],
        "schema_valid": False,
    }
    if not isinstance(value, dict):
        return fallback

    candidate_visible = value.get("candidate_visible")
    if isinstance(candidate_visible, str):
        normalized_visible = candidate_visible.strip().lower()
        if normalized_visible in {"true", "1", "yes", "是", "可见", "存在"}:
            candidate_visible = True
        elif normalized_visible in {"false", "0", "no", "否", "不可见", "不存在"}:
            candidate_visible = False
    region = str(value.get("candidate_region") or "").strip()[:300]
    reference_features = value.get("reference_features")
    candidate_features = value.get("candidate_features")
    comparisons = value.get("comparisons")
    contradictions_raw = value.get("contradictions")
    if not isinstance(reference_features, dict):
        reference_features = {
            key: value.get(f"reference_{key}")
            for key in PERSON_MATCH_WEIGHTS
        }
    if not isinstance(candidate_features, dict):
        candidate_features = {
            key: value.get(f"candidate_{key}")
            for key in PERSON_MATCH_WEIGHTS
        }
    if not isinstance(comparisons, dict):
        comparisons = {
            key: value.get(key, value.get(f"{key}_comparison"))
            for key in PERSON_MATCH_WEIGHTS
        }
    if isinstance(contradictions_raw, str):
        contradiction_text = contradictions_raw.strip()
        contradictions_raw = (
            []
            if not contradiction_text
            or contradiction_text.lower() in {"无", "没有", "none", "no"}
            else [contradiction_text]
        )
    if (
        not isinstance(candidate_visible, bool)
        or not isinstance(reference_features, dict)
        or not isinstance(candidate_features, dict)
        or not isinstance(comparisons, dict)
        or not isinstance(contradictions_raw, list)
    ):
        fallback["candidate_visible"] = candidate_visible is True
        fallback["candidate_region"] = region
        return fallback

    state_aliases = {
        "match": "match",
        "匹配": "match",
        "一致": "match",
        "same": "match",
        "mismatch": "mismatch",
        "不匹配": "mismatch",
        "冲突": "mismatch",
        "different": "mismatch",
        "unknown": "unknown",
        "未知": "unknown",
        "不可见": "unknown",
        "无法判断": "unknown",
        "unclear": "unknown",
    }
    normalized = {}
    descriptions_complete = True
    unknown_markers = (
        "无法核对", "无法看到", "无法判断", "看不清", "不可见", "不清楚", "未说明",
        "unknown", "unclear", "not visible",
    )
    mismatch_markers = ("不一致", "明显不同", "存在冲突", "mismatch")
    for key in PERSON_MATCH_WEIGHTS:
        raw_state = str(comparisons.get(key) or "").strip().lower()
        normalized[key] = state_aliases.get(raw_state, "")
        reference_description = str(reference_features.get(key) or "").strip()
        candidate_description = str(candidate_features.get(key) or "").strip()
        combined_description = (
            f"{reference_description} {candidate_description}"
        ).lower()
        if any(marker in combined_description for marker in unknown_markers):
            normalized[key] = "unknown"
        elif any(marker in combined_description for marker in mismatch_markers):
            normalized[key] = "mismatch"
        if not normalized[key]:
            descriptions_complete = False
        if not reference_description:
            descriptions_complete = False
        if not candidate_description:
            descriptions_complete = False

    if not descriptions_complete:
        fallback["candidate_visible"] = candidate_visible
        fallback["candidate_region"] = region
        fallback["comparisons"] = normalized
        return fallback

    # Some local-model responses copy the requested JSON example verbatim. Those
    # labels are not visual observations and must never produce a 1.0 match.
    if region in {"候选位置或无", "无"} or any(
        str(reference_features.get(key) or "").strip() == f"参考图{label}"
        or str(candidate_features.get(key) or "").strip() == f"现场{label}"
        for key, label in (("upper_clothing", "衣着"), ("face_hair", "头脸发型"),
                           ("accessories", "配饰"), ("body_shape", "体型"))
    ):
        fallback["reason"] = "模型返回了 JSON 模板占位文字，缺少真实画面证据。"
        fallback["candidate_visible"] = candidate_visible
        fallback["candidate_region"] = region
        fallback["comparisons"] = normalized
        return fallback

    score = sum(
        PERSON_MATCH_WEIGHTS[key]
        for key, state in normalized.items()
        if state == "match"
    )
    observable_weight = sum(
        PERSON_MATCH_WEIGHTS[key]
        for key, state in normalized.items()
        if state != "unknown"
    )
    mismatch_weight = sum(
        PERSON_MATCH_WEIGHTS[key]
        for key, state in normalized.items()
        if state == "mismatch"
    )
    contradictions = [
        str(item).strip()[:160]
        for item in contradictions_raw[:8]
        if str(item).strip()
    ]

    found = bool(
        candidate_visible
        and score >= 0.80
        and observable_weight >= 0.80
        and mismatch_weight == 0.0
        and not contradictions
    )
    if found:
        confidence = "high"
    elif (
        candidate_visible
        and score >= 0.55
        and mismatch_weight <= 0.20
        and not contradictions
    ):
        confidence = "medium"
    else:
        confidence = "low"

    reason = str(value.get("reason") or "").strip()[:500]
    if not reason:
        reason = (
            f"程序计分 {score:.2f}，可核对权重 {observable_weight:.2f}，"
            f"冲突权重 {mismatch_weight:.2f}。"
        )
    return {
        "found": found,
        "candidate_visible": candidate_visible,
        "candidate_region": region,
        "confidence": confidence,
        "score": round(score, 2),
        "observable_weight": round(observable_weight, 2),
        "mismatch_weight": round(mismatch_weight, 2),
        "reason": reason,
        "reference_features": reference_features,
        "candidate_features": candidate_features,
        "comparisons": normalized,
        "contradictions": contradictions,
        "schema_valid": True,
    }

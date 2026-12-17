"""JAKA Vision application state and lazy hardware access."""
from __future__ import annotations

import base64
import copy
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from jaka_robot.agent.map_tools import FILTER_SCHEMA, MapEvidence
from jaka_robot.agent.routing import (
    FIND_OBJECT_WORDS,
    FIND_TARGET_COT_MAX_TOKENS,
    FIND_TARGET_COT_SYSTEM,
    FIND_TARGET_COT_USER,
    ROUTER_PROMPT,
    _fallback_route_mode,
    _find_target_label_from_instruction,
    _has_find_object_intent,
    _history_lines,
    _is_reference_find_request,
    _json_text,
    _map_query,
    _mock_route_mode,
    _parse_find_object_result,
    _parse_patrol_result,
    _parse_route_decision,
    _project_metric_query,
)
from jaka_robot.agent.runner import AgentRunner, Tool, ToolInputError, clean_history
from jaka_robot.agent.runtime import TaskCancelled, check_cancelled, guarded_call
from jaka_robot.agent.skills import skill_resources, skill_summary, skill_tools
from jaka_robot.perception.journal import PerceptionJournal, perception_input
from jaka_robot.scene_graph.names import object_display_name
from jaka_robot.web.common import (
    CAPTURE_DIR,
    CAPTURE_ID_RE,
    HERE,
    LOGGER,
    MAX_REFERENCE_BYTES,
    REFERENCE_IMAGE_TYPES,
    SLAM_CONFIG_PATH,
    SLAM_FETCH_TIMEOUT,
    SLAM_IMAGE_TYPES,
    SLAM_IMAGE_URL,
    SLAM_YAML_URL,
    VIDEO_DIR,
    WELCOME_PERSON_JSON_SCHEMA,
    WELCOME_PERSON_JSON_SYSTEM,
    WELCOME_PERSON_SYSTEM,
    WELCOME_PERSON_USER,
    WELCOME_PRESENCE_PROMPT,
    WELCOME_RETRY_PROMPT,
    WELCOME_SNAPSHOT_INTERVAL_SECONDS,
    AudioRequestError,
    _decode_mobile_audio,
    _image_size,
    _log_exception,
    _normalize_graph,
    _parse_person_reference_result,
    _parse_slam_yaml,
    _parse_welcome_presence_result,
    _vision_completion,
)
from jaka_robot.web.mapping import MappingManager
from jaka_robot.web.tasks import RobotTaskManager


# ======================================================================
#  硬件 / 模型能力: 全部懒加载, 请求结束立即释放相机
# ======================================================================
class RobotWebState:
    """跨 HTTP 请求共享的硬件锁与语音实例。"""

    def __init__(self, mock=False):
        self.mock = mock
        self.map_transition_lock = threading.RLock()
        self.camera_lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.voice_lock = threading.Lock()
        self.agent_lock = threading.Lock()
        self.agent_sessions = {}
        from jaka_robot.agent.memory import ConversationStore
        self.conversation_store = ConversationStore(os.getenv('JAKA_CONVERSATION_DB', str(HERE / 'conversation_data' / 'conversations.sqlite3')))
        self.conversation_store.claim_runtime()
        self.conversation_store.recover()
        from jaka_robot.web.evidence import source_revision
        revision = source_revision()
        try:
            self.perception = PerceptionJournal(self.conversation_store.path.parent/'perception.sqlite3',
                                                mode='mock' if mock else 'hardware', source_revision=revision)
        except Exception as exc:
            from jaka_robot.perception.journal import UnavailableJournal
            LOGGER.exception('[perception] evidence storage unavailable; existing robot workflow continues')
            self.perception = UnavailableJournal('mock' if mock else 'hardware', revision,
                                                  type(exc).__name__+': evidence storage unavailable')
        from jaka_robot.agent.media import MediaArchive
        self.media_archive = MediaArchive(self.conversation_store,
            os.getenv('JAKA_MEDIA_ROOT', str(self.conversation_store.path.parent / 'media')),
            CAPTURE_DIR, VIDEO_DIR)
        from jaka_robot.scene_graph.evidence import ObjectEvidenceReader
        self.object_evidence_reader = ObjectEvidenceReader(self.media_archive.root)
        self.graph_lock = threading.RLock()
        self.slam_lock = threading.RLock()
        self.voice = None
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        # Browser-only historical conversations may be imported on a later visit.
        # Do not age-delete their photos before their ownership has been migrated.
        # Media retention is explicit maintenance now, not a startup side effect.
        self.graph = self._load_initial_graph()
        self.slam_image_path = None
        self.slam_calibration = None
        self.slam_metadata = None
        self.slam_fetched_at = None
        self.slam_fetch_error = None
        self._load_slam_image()
        self.tasks = RobotTaskManager(self)
        self.mapping = MappingManager(self)
        from jaka_robot.scene_graph.updates import MapUpdateManager, load_config
        self.map_updates = MapUpdateManager(
            self.conversation_store.path.parent/'map_update_queue', self.media_archive.root,
            load_config(), baseline=self.raw_graph_snapshot, slam_signature=self.map_slam_signature,
            apply_map=self.apply_task_map, notify=self.notify_map_update,
            can_apply=lambda: not self.tasks.is_busy() and not self.mapping.is_busy(),
            transition_lock=self.map_transition_lock)
        self.map_updates.perception = self.perception
        # 默认固定使用脚本目录中的去噪 slam.png；确需底盘原图时显式设置 JAKA_SLAM_AUTO_FETCH=1。
        if not self.mock and SLAM_IMAGE_URL and os.getenv("JAKA_SLAM_AUTO_FETCH", "0") == "1":
            threading.Thread(target=self._auto_refresh_slam, daemon=True, name="SlamMapFetch").start()

    def _default_slam_calibration(self, width: int, height: int) -> dict:
        """没有元数据时先按拟物体范围铺开，用户再在网页中精确标定。"""
        if (width, height) == (2502, 2797):
            # 当前 demo/3 地图的底盘 map.yaml 权威参数；断网使用本地 slam.png 时仍能对齐。
            return {
                "origin_x": -31.062019,
                "origin_y": -39.285198,
                "resolution": 0.03,
                "rotation": 0.0,
                "opacity": 0.58,
            }
        points = [obj["floor_xy"] for obj in self.graph["objects"]]
        min_x = min(float(point[0]) for point in points)
        max_x = max(float(point[0]) for point in points)
        min_y = min(float(point[1]) for point in points)
        max_y = max(float(point[1]) for point in points)
        range_x = max(4.0, max_x - min_x)
        range_y = max(4.0, max_y - min_y)
        resolution = max(range_x * 1.16 / width, range_y * 1.16 / height)
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        return {
            "origin_x": center_x - width * resolution / 2,
            "origin_y": center_y - height * resolution / 2,
            "resolution": resolution,
            "rotation": 0.0,
            "opacity": 0.58,
        }

    def _load_slam_image(self):
        """优先读取保存配置，其次自动发现脚本同目录下的 slam.png。"""
        config = {}
        try:
            if SLAM_CONFIG_PATH.exists():
                config = json.loads(SLAM_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[slam] 忽略无效标定配置: {exc}")
        candidates = []
        env_path = os.getenv("JAKA_WEB_SLAM_IMAGE", "").strip()
        if env_path:
            candidates.append(Path(env_path).expanduser())
        # 默认优先采用人工确认过、去噪后的固定底图；slam_live 仅作为后备或手动刷新结果。
        candidates.append(HERE / "slam.png")
        configured = str(config.get("image") or "").strip()
        if configured and Path(configured).name == configured:
            candidates.append(HERE / configured)
        candidates.extend(HERE / name for name in (
            "slam_live.png", "slam_live.jpg", "slam.jpg", "slam.jpeg",
        ))
        path = next((value.resolve() for value in candidates if value.is_file()), None)
        if path is None:
            return
        try:
            width, height = _image_size(path)
        except Exception as exc:
            print(f"[slam] 跳过 {path.name}: {exc}")
            return
        defaults = self._default_slam_calibration(width, height)
        use_saved = (width, height) != (2502, 2797) or config.get("calibration_version") == 3
        calibration = {}
        for key, default in defaults.items():
            try:
                value = float(config.get(key, default) if use_saved else default)
                calibration[key] = value if math.isfinite(value) else default
            except (TypeError, ValueError):
                calibration[key] = default
        if calibration["resolution"] <= 0:
            calibration["resolution"] = defaults["resolution"]
        calibration["opacity"] = min(1.0, max(0.05, calibration["opacity"]))
        self.slam_image_path = path
        self.slam_calibration = calibration
        print(f"[slam] 已加载 {path.name} ({width}x{height})，等待/沿用网页标定")

    def slam_snapshot(self) -> dict:
        with self.slam_lock:
            path = self.slam_image_path
            if path is None or not path.exists() or self.slam_calibration is None:
                return {
                    "available": False,
                    "source_url": SLAM_IMAGE_URL,
                    "metadata_url": SLAM_YAML_URL,
                    "fetch_error": self.slam_fetch_error,
                }
            width, height = _image_size(path)
            return {
                "available": True,
                "name": path.name,
                "width": width,
                "height": height,
                "image_url": f"/slam-map/image?v={path.stat().st_mtime_ns}",
                "calibration": copy.deepcopy(self.slam_calibration),
                "source_url": SLAM_IMAGE_URL,
                "metadata_url": SLAM_YAML_URL,
                "metadata": copy.deepcopy(self.slam_metadata),
                "fetched_at": self.slam_fetched_at,
                "fetch_error": self.slam_fetch_error,
            }

    def reload_local_slam(self) -> dict:
        """重新读取脚本目录中的固定底图，避免网页刷新按钮切回未去噪的底盘图片。"""
        with self.slam_lock:
            self.slam_metadata = None
            self.slam_fetched_at = None
            self.slam_fetch_error = None
            self._load_slam_image()
        return self.slam_snapshot()

    def slam_image(self) -> tuple[bytes, str]:
        with self.slam_lock:
            if self.slam_image_path is None or not self.slam_image_path.exists():
                raise FileNotFoundError("尚未加载 SLAM 地图图片")
            content_type = SLAM_IMAGE_TYPES.get(self.slam_image_path.suffix.lower())
            if not content_type:
                raise ValueError("不支持的 SLAM 图片格式")
            return self.slam_image_path.read_bytes(), content_type

    def _auto_refresh_slam(self):
        try:
            result = self.refresh_slam_from_chassis()
            print(f"[slam] 已从底盘刷新 {result['name']} ({result['width']}x{result['height']})")
        except Exception as exc:
            self.slam_fetch_error = str(exc)
            print(f"[slam] 底盘地图抓取失败，继续使用本地图片: {exc}")

    def refresh_slam_from_chassis(self) -> dict:
        """成对抓取 map.yaml + 图片，以底盘 origin/resolution 做权威配准。"""
        parsed = urlparse(SLAM_IMAGE_URL)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("JAKA_SLAM_IMAGE_URL 必须是有效的 HTTP/HTTPS 地址")
        yaml_parsed = urlparse(SLAM_YAML_URL)
        if yaml_parsed.scheme not in ("http", "https") or not yaml_parsed.hostname:
            raise ValueError("JAKA_SLAM_YAML_URL 必须是有效的 HTTP/HTTPS 地址")
        yaml_request = Request(
            SLAM_YAML_URL,
            headers={"User-Agent": "JAKA-Vision/1.0", "Accept": "text/yaml,text/plain,*/*;q=0.5"},
        )
        with urlopen(yaml_request, timeout=max(1.0, SLAM_FETCH_TIMEOUT)) as response:
            yaml_payload = response.read(64 * 1024 + 1)
        if not yaml_payload or len(yaml_payload) > 64 * 1024:
            raise ValueError("底盘返回的 map.yaml 为空或过大")
        try:
            metadata = _parse_slam_yaml(yaml_payload.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError("底盘 map.yaml 不是 UTF-8 文本") from exc
        image_url = urljoin(SLAM_YAML_URL, metadata["image"])
        request = Request(
            image_url,
            headers={"User-Agent": "JAKA-Vision/1.0", "Accept": "image/png,image/jpeg;q=0.9"},
        )
        with urlopen(request, timeout=max(1.0, SLAM_FETCH_TIMEOUT)) as response:
            payload = response.read(14 * 1024 * 1024 + 1)
            content_type = str(response.headers.get("Content-Type") or "").split(";", 1)[0].lower()
        if not payload or len(payload) > 14 * 1024 * 1024:
            raise ValueError("底盘返回的 SLAM 图片为空或超过 14 MB")
        if payload.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix = ".png"
        elif payload.startswith(b"\xff\xd8"):
            suffix = ".jpg"
        else:
            raise ValueError(f"底盘返回的不是 PNG/JPEG（Content-Type={content_type or '未知'}）")
        temp = HERE / f".slam_fetch_{uuid.uuid4().hex}{suffix}"
        final = HERE / f"slam_live{suffix}"
        try:
            temp.write_bytes(payload)
            width, height = _image_size(temp)
            with self.slam_lock:
                temp.replace(final)
                self.slam_image_path = final.resolve()
                opacity = float((self.slam_calibration or {}).get("opacity", 0.58))
                origin = metadata["origin"]
                self.slam_calibration = {
                    "origin_x": origin[0],
                    "origin_y": origin[1],
                    "resolution": metadata["resolution"],
                    "rotation": math.degrees(origin[2]),
                    "opacity": min(1.0, max(0.05, opacity)),
                }
                self.slam_metadata = metadata
                self.slam_fetched_at = time.time()
                self.slam_fetch_error = None
                self._save_slam_config()
        finally:
            if temp.exists():
                temp.unlink()
        return self.slam_snapshot()

    def upload_slam_image(self, name: str, encoded: str) -> dict:
        suffix = Path(name).suffix.lower()
        if suffix not in SLAM_IMAGE_TYPES:
            raise ValueError("SLAM 图片仅支持 PNG 或 JPEG")
        try:
            payload = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError("SLAM 图片不是合法 Base64") from exc
        if not payload or len(payload) > 14 * 1024 * 1024:
            raise ValueError("SLAM 图片为空或超过 14 MB")
        temp = HERE / f".slam_upload_{uuid.uuid4().hex}{suffix}"
        final = HERE / f"slam_uploaded{suffix}"
        try:
            temp.write_bytes(payload)
            width, height = _image_size(temp)
            temp.replace(final)
        finally:
            if temp.exists():
                temp.unlink()
        self.slam_image_path = final.resolve()
        self.slam_calibration = self._default_slam_calibration(width, height)
        self.slam_metadata = None
        self._save_slam_config()
        return self.slam_snapshot()

    def _save_slam_config(self):
        if self.slam_image_path is None or self.slam_calibration is None:
            return
        value = {"calibration_version": 3, "image": self.slam_image_path.name, **self.slam_calibration}
        SLAM_CONFIG_PATH.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    def update_slam_calibration(self, value: dict) -> dict:
        if self.slam_image_path is None or self.slam_calibration is None:
            raise RuntimeError("请先加载 SLAM 地图图片")
        calibration = {}
        for key in ("origin_x", "origin_y", "resolution", "rotation", "opacity"):
            try:
                number = float(value.get(key))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"SLAM 标定参数 {key} 无效") from exc
            if not math.isfinite(number):
                raise ValueError(f"SLAM 标定参数 {key} 必须是有限数值")
            calibration[key] = number
        if not 0.0001 <= calibration["resolution"] <= 10:
            raise ValueError("米/像素必须在 0.0001 到 10 之间")
        if not 0.05 <= calibration["opacity"] <= 1:
            raise ValueError("透明度必须在 0.05 到 1 之间")
        calibration["rotation"] = ((calibration["rotation"] + 180) % 360) - 180
        self.slam_calibration = calibration
        self._save_slam_config()
        return self.slam_snapshot()

    def reset_slam_calibration(self) -> dict:
        if self.slam_image_path is None:
            raise RuntimeError("请先加载 SLAM 地图图片")
        if self.slam_metadata:
            origin = self.slam_metadata["origin"]
            opacity = float((self.slam_calibration or {}).get("opacity", 0.58))
            self.slam_calibration = {
                "origin_x": origin[0],
                "origin_y": origin[1],
                "resolution": self.slam_metadata["resolution"],
                "rotation": math.degrees(origin[2]),
                "opacity": min(1.0, max(0.05, opacity)),
            }
        else:
            width, height = _image_size(self.slam_image_path)
            self.slam_calibration = self._default_slam_calibration(width, height)
        self._save_slam_config()
        return self.slam_snapshot()

    def _load_initial_graph(self):
        preferred = os.getenv("JAKA_WEB_GRAPH", "zmq_scene_graph.json")
        candidates = []
        if not os.getenv('JAKA_WEB_GRAPH'):
            queue = self.conversation_store.path.parent/'map_update_queue'
            for marker in ('ACTIVATING.json', 'ACTIVE.json'):
                try:
                    activation = json.loads((queue/marker).read_text(encoding='utf-8'))
                    source = Path(activation['graph_path']).resolve()
                    if source.suffix != '.json' or not any(source.is_relative_to(p.resolve())
                            for p in (HERE, self.conversation_store.path.parent)):
                        raise ValueError('invalid persisted map path')
                    from jaka_robot.scene_graph.protocol import digest_json
                    raw = json.loads(source.read_text(encoding='utf-8'))
                    if digest_json(raw) == activation['active_hash']:
                        candidates.append(source)
                        break
                except FileNotFoundError:
                    pass
                except Exception as exc:
                    LOGGER.warning('[map-update] persisted map activation unavailable: %s', exc)
        for name in (preferred, "zmq_scene_graph.json", "scene_graph_real.json", "scene_graph_sample.json"):
            path = HERE / name
            if path not in candidates:
                candidates.append(path)
        if self.mock and not os.getenv("JAKA_WEB_GRAPH"):
            candidates.append(HERE / "demo" / "scene.json")
        for path in candidates:
            try:
                with path.open("r", encoding="utf-8") as handle:
                    raw = json.load(handle)
                graph = _normalize_graph(raw, path.name)
                self.graph_raw, self.graph_path = raw, path
                return graph
            except Exception as exc:
                print(f"[map] 跳过 {path.name}: {exc}")
        raise RuntimeError("找不到可用场景图; 请放置 zmq_scene_graph.json 或设置 JAKA_WEB_GRAPH")

    def graph_snapshot(self, *, include_object_edit=False):
        with self.graph_lock:
            graph = copy.deepcopy(self.graph)
            if include_object_edit:
                from jaka_robot.scene_graph.protocol import can_remove_map_object, digest_json
                raw = self.graph_raw
                raw_objects = raw.get('objects', {})
                removed = raw.get('manual_object_archive', {}).get('objects', {})
                graph['object_edit'] = {'map_hash': digest_json(raw), 'available': not self.mock,
                    'removable_ids': [obj['ann_id'] for obj in raw_objects.values()
                                      if can_remove_map_object(raw, obj)] if isinstance(raw_objects, dict) else [],
                    'removed': [{'ann_id': obj['ann_id'], 'name': object_display_name(obj),
                                 'floor_xy': obj['geometry']['center_world'][:2]} for obj in removed.values()]}
        graph["snapshot"] = MapEvidence(graph).version
        return graph

    def raw_graph_snapshot(self):
        with self.graph_lock:
            return copy.deepcopy(self.graph_raw)

    def map_slam_signature(self):
        from jaka_robot.scene_graph.protocol import digest_file, digest_json
        slam = self.slam_snapshot()
        with self.slam_lock:
            path = self.slam_image_path
            signature = (str(path), path.stat().st_size, path.stat().st_mtime_ns) if path and path.exists() else None
            if signature != getattr(self, '_map_slam_file_signature', None):
                self._map_slam_image_hash = digest_file(path) if signature else None
                self._map_slam_file_signature = signature
            image_hash = getattr(self, '_map_slam_image_hash', None)
        calibration = {k: v for k, v in (slam.get('calibration') or {}).items() if k != 'opacity'}
        return digest_json({'metadata': slam.get('metadata'), 'calibration': calibration,
                            'map_image_sha256': image_hash})

    def notify_map_update(self, task_id, cid, progress):
        with self.tasks.lock:
            if self.tasks.task and self.tasks.task['id'] == task_id:
                self.tasks.task['map_update'] = copy.deepcopy(progress)
            self.conversation_store.patch_task_map_update(task_id, cid, progress)

    def apply_task_map(self, raw, revision, previous, *, rollback=False):
        from jaka_robot.scene_graph.protocol import atomic_json, digest_json, validate_scene
        with self.map_transition_lock:
            if self.tasks.is_busy() or self.mapping.is_busy():
                return None
            root = self.map_updates.root
            if not rollback:
                expected = previous.get('active_hash') or self.map_updates.config['verified_base_map_sha256']
                if digest_json(self.graph_raw) != expected:
                    raise ValueError('当前地图已变化，拒绝覆盖')
            if digest_json(json.loads(self.graph_path.read_text(encoding='utf-8'))) != digest_json(self.graph_raw):
                raise ValueError('磁盘地图被外部修改，拒绝覆盖尚未加载的修改')
            validate_scene(raw)
            graph = _normalize_graph(raw, self.graph_path.name)
            versions = root/'versions'
            versions.mkdir(exist_ok=True)
            if not (versions/'baseline.json').exists():
                atomic_json(versions/'baseline.json', self.graph_raw)
            atomic_json(versions/(revision+'.json'), raw)
            generation = (raw.get('task_map_branch') or {}).get('update_generation')
            activated = {'revision': revision, 'active_hash': digest_json(raw), 'paused': rollback and not generation,
                         'update_generation': generation,
                         'activated_at': time.time(), 'previous_revision': previous.get('revision'),
                         'graph_path': str(self.graph_path.resolve())}
            atomic_json(root/'ACTIVATING.json', activated)
            # Disk commit precedes the pointer/runtime change; journal repairs a crash.
            atomic_json(self.graph_path, raw)
            atomic_json(root/'ACTIVE.json', activated)
            with self.graph_lock:
                self.graph_raw, self.graph = copy.deepcopy(raw), graph
            (root/'ACTIVATING.json').unlink(missing_ok=True)
            LOGGER.info('[map-update] activated revision=%s rollback=%s', revision, rollback)
            return activated

    def map_files(self):
        """列出脚本目录下可转换为导航地图的 JSON, 大文件只在选择时完整返回。"""
        names = []
        for path in sorted(HERE.glob("*.json")):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    _normalize_graph(json.load(handle), path.name)
                names.append(path.name)
            except Exception:
                continue
        return names

    def select_map(self, name: str):
        with self.map_transition_lock:
            return self._select_map_locked(name)

    def _select_map_locked(self, name: str):
        if self.tasks.is_busy() or self.mapping.is_busy():
            raise RuntimeError("任务执行期间不能切换地图")
        if (self.map_updates.root/'ROLLBACK_PENDING.json').exists():
            raise ValueError('地图正在同步，请稍后再切换')
        safe_name = Path(name).name
        if safe_name != name or not safe_name.lower().endswith(".json"):
            raise ValueError("地图文件名非法")
        path = HERE / safe_name
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
            graph = _normalize_graph(raw, safe_name)
        with self.graph_lock:
            self.graph = graph
            self.graph_raw, self.graph_path = raw, path
        return self.graph_snapshot()

    def upload_map(self, name: str, data: dict):
        with self.map_transition_lock:
            return self._upload_map_locked(name, data)

    def _upload_map_locked(self, name: str, data: dict):
        if self.tasks.is_busy() or self.mapping.is_busy():
            raise RuntimeError("任务执行期间不能切换地图")
        if (self.map_updates.root/'ROLLBACK_PENDING.json').exists():
            raise ValueError('地图正在同步，请稍后再切换')
        graph = _normalize_graph(data, Path(name or "浏览器地图.json").name)
        from jaka_robot.scene_graph.protocol import atomic_json
        path = self.map_updates.root/'browser-map.json'
        atomic_json(path, data)
        with self.graph_lock:
            self.graph = graph
            self.graph_raw, self.graph_path = copy.deepcopy(data), path
        return self.graph_snapshot()

    def capture_path(self, capture_id: str) -> Path:
        if not CAPTURE_ID_RE.fullmatch(capture_id or ""):
            raise ValueError("非法 capture_id")
        archive = getattr(self, 'media_archive', None)
        return archive.resolve(f'/captures/{capture_id}.jpg') if archive else CAPTURE_DIR / f"{capture_id}.jpg"

    def reference_path(self, reference_id: str, suffix: str) -> Path:
        if not CAPTURE_ID_RE.fullmatch(reference_id or ""):
            raise ValueError("非法 reference_id")
        if suffix not in REFERENCE_IMAGE_TYPES:
            raise ValueError("图片格式不支持")
        archive = getattr(self, 'media_archive', None)
        return archive.resolve(f'/references/{reference_id}{suffix}') if archive else CAPTURE_DIR / f"{reference_id}{suffix}"

    def new_capture_path(self, capture_id, media_scope=None, kind='observations', metadata=None):
        archive = getattr(self, 'media_archive', None)
        if archive and media_scope:
            return archive.allocate(f'/captures/{capture_id}.jpg', media_scope['conversation_id'],
                                    media_scope['turn_id'], kind, media_scope.get('task_id'), metadata)
        return self.capture_path(capture_id)

    def save_reference_image(self, name: str, encoded: str, media_scope=None) -> dict:
        """兼容旧 JSON 上传格式；Web 页面发送原始图片字节。"""
        try:
            payload = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError("参考图片不是合法 Base64") from exc
        return self.save_reference_upload(name, payload, media_scope=media_scope)

    def save_reference_upload(self, name: str, payload: bytes, media_scope=None) -> dict:
        """校验并保存原始参考图片，避免 Base64 编解码。"""
        suffix = Path(name).suffix.lower()
        info = REFERENCE_IMAGE_TYPES.get(suffix)
        if info is None:
            raise ValueError("参考图片仅支持 PNG、JPEG 或 WebP")
        if not payload or len(payload) > MAX_REFERENCE_BYTES:
            raise ValueError("参考图片为空或超过 6 MB")
        _, magic = info
        if not payload.startswith(magic) or (suffix == ".webp" and payload[8:12] != b"WEBP"):
            raise ValueError("参考图片内容与文件格式不匹配")
        reference_id = uuid.uuid4().hex
        path = self.reference_path(reference_id, suffix)
        archive = getattr(self, 'media_archive', None)
        url = f'/references/{reference_id}{suffix}'
        if archive and media_scope:
            path = archive.allocate(url, media_scope['conversation_id'], media_scope['turn_id'], 'uploads',
                                    metadata={'original_name':str(name)[:255]})
        path.write_bytes(payload)
        if archive: archive.record(url)
        return {
            "reference_id": reference_id,
            "suffix": suffix,
            "content_type": info[0],
            "image_url": f"/references/{reference_id}{suffix}",
        }

    @perception_input('image')
    def capture(self, media_scope=None, kind='observations', metadata=None) -> tuple[str, Path]:
        """拍一张彩色图; 同一时刻只允许一个请求占用 Orbbec。"""
        capture_id = uuid.uuid4().hex
        path = self.new_capture_path(capture_id, media_scope, kind, metadata)
        with self.camera_lock:
            if self.mock:
                source = HERE / "shot.jpg"
                if not source.exists():
                    raise RuntimeError("mock 模式需要脚本目录下存在 shot.jpg")
                shutil.copyfile(source, path)
                if getattr(self, 'media_archive', None): self.media_archive.record(f'/captures/{capture_id}.jpg')
                return capture_id, path

            try:
                self.tasks._hardware_camera_driver().capture(str(path))
            except Exception as exc:
                LOGGER.warning("[camera] scene capture failed type=%s", type(exc).__name__)
                raise ToolInputError("本次相机采集失败，请检查相机连接或占用后重试；不是机器人不具备视觉能力。") from exc
        if getattr(self, 'media_archive', None): self.media_archive.record(f'/captures/{capture_id}.jpg', captured_at=time.time())
        return capture_id, path

    def agent_complete(self, messages, tools):
        """Adapt native/JSON serving protocols; the runner validates both alike."""
        from jaka_robot.agent.client import _client
        from jaka_robot.settings import PLAN_MODEL

        # Optional decision-model endpoint. Vision continues using VISION_MODEL
        # and the existing endpoint; no implicit cloud fallback or credential reuse.
        agent_base = os.getenv("JAKA_AGENT_BASE_URL", "").strip()
        if agent_base:
            from openai import OpenAI
            client = OpenAI(base_url=agent_base, api_key=os.getenv("JAKA_AGENT_API_KEY", "EMPTY"))
        else:
            client = _client()
        protocol = os.getenv("JAKA_AGENT_PROTOCOL", "native").strip()
        if protocol not in ("native", "json"):
            raise ValueError("JAKA_AGENT_PROTOCOL must be native or json")
        if protocol == "json":
            from jaka_robot.agent.runner import json_transport_messages
            response = client.with_options(timeout=45, max_retries=0).chat.completions.create(
                model=os.getenv("JAKA_AGENT_MODEL", "").strip() or PLAN_MODEL,
                messages=json_transport_messages(messages, tools),
                response_format={"type": "json_object"}, temperature=0, max_tokens=1200,
            )
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                LOGGER.warning("[agent-protocol] JSON response exceeded output limit")
                return "{truncated response"
            # The runner enforces the allowlist, argument types and final intent.
            # Do not silently convert unstructured text into finish_response.
            return _json_text(choice.message.content)
        response = client.with_options(timeout=45, max_retries=0).chat.completions.create(
            model=os.getenv("JAKA_AGENT_MODEL", "").strip() or PLAN_MODEL,
            messages=messages, tools=tools,
            tool_choice="required" if agent_base and any(t.get("function", {}).get("name") == "finish_response" for t in tools) else "auto",
            temperature=0, max_tokens=700,
            **({"parallel_tool_calls": False} if agent_base else {}),
        )
        message = response.choices[0].message
        if getattr(message, "tool_calls", None):
            if len(message.tool_calls) != 1:
                return "<tool_call>invalid parallel calls"
            call = message.tool_calls[0]
            try:
                arguments = json.loads(call.function.arguments)
            except (TypeError, ValueError):
                return "{invalid native tool arguments"
            return json.dumps({"tool": call.function.name, "arguments": arguments}, ensure_ascii=False)
        return _json_text(message.content)

    def agent_vision(self, path, question, history):
        if self.mock:
            return "模拟画面中有桌椅。此结果仅用于测试，不代表真实现场。"
        from jaka_robot.agent.client import _client
        from jaka_robot.perception.vision import (
            VISUAL_EVIDENCE_RULES,
            _image_data_url,
            format_visual_answer,
        )
        from jaka_robot.settings import VISION_MODEL

        with self.infer_lock:
            response = _client().with_options(timeout=45, max_retries=0).chat.completions.create(
                model=VISION_MODEL, temperature=0, max_tokens=512,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": _image_data_url(str(path), VISION_MODEL)}},
                    {"type": "text", "text": VISUAL_EVIDENCE_RULES + "\n只输出给用户看的自然语言，不输出JSON。\n"
                     + "最近对话（只用于理解指代）：\n" + "\n".join(_history_lines(history))
                     + "\n问题：" + question},
                ]}],
            )
        return format_visual_answer(_json_text(response.choices[0].message.content))

    def conversation_task(self, conversation_id):
        task = self.tasks.snapshot()
        if task and task.get('conversation_id') == conversation_id:
            return task
        # Unowned compatibility tasks are never injected into a named conversation.
        store = getattr(self, 'conversation_store', None)
        return store.latest_task(conversation_id) if store and conversation_id else None

    def plan_for_conversation(self, conversation_id, callback, turn_id=None):
        store = getattr(self, 'conversation_store', None)
        if not store:
            return callback()
        store.conversation(conversation_id)
        with self.tasks.lock:
            prior = self.tasks.snapshot()
            if prior and prior.get('status') in ('planned', 'needs_clarification') and prior.get('conversation_id') != conversation_id:
                raise ToolInputError('机器人有其他会话的待确认任务，请先处理该任务')
            task = callback()
            if prior and prior.get('status') in ('planned', 'needs_clarification'):
                prior.update(status='superseded', finished_at=time.time())
                store.task(prior)
            return self.tasks.bind_conversation(task['id'], conversation_id, turn_id)

    def require_task_owner(self, task_id, conversation_id):
        if not getattr(self, 'conversation_store', None):
            return
        task = self.tasks.snapshot()
        if not task or task.get('id') != task_id or task.get('conversation_id') != conversation_id:
            raise ValueError('任务不属于当前会话，或已失效；请重新打开所属会话')

    def agent_chat(self, payload, emit=None):
        """Bounded, per-conversation evidence memory; no inferred action dispatch."""
        clean_history(payload.get("history", []))
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            raise ValueError("问题必须是 1～4000 字符的文字")
        session_id = payload.get("conversation_id")
        store = getattr(self, 'conversation_store', None)
        if store:
            from jaka_robot.agent.memory import valid_id
            valid_id(session_id)
            store.conversation(session_id)
            user_id = valid_id(payload.get('user_message_id') or uuid.uuid4().hex)
            assistant_id = valid_id(payload.get('assistant_message_id') or uuid.uuid4().hex)
        if session_id is not None and (not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", session_id)):
            raise ValueError("会话标识无效")
        if not self.agent_lock.acquire(blocking=False):
            raise RuntimeError("小卡正在处理另一条对话，请稍后再试")
        try:
            sessions = getattr(self, "agent_sessions", {})
            if store:
                store.validate_turn_ids(session_id, user_id, assistant_id)
            self.agent_sessions = sessions
            now = time.time()
            for key in list(sessions):
                if now - sessions[key]["updated_at"] > 1800:
                    del sessions[key]
            initial_history = []
            for item in payload.get("history", [])[-16:]:
                if (isinstance(item, dict) and item.get("role") in ("user", "assistant")
                        and isinstance(item.get("text"), str) and item["text"].strip()):
                    initial_history.append({"role": item["role"], "text": item["text"][:2000],
                        "capture_id": item.get("capture_id") if isinstance(item.get("capture_id"), str)
                        and CAPTURE_ID_RE.fullmatch(item["capture_id"]) else None})
            memory = (store.load_memory(session_id) if store else
                      copy.deepcopy(sessions.get(session_id, {"history": initial_history, "evidence": []})))
            memory.setdefault("pending_request", None)
            memory.setdefault("focus", None)
            memory.setdefault("last_scene", None)
            memory.setdefault("planned_task", None)
            memory.setdefault("reference", None)
            selection = payload.get("target_selection")
            if selection is not None:
                if not isinstance(selection, dict) or type(selection.get("ann_id")) is not int:
                    raise ValueError("请选择地图上的目标")
                evidence = MapEvidence(self.graph_snapshot())
                target = evidence.objects.get(str(selection["ann_id"]))
                if selection.get("snapshot") != evidence.version or target is None:
                    raise ValueError("目标选项已失效，请重新查询地图并选择")
                if selection.get("source") != "map":
                    offer = memory.get("target_offer") or {}
                    if selection.get("snapshot") != offer.get("snapshot") or selection["ann_id"] not in offer.get("ids", []):
                        raise ValueError("目标选项已失效，请重新查询地图并选择")
                selection = {"ann_id": target["ann_id"], "snapshot": evidence.version,
                             "name": object_display_name(target)}
            memory["confirmed_target"] = selection
            memory["turn_goal"] = question
            if store:
                user_message = {'id': user_id, 'role': 'user', 'text': question, 'createdAt': time.time()*1000}
                reference = payload.get('reference')
                if reference:
                    if not isinstance(reference, dict):
                        raise ValueError('参考图片元信息无效')
                    url = reference.get('image_url', '')
                    if url != f"/references/{reference.get('reference_id')}{reference.get('suffix')}" or not store.owns_media(session_id, url):
                        raise ValueError('参考图片未绑定当前会话，请重新上传')
                    user_message.update(referenceImage=url, referenceStoredImage=url)
                store.start_turn(session_id, user_message, assistant_id)
                store.event(session_id, 'user_message', user_message)
                if getattr(self, 'media_archive', None):
                    self.media_archive.prepare_turn(session_id, user_id, question)
            turn = {**payload, "history": memory["history"]}
            if store:
                turn['user_message_id'] = user_id
                turn['assistant_message_id'] = assistant_id
            def save_exchange(answer):
                memory["history"] = (memory["history"] + [
                    {"role": "user", "text": question[:2000]},
                    {"role": "assistant", "text": answer["text"][:2000], "capture_id": answer.get("capture_id")}
                ])[-16:]
                memory["last_exchange"] = {"request": question[:2000], "reply": answer["text"][:2000],
                                           "incomplete": bool(answer.get("incomplete"))}
                memory["updated_at"] = time.time()
                memory.pop("turn_goal", None)
                if store:
                    message = {'id': assistant_id, 'role': 'assistant', 'text': answer['text'],
                               'createdAt': time.time()*1000, 'state': 'done',
                               'incomplete': bool(answer.get('incomplete'))}
                    for source, dest in {'capture_id':'captureId', 'image_url':'image', 'image_source':'imageSource',
                            'viewpoint_attachment':'viewpointAttachment',
                            'tool_trace':'toolTrace','execution':'execution','response_kind':'responseKind',
                            'target_choices':'targetChoices','target_choice_snapshot':'targetChoiceSnapshot', 'task':'task'}.items():
                        if source in answer:
                            message[dest] = answer[source]
                    if answer.get('task'):
                        message['taskId'] = answer['task']['id']
                    store.message(session_id, message)
                    store.event(session_id, 'assistant_message', message)
                    store.save_memory(session_id, memory)
                if session_id:
                    if session_id not in sessions and len(sessions) >= 64:
                        del sessions[min(sessions, key=lambda key: sessions[key]["updated_at"])]
                    sessions[session_id] = memory
            try:
                result = self._agent_chat_turn(turn, emit, memory)
            except Exception:
                memory["pending_request"] = {"goal": memory["turn_goal"][:1200], "status": "interrupted"}
                save_exchange({"text": "本轮处理未完成。", "incomplete": True})
                raise
            if result.get("requires_clarification"):
                memory["pending_request"] = result["pending_request"]
            elif result.get("requires_confirmation"):
                task = result["task"]
                # Do not interpret a generated plan as a completed physical task.
                memory["planned_task"] = {"id": task.get("id"), "status": task.get("status"),
                    "goal": memory["turn_goal"][:1200], "recorded_at": time.time(), "skill": task.get("skill")}
                memory["pending_request"] = {"goal": memory["turn_goal"][:1200],
                    "status": "needs_clarification" if task.get("status") == "needs_clarification" else "awaiting_confirmation",
                    "task_id": task.get("id"), "clarification": task.get("clarification")}
            elif result.get("incomplete"):
                memory["pending_request"] = {"goal": memory["turn_goal"][:1200], "status": "interrupted"}
            elif result.get("tool_trace"):
                # Tool failures remain unresolved even when a polite explanation
                # was generated. Successful new queries replace the old focus.
                memory["pending_request"] = (None if result["tool_trace"][-1]["ok"] else
                    {"goal": memory["turn_goal"][:1200], "status": "tool_failed"})
            save_exchange(result)
            return result
        finally:
            self.agent_lock.release()

    def _agent_chat_turn(self, payload, emit, memory):
        question = payload.get("question")
        history = payload.get("history", [])
        session_id = payload.get('conversation_id')
        store = getattr(self, 'conversation_store', None)
        clean_history(history)  # Validate before touching hardware or contacting the model.
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            raise ValueError("问题必须是 1～4000 字符的文字")
        if 'viewpoint_analysis' in payload:
            from jaka_robot.perception.viewpoint_analysis import analyze_turn

            return analyze_turn(self, payload, emit)
        reference = payload.get("reference")
        reference_source = "current_turn" if reference is not None else None
        if reference is None and memory.get("reference"):
            saved_reference = memory["reference"]
            if self.reference_path(saved_reference["reference_id"], saved_reference["suffix"]).is_file():
                reference = saved_reference
                reference_source = "previous_turn"
            else:
                memory["reference"] = None
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError("参考图片元信息无效")
            rid, suffix = reference.get("reference_id"), reference.get("suffix")
            if not isinstance(rid, str) or not isinstance(suffix, str):
                raise ValueError("参考图片元信息无效")
            reference_path = self.reference_path(rid, suffix)
            if not reference_path.exists():
                raise ValueError("参考图片不存在或已过期，请重新上传")
            reference = {"reference_id": rid, "suffix": suffix,
                         "image_url": f"/references/{rid}{suffix}",
                         "content_type": REFERENCE_IMAGE_TYPES[suffix][0]}
            memory["reference"] = copy.deepcopy(reference)
        last_scene = memory.get("last_scene") or {}
        previous_capture = last_scene.get("capture_id")
        if not (isinstance(previous_capture, str) and CAPTURE_ID_RE.fullmatch(previous_capture)
                and self.capture_path(previous_capture).exists()):
            previous_capture = None
        for turn in reversed(history[-16:]):
            if previous_capture:
                break
            if not isinstance(turn, dict) or turn.get("role") != "assistant":
                continue
            capture_id = turn.get("capture_id")
            if isinstance(capture_id, str) and CAPTURE_ID_RE.fullmatch(capture_id):
                if self.capture_path(capture_id).exists():
                    previous_capture = capture_id
                    break
        turn_graph = self.graph_snapshot()
        map_evidence = MapEvidence(turn_graph)
        # Only this turn's verified exact-name lookup may supersede a broad
        # category query; never infer uniqueness from an arbitrary chosen ID.
        resolved_this_turn = set()
        target_offer_this_turn = {}

        def resolve_map_target(name):
            result = map_evidence.resolve_target(name)
            if result['unique']:
                resolved_this_turn.update(result['target_ids'])
            return result

        def get_skill_context(skill_id):
            result = skill_resources(skill_id, turn_graph, bool(reference), reference_source)
            result["snapshot"] = map_evidence.version
            return result

        def query_image_edges(object_ids):
            from jaka_robot.scene_graph.image_edges import agent_summary, snapshot
            result = snapshot(self, object_ids, map_evidence.version, max_images=4, max_edges=20)
            return agent_summary(result)

        def inspect_image_edges(object_ids, question):
            from jaka_robot.scene_graph.image_edges import agent_summary, evidence_images
            result, images = evidence_images(self, object_ids, map_evidence.version, max_images=4)
            summary = agent_summary(result)
            if not images:
                return {**summary, 'ok': False, 'error': '所选物体暂无可核验的共同观测图像，无法判断图中关系。'}
            observation = self.image_edge_vision(result, images, question)
            if self.graph_snapshot()['snapshot'] != map_evidence.version:
                raise ToolInputError('分析期间地图已变化，请重新查询相关对象。')
            return {**summary, 'observation': observation, 'captured_this_turn': False,
                    'image_url': result['selected_images'][0]['rgb_url'],
                    'image_source': '场景图共同观测 · 历史照片',
                    'observed_at': result['selected_images'][0]['timestamp']}

        new_scene_this_turn = None

        def scene_result(capture_id, path, scene_question, fresh):
            source_note = ("这是本轮原地新拍摄的画面；历史对话中的观察不能作为本图事实。" if fresh
                           else "这是历史照片，只能回答拍摄时可见内容，不能证明当前现场或当前位置。")
            visual_question = (source_note + "\n本轮用户完整需求：" + question
                               + "\n本次图片分析问题：" + scene_question)
            try:
                observation = self.agent_vision(path, visual_question, history)
            except Exception as exc:
                LOGGER.warning("[vision] scene analysis failed type=%s", type(exc).__name__)
                raise ToolInputError("照片已采集，但本次视觉分析失败，请检查模型连接后重试。") from exc
            if fresh and getattr(self, 'media_archive', None):
                self.media_archive.record(f'/captures/{capture_id}.jpg', observation=observation)
            return {"ok": True, "capture_id": capture_id, "image_url": f"/captures/{capture_id}.jpg",
                    "image_source": "现场拍摄" if fresh else "历史照片（不是实时画面）",
                    "source_type": "scene_photo", "captured_this_turn": fresh,
                    "observed_at": path.stat().st_mtime,
                    "observation": observation}

        def inspect_previous_scene(question):
            if not previous_capture or not self.capture_path(previous_capture).exists():
                return {"ok": False, "error": "本会话的历史照片不存在或已过期，没有重新拍照。"}
            path = self.capture_path(previous_capture)
            if new_scene_this_turn is None:
                memory["last_scene"] = {**(memory.get('last_scene') or {}), "capture_id": previous_capture, "observed_at": path.stat().st_mtime}
            return scene_result(previous_capture, path, question, False)

        def observe_scene(question):
            nonlocal new_scene_this_turn
            if self.tasks.is_busy() or self.mapping.is_busy():
                return {"ok": False, "error": "机器人正在执行任务，请查询任务状态或停止任务后再拍照。"}
            if getattr(self, 'media_archive', None) and session_id and payload.get('user_message_id'):
                capture_id, path = self.capture(media_scope={'conversation_id':session_id,'turn_id':payload['user_message_id']},
                                                metadata={'question':question})
            else:
                capture_id, path = self.capture()
            new_scene_this_turn = capture_id
            memory["last_scene"] = {"capture_id": capture_id, "observed_at": path.stat().st_mtime}
            return scene_result(capture_id, path, question, True)

        def inspect_reference(question):
            if not reference:
                return {"ok": False, "error": "本轮没有上传图片，请用户上传。"}
            return {"ok": True, "image_url": reference["image_url"], "image_source": "用户上传的图片", "source_type": "uploaded_image",
                    "observation": self.agent_vision(reference_path, question, history)}

        def query_project_info():
            # Reference material, not a keyword shortcut or current map inventory.
            return {"ok": True, "source": "项目历史指标资料，非当前部署的实时测量或承诺",
                    "records": [_project_metric_query(q) for q in
                                ("空间拟物体数量", "语义图谱规模", "空间对象识别指标")]}

        def get_robot_status():
            task = self.conversation_task(session_id) if store else self.tasks.snapshot()
            fields = ("id", "instruction", "status", "current_step", "error", "result_text", "observations", "skill", "started_at", "finished_at")
            robot = self.tasks.robot_status()
            # Geometry is evidence, not an intent router or an automatic movement decision.
            scene = memory.get('last_scene') or {}
            target = map_evidence.objects.get(str(scene.get('target_ann_id'))) or {}
            location_evidence = {'source_type': 'live_pose_compared_with_saved_map',
                                 'target_ann_id': scene.get('target_ann_id'), 'distance_m': None,
                                 'note': '历史到达记录不是当前位置；距离只表示当前定位与地图目标的距离，不证明目标可见。'}
            xy = target.get('nav_xy') or target.get('floor_xy')
            pose = robot.get('pose') or {}
            if robot.get('online') and xy and len(xy) >= 2:
                try:
                    distance = math.hypot(float(pose['x'])-float(xy[0]), float(pose['y'])-float(xy[1]))
                    if math.isfinite(distance):
                        location_evidence['distance_m'] = round(distance, 2)
                        location_evidence['target_map_xy'] = xy[:2]
                except (KeyError, TypeError, ValueError):
                    pass
            task_data = {k: task[k] for k in fields if k in task} if task else None
            if task_data and isinstance(task_data.get("observations"), list):
                task_data["observations"] = task_data["observations"][-4:]
            if task and (memory.get("planned_task") or {}).get("id") == task.get("id"):
                memory["planned_task"].update(status=task.get("status"), recorded_at=time.time())
            return {"ok": True, "source_type": "robot_status", "observed_at": time.time(),
                    "robot": {k: v for k, v in robot.items() if k != "track"},
                    "task": task_data,
                    "last_observed_target_location": location_evidence,
                    "mapping_busy": self.mapping.is_busy(),
                    "robot_has_pending_plan": bool((self.tasks.snapshot() or {}).get('status') in ('planned', 'needs_clarification')),
                    "robot_busy": self.tasks.is_busy() if store else bool(task and task.get('status') in ('running','canceling'))}

        def plan_robot_skill(skill_id, **arguments):
            if MapEvidence(self.graph_snapshot()).version != map_evidence.version:
                raise ToolInputError("本轮查询后地图已更新，请重新查询并规划，不能沿用旧目标。")
            targets = (arguments.get("target_ann_ids", []) if skill_id == "navigate" else
                       [arguments.get("target_ann_id")] if skill_id == "inspect_location" else [])
            for target in targets:
                selected = memory.get("confirmed_target")
                if selected and target != selected["ann_id"]:
                    return {"ok": False, "error": "请使用用户在候选按钮中选定的目标，不要替换为其他对象"}
                obj = map_evidence.objects.get(str(target)) or {}
                scope = (memory.get("target_queries") or {}).get(obj.get("category"), {})
                candidates = [map_evidence.objects[key] for key in scope.get("ids", [])
                              if key in map_evidence.objects
                              and map_evidence.objects[key].get("category") == obj.get("category")]
                if len(candidates) > 1 and not selected and str(target) not in resolved_this_turn and scope.get("snapshot") == map_evidence.version:
                    choices = [{k: obj.get(k) for k in ("ann_id", "category", "category_zh", "position", "floor_xy")}
                               for obj in candidates[:20]]
                    memory["target_offer"] = {"ids": [c["ann_id"] for c in choices], "snapshot": map_evidence.version}
                    target_offer_this_turn.update(memory["target_offer"])
                    return {"ok": False, "retry_after_lookup": True, "error": "此前查询范围包含多个同类目标，尚未创建任务。用户已给完整名称时先调用resolve_map_target核对，唯一匹配后再提交计划。只有名称仍不唯一或用户未明确目标时，才调用ask_user请用户选择。不要把历史宽泛范围当成本轮歧义。",
                            "target_choices": choices, "target_choice_snapshot": map_evidence.version}
            task = self.plan_for_conversation(session_id, lambda: self.tasks.plan_skill(skill_id, reference=reference, **arguments),
                                              payload.get('user_message_id'))
            return {"ok": True, "task": task, "requires_confirmation": True}

        def ask_user(goal, question, skill_id, missing_inputs):
            # Validate declared missing resources; do not classify user wording.
            if skill_id != "none":
                resources = get_skill_context(skill_id)
                unsupported = sorted(set(missing_inputs) - set(resources["accepted_inputs"]))
                if unsupported:
                    return {"ok": False, "error": "这些不是该技能所需的输入，不能把可选线索当成必填条件。依据技能契约重新判断；资源满足时生成待确认计划。确有指代或用户偏好歧义可用空missing_inputs说明，不自动执行。",
                            "unsupported_missing_inputs": unsupported, "resources": resources}
                available = set(resources["default_arguments"])
                if reference_source == "current_turn" and reference:
                    available.add("reference")
                if available.intersection(missing_inputs):
                    return {"ok": False, "error": "先依据已核验资源重新判断。不要索要本轮已上传的照片或唯一默认点；用户另指定目标、历史照片指代不明或多候选仍可澄清。",
                            "resources": resources}
            elif "reference" in missing_inputs and reference_source == "current_turn" and reference:
                return {"ok": False, "error": "本轮参考图已上传成功，不需要重新上传；可查看参考图或继续规划。"}
            result = {"ok": True, "clarification": question, "pending_request": {
                "goal": goal, "clarification": question, "status": "needs_clarification"}}
            offer = target_offer_this_turn
            if offer.get('snapshot') == map_evidence.version and skill_id != 'none':
                result['target_choices'] = [{k:map_evidence.objects[str(key)].get(k)
                    for k in ('ann_id','category','category_zh','position','floor_xy')}
                    for key in offer.get('ids', []) if str(key) in map_evidence.objects]
                result['target_choice_snapshot'] = map_evidence.version
            return result

        text_arg = {"type": "string"}
        catalog = map_evidence.category_catalog()
        history_tool = Tool("分析本轮开始前本会话最近一张历史现场照片；即使本轮又拍了新照片，该工具仍分析旧图。不启动相机、不代表实时画面。", {"question": text_arg},
                            inspect_previous_scene, "正在查看之前的照片", "历史照片分析", "historical_observe")
        category_arg = {"type": "array", "items": {"type": "string", "maxLength": 256}, "maxItems": 200,
            "description": "选择所有语义相关类别的原始 category 值组成字符串数组；全图传 [\"*\"]，*不能与具体类别混用；没有相关类别传 []。当前目录：" +
                json.dumps(catalog["categories"], ensure_ascii=False)}
        if catalog["next_offset"] is None:
            category_arg["items"]["enum"] = ["*", *map_evidence.by_category]
        else:
            category_arg["description"] += "目录未完整，可用 list_map_categories 继续读取。"
        tools = {
            "resolve_map_target": Tool("按用户给出的地点名称或别名查找，优先精确匹配，无精确结果时按名称包含查找。保留用户给出的完整名称；只有简称时也可查询。唯一结果可生成待确认计划，多结果需消歧。此工具不依赖room_name/room_type是否填写，不执行移动。", {
                "name": {"type":"string","description":"本轮明确目标的完整名称，保留房间号、前门/后门等限定；不臆造。"}},
                resolve_map_target, "正在核对目标名称", "目标名称核对"),
            "get_skill_context": Tool("准备技能或询问缺少资料前，读取技能所需的参考图状态及地图配置的默认点位。默认点来自当前地图而非固定编号；用户指定地点优先，多候选必须消歧。仅查询不执行。", {
                "skill_id": {"type": "string", "enum": [s["id"] for s in skill_summary()]}},
                get_skill_context, "正在核对任务所需资料和默认点位", "技能资源查询", "prepare"),
            "observe_scene": Tool("拍摄并分析原地当前的新照片，不移动。用于明确请求查看当前现场，或本会话已有明确观察对象的实时追问。如果没有历史/参考图且所指对象不明，先用ask_user澄清，不能靠随意拍照猜测所指对象。历史照片的问题使用历史分析工具。", {"question": text_arg}, observe_scene, "正在查看当前画面", "现场观察", "observe"),
            "inspect_reference": Tool("查看用户上传的图片", {"question": text_arg}, inspect_reference, "正在查看上传的图片", "图片分析"),
            "query_map": Tool("查询已保存的环境记录/拟物体地图。按语义选择全部相关类别和筛选条件，工具一次返回完整计数、分类数量和位置；不需要提供对象 ID，不需再调用统计工具。", {
                "question": {"type": "string", "description": "结合上下文还原的完整查询需求"},
                "categories": category_arg, "filters": FILTER_SCHEMA,
                "count_unit": {"type":"string","enum":["objects","rooms"],"default":"objects",
                    "description":"问物体/门数量选objects；问多少间房间/工作室选rooms，按room_id去重，配合room_type或room_name筛选。"},
                "offset": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0}}, map_evidence.query, "正在查询地图", "地图查询"),
            "query_project_info": Tool("查阅项目历史验收指标，不是当前地图或实时状态", {}, query_project_info, "正在查阅项目资料", "项目资料"),
            "compare_map_positions": Tool("核对地图中参考物与候选物的距离。先查询双方真实 ID；用于旁边、附近等空间线索消歧，不能仅凭位置描述相似选目标。不自动导航。", {
                "reference_ann_id": {"type": "integer", "minimum": 0, "maximum": 2147483647},
                "candidate_ann_ids": {"type": "array", "minItems": 1, "maxItems": 40,
                    "items": {"type": "integer", "minimum": 0, "maximum": 2147483647}}},
                map_evidence.compare_positions, "正在核对地图空间关系", "地图空间关系"),
            "get_robot_status": Tool("查询机器人状态与任务结果", {}, get_robot_status, "正在读取机器人状态", "机器人状态查询"),
            "ask_user": Tool("仅当缺少必要信息时澄清；保留未完成需求等待回答。明确的只读请求直接调用对应工具，不再确认。", {
                "goal": {"type": "string", "description": "尚未完成的完整需求"}, "question": text_arg,
                "skill_id": {"type": "string", "enum": ["none", *[s["id"] for s in skill_summary()]], "description": "当前准备的技能；不是技能需求才填none。先核对技能资源。"},
                "missing_inputs": {"type": "array", "maxItems": 12, "items": {"type": "string", "maxLength": 80},
                    "description": "确实缺少的资源参数名，如reference、pickup_ann_id、return_ann_id。已有本轮参考图和唯一默认点不能称为缺失；用户偏好、目标歧义或明确另指定地点时用空数组，并在question说明真正需要确认的内容。"}}, ask_user, "有一处信息需要确认", "需求澄清"),
        }
        image_edge_ids = {'type': 'array', 'minItems': 1, 'maxItems': 12,
                         'items': {'type': 'integer', 'minimum': 0, 'maximum': 2147483647},
                         'description': '先从地图工具读取真实对象ID，再选择与问题相关的对象。'}
        tools['query_image_edges'] = Tool(
            '查询当前地图中所选物体的历史图像边，返回共同观测、邻近对象及代表图。用于查找某物体周围曾拍到什么，或为空间关系问答检索证据。',
            {'object_ids': image_edge_ids}, query_image_edges,
            '正在检索物体的共同观测', '场景图图像边查询')
        tools['inspect_image_edges'] = Tool(
            '阅读图像边检索得到的少量历史原图，核对物体外观、空间关系和拍摄时的位置。先查询地图获得真实对象ID；历史图像无法确认当前现场。',
            {'object_ids': image_edge_ids, 'question': text_arg}, inspect_image_edges,
            '正在查看场景图共同观测', '场景图关系分析', 'historical_observe')
        tools.update(skill_tools(plan_robot_skill))
        if store:
            tools['recall_conversation'] = Tool('检索本会话的历史对话、工具结果和任务经历，不访问其他会话。历史不是实时现场；可用返回的照片标识继续分析。', {
                'query': {'type':'string','default':'','maxLength':200,'description':'查询词；空字符串读取最近记录'},
                'offset': {'type':'integer','minimum':0,'maximum':1000000,'default':0}},
                lambda query='', offset=0: store.recall(session_id, query, offset), '正在查阅本会话记忆', '会话记忆查询')
            def inspect_memory_image(capture_id, question):
                url = f'/captures/{capture_id}.jpg'
                if not CAPTURE_ID_RE.fullmatch(capture_id) or not store.owns_media(session_id, url):
                    raise ToolInputError('照片不属于当前会话，或标识无效')
                path = self.capture_path(capture_id)
                if not path.is_file():
                    raise ToolInputError('历史照片已不可用，不能假装已查看；需要新照片时明确说明')
                if new_scene_this_turn is None:
                    memory['last_scene'] = {'capture_id': capture_id, 'observed_at': path.stat().st_mtime}
                return scene_result(capture_id, path, question, False)
            tools['inspect_memory_image'] = Tool('分析本会话历史任务/对话照片，不启动相机，不代表当前实时画面。照片标识从本会话记忆获得。', {
                'capture_id': {'type':'string','maxLength':32}, 'question':text_arg},
                inspect_memory_image, '正在分析本会话历史照片', '历史任务照片分析', 'historical_observe')
        if previous_capture:
            tools["inspect_previous_scene"] = history_tool
        if catalog["next_offset"] is not None:
            tools["list_map_categories"] = Tool("分页查看地图其余类别；仅目录很大时需要。", {
                "offset": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0}},
                map_evidence.category_catalog, "正在读取地图类别", "地图类别目录")
        if not reference:
            # Offer only currently available resources; never imply that an
            # absent upload can answer questions about a saved environment.
            del tools["inspect_reference"]
        def remember(name, arguments, result):
            if store:
                # Avoid recursively embedding previously recalled records into new records.
                saved_result = ({'record_sequences': [r['seq'] for r in result.get('items', [])]}
                                if name == 'recall_conversation' else result)
                store.event(session_id, 'tool_result', {'tool':name, 'arguments':arguments, 'result':saved_result})
            LOGGER.info("[agent-tool] tool=%s ok=%s task_id=%s task_status=%s",
                        name, result.get("ok", True), (result.get("task") or {}).get("id"),
                        (result.get("task") or {}).get("status"))
            memory["turn_goal"] = str(arguments.get("instruction") or arguments.get("goal") or arguments.get("question") or question)
            if not result.get("ok", True):
                return
            if name == "query_map":
                scopes = memory.setdefault("target_queries", {})
                for category in result.get("selection", {}).get("categories", []):
                    scopes[category] = {"ids": [key for key in result.get("target_ids", [])
                        if map_evidence.objects[key].get("category") == category], "snapshot": result.get("snapshot")}
            # Keep small, server-produced evidence, not copied client claims or a
            # second full map. Memory is historical, never a live sensor cache.
            keys = ("source", "source_type", "snapshot", "map_name", "capture_id", "image_source", "observed_at",
                    "observation", "count", "count_unit", "object_count", "rooms", "groups", "selection", "count_scope", "missing_filter_fields")
            evidence = {key: result[key] for key in keys if key in result}
            if name == "get_robot_status":
                task = result.get("task") or {}
                evidence["task"] = {key: task[key] for key in ("id", "status", "result_text", "error") if key in task}
            if evidence and len(json.dumps(evidence, ensure_ascii=False)) <= 6000:
                memory["evidence"] = (memory["evidence"] + [{"tool": name, "recorded_at": time.time(), **evidence}])[-4:]
                memory["focus"] = {"source_type": result.get("source_type"), "question": memory["turn_goal"][:1200],
                    "snapshot": result.get("snapshot"), "selection": result.get("selection"),
                    "capture_id": result.get("capture_id"), "observed_at": result.get("observed_at")}

        if self.mock:
            return {"text": "当前为模拟模式，没有连接模型或操作真实机器人。", "tool_trace": [], "target_ids": []}
        from jaka_robot.agent.memory import compact_record
        return AgentRunner(self.agent_complete, tools, native=True, require_final_tool=True,
                           require_scene_contract=True,
                           task_snapshot=(lambda: self.conversation_task(session_id)) if store else self.tasks.snapshot).run(question, history, {
            "has_uploaded_image": reference_source == "current_turn", "has_reference_image": bool(reference),
            "reference_source": reference_source, "has_previous_scene_image": bool(previous_capture),
            "skills": skill_summary(),
            "available_map": {"name": map_evidence.name, "snapshot": map_evidence.version}, "now": time.time(),
            "pending_request": memory.get("pending_request"), "focus": memory.get("focus"),
            "user_selected_target": memory.get("confirmed_target"),
            "planned_task_not_execution_proof": memory.get("planned_task"),
            "previous_evidence_not_live": [compact_record(item, 900) for item in memory["evidence"][-3:]],
            "historical_dialogue_summary": memory.get('history_summary', []),
            "task_experiences_not_live": memory.get('task_experiences', []),
            "last_scene_not_live": memory.get('last_scene'),
        }, emit, record=remember)

    def image_edge_vision(self, result, images, question):
        """Analyze selected archived views using the existing vision endpoint."""
        if self.mock:
            return '模拟模式已读取共同观测，视觉关系分析需要连接模型。'
        import io

        from jaka_robot.agent.client import _client
        from jaka_robot.perception.vision import (
            VISUAL_EVIDENCE_RULES,
            _image_data_url,
            format_visual_answer,
        )
        from jaka_robot.settings import VISION_MODEL

        content = []
        selected_ids = {aid for edge in result['edges'][:20] for aid in edge['object_ids']}
        for frame, (payload, _) in zip(result['selected_images'], images):
            dx, dy = [(1280-value)//2 for value in frame['image_wh']]
            labels = [{**obj, 'bbox_padded_xyxy': [value+(dx if i%2 == 0 else dy)
                       for i, value in enumerate(obj['bbox_xyxy'])]}
                      for obj in frame['objects'] if obj['object_id'] in selected_ids][:40]
            content.append({'type': 'text', 'text': json.dumps({
                'observation_id': frame['observation_id'], 'observed_at': frame['timestamp'],
                'original_image_wh': frame['image_wh'], 'objects': labels,
                'bbox_coordinate_system': 'bbox_xyxy为原图像素；bbox_padded_xyxy为1280×1280模型输入像素'}, ensure_ascii=False)})
            content.append({'type': 'image_url', 'image_url': {
                'url': _image_data_url(io.BytesIO(payload), VISION_MODEL)}})
        content.append({'type': 'text', 'text': VISUAL_EVIDENCE_RULES
            + '\n这些是场景图中已保存的历史共同观测。请回答问题，并指出支持结论的对象ID和观测时间。'
            + '共同出现只表示同框；上方、承载、左右等关系请按图核对，证据不足请说明。'
            + '不同时间的照片分别解释。问题：'+question})
        with self.infer_lock:
            response = _client().with_options(timeout=45, max_retries=0).chat.completions.create(
                model=VISION_MODEL, temperature=0, max_tokens=700,
                messages=[{'role': 'user', 'content': content}])
        return format_visual_answer(_json_text(response.choices[0].message.content))

    def route(self, question: str, history=None, has_reference=False) -> dict:
        """判断本轮是否需要新照片；纯文字问题在同一次模型调用中直接回答。"""
        metric_answer = _project_metric_query(question)
        if metric_answer:
            LOGGER.info("[route] deterministic mode=project_metric question=%r", question)
            return {"mode": "text", "answer": metric_answer}
        if _has_find_object_intent(question) and not has_reference:
            LOGGER.info("[route] find request is missing reference image question=%r", question)
            return {"mode": "text", "answer": "请先上传要寻找物品的参考照片，我才能开始地图巡检。"}
        if _is_reference_find_request(question, has_reference):
            LOGGER.info(
                "[route] forcing find_object for reference request question=%r has_reference=%s",
                question,
                has_reference,
            )
            return {"mode": "find_object", "answer": ""}
        fallback_mode = _fallback_route_mode(question, has_reference)
        if fallback_mode in ("robot_task", "vision"):
            LOGGER.info(
                "[route] deterministic mode=%s question=%r has_reference=%s",
                fallback_mode,
                question,
                has_reference,
            )
            return {"mode": fallback_mode, "answer": ""}
        if fallback_mode == "map_query":
            LOGGER.info("[route] deterministic mode=map_query question=%r", question)
            answer, target_ids = _map_query(self.graph_snapshot()["objects"], question)
            return {"mode": "map_query", "answer": answer, "target_ids": target_ids}
        if self.mock:
            if not has_reference and any(word in question for word in FIND_OBJECT_WORDS):
                return {"mode": "text", "answer": "请先上传要寻找物品的参考照片，我才能开始地图巡检。"}
            mode = _mock_route_mode(question, has_reference=has_reference)
            if mode == "map_query":
                answer, target_ids = _map_query(self.graph_snapshot()["objects"], question)
                return {"mode": mode, "answer": answer, "target_ids": target_ids}
            if mode != "text":
                return {"mode": mode, "answer": ""}
            if "导航" in question or "指令" in question:
                answer = (
                    "任务执行器支持按场景图导航、巡游、观察和返回。"
                    "移动任务会先由 小卡 生成计划并显示在地图上，确认后才驱动底盘。"
                )
            else:
                answer = "这是一个不依赖当前相机画面的文字问题，因此本轮不会启动相机。"
            return {"mode": "text", "answer": answer}

        from jaka_robot.agent.client import _client
        from jaka_robot.settings import PLAN_MODEL

        context = "\n".join(_history_lines(history)) or "(无历史)"
        user_message = (
            f"最近对话:\n{context}\n\n本轮是否有参考图: {'是' if has_reference else '否'}"
            f"\n当前问题: {question}"
        )
        response = _client().chat.completions.create(
            model=PLAN_MODEL,
            messages=[
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        raw = response.choices[0].message.content
        LOGGER.info("[route-model] raw question=%r response=%r", question, raw)
        try:
            decision = _parse_route_decision(raw)
        except ValueError as exc:
            raise RuntimeError(f"对话路由结果不是合法 JSON: {raw}") from exc
        if not isinstance(decision, dict):
            raise RuntimeError(f"对话路由结果不是对象: {raw}")
        mode = str(decision.get("mode") or "text")
        fallback_mode = _fallback_route_mode(question, has_reference)
        if mode == "text" and fallback_mode:
            LOGGER.warning(
                "[route] corrected model mode text -> %s question=%r raw=%r",
                fallback_mode,
                question,
                raw,
            )
            mode = fallback_mode
        if mode not in ("text", "vision", "map_query", "robot_task", "find_object"):
            raise RuntimeError(f"未知对话模式: {mode}")
        if mode == "find_object" and not has_reference:
            return {"mode": "text", "answer": "请先上传要寻找物品的参考照片，我才能开始地图巡检。"}
        if mode == "map_query":
            answer, target_ids = _map_query(self.graph_snapshot()["objects"], question)
            return {"mode": mode, "answer": answer, "target_ids": target_ids}
        answer = str(decision.get("answer") or "").strip()
        if mode == "text" and not answer:
            answer = "我暂时没有理解这句话。你可以直接说要去哪里、观察什么，或上传参考图片后说“帮我找这个物品”。"
        return {"mode": mode, "answer": answer}

    def infer(self, capture_id: str, question: str, history=None) -> str:
        """对已拍图片做视觉问答; 带最近对话以理解"它/那里/再看"等自然指代。"""
        path = self.capture_path(capture_id)
        if not path.exists():
            raise FileNotFoundError("拍摄图片不存在或已过期")
        if self.mock:
            return (
                "画面是一个室内办公区域，可以看到门、墙面窗户、桌椅和右侧的设备。"
                "当前环境光线较暗，画面带有轻微紫红色偏色，细小物体不容易准确辨认。"
            )
        with self.infer_lock:
            from jaka_robot.agent.client import _client
            from jaka_robot.perception.vision import (
                VISUAL_EVIDENCE_RULES,
                _image_data_url,
                format_visual_answer,
            )
            from jaka_robot.settings import VISION_MODEL

            turns = _history_lines(history)
            if turns:
                model_question = (
                    "以下是同一会话最近的对话，仅用于理解当前问题里的自然指代；"
                    "事实判断仍以这次新拍摄的图片为准。\n"
                    + "\n".join(turns)
                    + f"\n当前用户问题: {question}"
                )
            else:
                model_question = question
            image_url = _image_data_url(str(path), VISION_MODEL)
            response = _client().chat.completions.create(
                model=VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": VISUAL_EVIDENCE_RULES + "\n只输出给用户看的自然语言，不输出JSON。\n" + model_question},
                    ],
                }],
                max_tokens=512,
                temperature=0.0,
            )
            return format_visual_answer(_json_text(response.choices[0].message.content))

    def compare_reference(self, reference: dict, scene_path: Path) -> dict:
        """将参考图和当前现场图一起交给视觉模型，返回受限的命中结论。"""
        if self.mock:
            return {"found": False, "confidence": "low", "reason": "模拟模式不进行真实物品比对。"}
        reference_id = str(reference.get("reference_id") or "")
        suffix = str(reference.get("suffix") or "").lower()
        reference_path = self.reference_path(reference_id, suffix)
        if not reference_path.exists():
            raise FileNotFoundError("参考图片不存在或已过期")
        if not scene_path.exists():
            raise FileNotFoundError("现场拍摄图片不存在")

        with self.infer_lock:
            from jaka_robot.agent.client import _client
            from jaka_robot.perception.vision import _image_data_url
            from jaka_robot.settings import BASE_URL, VISION_MODEL

            # 所有模型输入统一预处理；两张图仍作为两个独立 image_url 发送。
            reference_url = _image_data_url(str(reference_path), VISION_MODEL)
            scene_url = _image_data_url(str(scene_path), VISION_MODEL)
            LOGGER.info(
                "[vision] compare_reference request model=%r base_url=%r input_mode=multi-image "
                "reasoning=slim-cot guidance=reference-image-only verification=disabled "
                "reference_bytes=%d scene_bytes=%d",
                VISION_MODEL,
                BASE_URL,
                reference_path.stat().st_size,
                scene_path.stat().st_size,
            )

            # 与 robot_client.py 已验证的瘦身 CoT 保持一致：
            # system 要求先做一句候选 grounding，再输出最终 JSON；
            # user 中两张图片仍独立输入，并全部放在文本之前。
            response = _client().chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": FIND_TARGET_COT_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": reference_url}},
                            {"type": "image_url", "image_url": {"url": scene_url}},
                            {"type": "text", "text": FIND_TARGET_COT_USER},
                        ],
                    },
                ],
                max_tokens=FIND_TARGET_COT_MAX_TOKENS,
                temperature=0.0,
            )
        raw = _json_text(response.choices[0].message.content).strip()
        comparison = _parse_find_object_result(raw)
        LOGGER.info(
            "[vision] compare_reference response scene=%s found=%s confidence=%r raw=%r",
            scene_path,
            bool(comparison.get("found")),
            comparison.get("confidence"),
            raw[:2000],
        )
        return comparison

    def _welcome_scene_presence(self, scene_path: Path) -> dict:
        """Independent Qwen check of only the live scene, before reference comparison."""
        from openai import OpenAI

        base_url = os.getenv("JAKA_AGENT_BASE_URL", "").strip()
        model = os.getenv("JAKA_AGENT_MODEL", "").strip()
        if not base_url or not model:
            raise RuntimeError("迎宾现场人物检测需要配置 Qwen 图像服务")
        image_url = "data:image/jpeg;base64," + base64.b64encode(scene_path.read_bytes()).decode("ascii")
        check_cancelled()
        client = OpenAI(base_url=base_url, api_key=os.getenv("JAKA_AGENT_API_KEY", "EMPTY"))
        response = client.with_options(timeout=35, max_retries=0).chat.completions.create(
            model=model, temperature=0, max_tokens=180,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": WELCOME_PRESENCE_PROMPT},
            ]}],
        )
        check_cancelled()
        raw = _json_text(response.choices[0].message.content)
        result = _parse_welcome_presence_result(raw)
        LOGGER.info("[welcome] scene-only person gate image=%s visible=%s count=%s evidence=%r raw=%r",
                    scene_path, result["person_visible"], result["person_count"],
                    result["visible_evidence"], raw[:500])
        return result

    def _retry_welcome_person_comparison(self, reference_path: Path, scene_path: Path) -> tuple[dict, str]:
        """One independent two-image retry when MiniCPM returned an invalid schema."""
        from openai import OpenAI

        base_url = os.getenv("JAKA_AGENT_BASE_URL", "").strip()
        model = os.getenv("JAKA_AGENT_MODEL", "").strip()
        if not base_url or not model:
            raise RuntimeError("迎宾复核需要配置 Qwen 图像服务")
        def image_url(path):
            return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        check_cancelled()
        client = OpenAI(base_url=base_url, api_key=os.getenv("JAKA_AGENT_API_KEY", "EMPTY"))
        response = client.with_options(timeout=65, max_retries=0).chat.completions.create(
            model=model, temperature=0, max_tokens=850,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url(reference_path)}},
                {"type": "image_url", "image_url": {"url": image_url(scene_path)}},
                {"type": "text", "text": WELCOME_RETRY_PROMPT},
            ]}],
        )
        check_cancelled()
        raw = _json_text(response.choices[0].message.content).strip()
        return _parse_person_reference_result(raw), raw

    def compare_person_reference(self, reference: dict, scene_path: Path) -> dict:
        """以两张独立图片比对迎宾人物外观，不向模型提供地点或身份文字先验。"""
        if self.mock:
            return {
                "found": True,
                "confidence": "high",
                "candidate_region": "模拟画面中央",
                "reason": "模拟模式固定命中目标人物。",
            }
        reference_id = str(reference.get("reference_id") or "")
        suffix = str(reference.get("suffix") or "").lower()
        reference_path = self.reference_path(reference_id, suffix)
        if not reference_path.exists():
            raise FileNotFoundError("迎宾人物参考图片不存在或已过期")
        if not scene_path.exists():
            raise FileNotFoundError("迎宾现场抓拍图片不存在")

        with self.infer_lock:
            presence = self._welcome_scene_presence(scene_path)
            if not presence["person_visible"]:
                return {
                    "found": False, "candidate_visible": False, "confidence": "low",
                    "score": 0.0, "schema_valid": presence["schema_valid"],
                    "reason": "现场单图未确认有人，不进行身份比对。",
                    "presence_gate": presence,
                }
            from jaka_robot.agent.client import _client
            from jaka_robot.perception.vision import _image_data_url
            from jaka_robot.settings import BASE_URL, VISION_MODEL

            reference_url = _image_data_url(str(reference_path), VISION_MODEL)
            scene_url = _image_data_url(str(scene_path), VISION_MODEL)
            LOGGER.info(
                "[vision] compare_person_reference request model=%r base_url=%r "
                "input_mode=multi-image reasoning=two-stage-slim-cot interval=%gs "
                "reference_bytes=%d scene_bytes=%d",
                VISION_MODEL,
                BASE_URL,
                WELCOME_SNAPSHOT_INTERVAL_SECONDS,
                reference_path.stat().st_size,
                scene_path.stat().st_size,
            )
            response = _client().chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": WELCOME_PERSON_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": reference_url}},
                            {"type": "image_url", "image_url": {"url": scene_url}},
                            {"type": "text", "text": WELCOME_PERSON_USER},
                        ],
                    },
                ],
                max_tokens=640,
                temperature=0.0,
            )
            reasoning_raw = _json_text(response.choices[0].message.content).strip()
            format_prompt = (
                "下面是上一阶段根据两张图片得到的观察摘要：\n"
                "<<<观察摘要开始>>>\n"
                f"{reasoning_raw[:4000]}\n"
                "<<<观察摘要结束>>>\n"
                "请把它转换为以下扁平JSON结构。没有明确证据的项目必须填“无法核对”并设为unknown：\n"
                "候选位置和参考图、现场各项描述必须填写摘要中的实际可见内容，不能复制下面的模板文字。\n"
                f"{WELCOME_PERSON_JSON_SCHEMA}"
            )
            formatted_response = _client().chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": WELCOME_PERSON_JSON_SYSTEM},
                    {"role": "user", "content": format_prompt},
                ],
                max_tokens=640,
                temperature=0.0,
            )
        raw = _json_text(formatted_response.choices[0].message.content).strip()
        comparison = _parse_person_reference_result(raw)
        if not comparison.get("schema_valid"):
            LOGGER.warning("[welcome] invalid MiniCPM comparison schema; retrying same two photos once scene=%s raw=%r",
                           scene_path, raw[:1000])
            try:
                retry, retry_raw = self._retry_welcome_person_comparison(reference_path, scene_path)
            except TaskCancelled:
                raise
            except Exception as exc:
                LOGGER.warning("[welcome] Qwen comparison retry failed scene=%s error=%s", scene_path, exc)
                retry, retry_raw = None, ""
            if retry is not None:
                LOGGER.info("[welcome] Qwen comparison retry scene=%s schema_valid=%s found=%s score=%.2f raw=%r",
                            scene_path, retry.get("schema_valid"), retry.get("found"),
                            float(retry.get("score") or 0), retry_raw[:1500])
                if retry.get("schema_valid"):
                    comparison = retry
                    raw = retry_raw
                    comparison["comparison_source"] = "qwen_retry"
        comparison["presence_gate"] = presence
        comparison["reasoning_summary"] = reasoning_raw[:2000]
        LOGGER.info(
            "[vision] compare_person_reference response scene=%s found=%s confidence=%r "
            "score=%.2f schema_valid=%s comparisons=%r reasoning=%r raw=%r",
            scene_path,
            bool(comparison.get("found")),
            comparison.get("confidence"),
            float(comparison.get("score") or 0.0),
            bool(comparison.get("schema_valid")),
            comparison.get("comparisons"),
            reasoning_raw[:2000],
            raw[:2000],
        )
        return comparison

    def compare_patrol_images(self, before_path: Path, after_path: Path, location_desc: str) -> dict:
        """比较同一巡逻点的前后画面，忽略轻微视角和光照变化，只报告物体级异常。"""
        if self.mock:
            return {"changed": False, "confidence": "high", "summary": "模拟比较未发现异常。", "changes": []}
        if not before_path.exists() or not after_path.exists():
            raise FileNotFoundError("巡逻基线图片或当前图片不存在")

        with self.infer_lock:
            from jaka_robot.agent.client import _client
            from jaka_robot.perception.vision import _image_data_url, _is_minicpm_model
            from jaka_robot.settings import VISION_MODEL

            is_minicpm = _is_minicpm_model(VISION_MODEL)
            before_url = _image_data_url(str(before_path), VISION_MODEL)
            after_url = _image_data_url(str(after_path), VISION_MODEL)
            patrol_prompt = (
                f"你是机器人巡逻的严格变化检测器。位置：{location_desc}。"
                "图片1是上次基线，图片2是本次画面。忽略轻微相机位置、透视、曝光、阴影和人员姿态差异；"
                "只把明确的物品新增、缺失、移动，门窗或设备状态改变、明显环境异常判为 changed=true。"
                "不确定时必须 changed=false 或 confidence=low。只输出 JSON："
                '{"changed":true,"confidence":"high|medium|low","summary":"中文结论",'
                '"changes":[{"type":"added|removed|moved|state|changed","item":"物品","detail":"变化说明"}]}'
            )
            if is_minicpm:
                response = _client().chat.completions.create(
                    model=VISION_MODEL,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": before_url}},
                            {"type": "image_url", "image_url": {"url": after_url}},
                            {"type": "text", "text": patrol_prompt},
                        ],
                    }],
                    max_tokens=384,
                    temperature=0.0,
                )
            else:
                response = _vision_completion(
                    _client(),
                    model=VISION_MODEL,
                    messages=[
                        {"role": "system", "content": patrol_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": before_url}},
                                {"type": "image_url", "image_url": {"url": after_url}},
                                {"type": "text", "text": "请比较图片1和图片2。"},
                            ],
                        },
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
        return _parse_patrol_result(response.choices[0].message.content)

    def find_target_label(self, instruction: str, reference: dict) -> str:
        """优先使用用户文字；指令没有物品名时让视觉模型识别参考图。"""
        from_text = _find_target_label_from_instruction(instruction)
        if from_text:
            return from_text
        if self.mock:
            return "物品"
        try:
            reference_id = str(reference.get("reference_id") or "")
            suffix = str(reference.get("suffix") or "").lower()
            reference_path = self.reference_path(reference_id, suffix)
            if not reference_path.exists():
                return "物品"
            with self.infer_lock:
                from jaka_robot.agent.client import _client
                from jaka_robot.perception.vision import _image_data_url, _is_minicpm_model
                from jaka_robot.settings import VISION_MODEL

                image_url = _image_data_url(str(reference_path), VISION_MODEL)
                label_prompt = (
                    "识别这张参考图中的主要待寻找物，只输出一个简短中文物品名，"
                    f"不要标点、解释或 Markdown。用户寻物指令：{instruction or '未说明'}"
                )
                if _is_minicpm_model(VISION_MODEL):
                    request_kwargs = {
                        "model": VISION_MODEL,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": image_url}},
                                {"type": "text", "text": label_prompt},
                            ],
                        }],
                        "max_tokens": 32,
                        "temperature": 0.0,
                    }
                else:
                    request_kwargs = {
                        "model": VISION_MODEL,
                        "messages": [
                            {"role": "system", "content": label_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": image_url}},
                                    {"type": "text", "text": "请识别参考物品。"},
                                ],
                            },
                        ],
                        "temperature": 0.0,
                    }
                response = None
                for attempt in range(2):
                    try:
                        response = _client().chat.completions.create(**request_kwargs)
                        break
                    except Exception as exc:
                        http_response = getattr(exc, "response", None)
                        status = (
                            getattr(exc, "status_code", None)
                            or getattr(http_response, "status_code", None)
                        )
                        if status != 500 or attempt > 0:
                            raise
                        LOGGER.warning(
                            "[find] reference label first vision request returned HTTP 500; retrying once"
                        )
                        time.sleep(0.5)
            label = re.sub(r"\s+", "", _json_text(response.choices[0].message.content)).strip("，。！？,.!?；; ")
            return label[:16] or "物品"
        except Exception as exc:
            _log_exception(
                "[find] reference label inference failed",
                exc,
                reference_id=reference.get("reference_id"),
            )
            return "物品"

    def speak(self, text: str):
        """复用执行器的 announce + VoiceAssistant 队列，播报不阻塞任务线程。"""
        check_cancelled()
        text = str(text or "").strip()
        if not text:
            return
        if self.mock:
            print(f"[tts mock] {text}")
            return
        try:
            with self.voice_lock:
                if self.voice is None:
                    from jaka_robot.perception.voice import VoiceAssistant

                    self.voice = VoiceAssistant()
                voice = self.voice
                from jaka_robot.navigation import executor

                executor._VOICE = voice
            executor.announce(text)
        except Exception as exc:
            print(f"[TTS 失败] {exc}")

    @perception_input('voice')
    def ask_and_listen(self, prompt: str) -> str:
        """同步播完迎宾询问后收听一句，避免把喇叭余音误识别为对方回答。"""
        check_cancelled()
        prompt = str(prompt or "").strip()
        if self.mock:
            print(f"[tts mock] {prompt}")
            time.sleep(0.3)
            return os.getenv("JAKA_WEB_MOCK_WELCOME_ANSWER", "是的").strip()
        with self.voice_lock:
            check_cancelled()
            if self.voice is None:
                from jaka_robot.perception.voice import VoiceAssistant

                self.voice = VoiceAssistant()
            print(prompt)
            self.voice.say(prompt, wait=True)
            time.sleep(0.25)
            return (guarded_call(self.voice.listen_utterance) or "").strip()

    @perception_input('voice')
    def listen(self) -> str:
        """用树莓派麦克风听一句话并返回文字; 不在网页请求线程间并发录音。"""
        if self.mock:
            # 仅供没有麦克风/语音模型的电脑测试网页按钮。可用环境变量换成任意测试句，
            # 不参与树莓派真实模式; 真实模式始终返回用户当次说出的自然语言。
            time.sleep(0.7)
            return os.getenv("JAKA_WEB_MOCK_VOICE_TEXT", "这是一条模拟语音输入")
        with self.voice_lock:
            if self.voice is None:
                from jaka_robot.perception.voice import VoiceAssistant

                self.voice = VoiceAssistant()
            return (self.voice.listen_utterance() or "").strip()

    @perception_input('voice')
    def transcribe_mobile_audio(self, audio_bytes: bytes) -> dict:
        """识别手机浏览器上传的录音，不保存原始音频。"""
        request_id = uuid.uuid4().hex
        if self.mock:
            time.sleep(0.1)
            text = os.getenv("JAKA_WEB_MOCK_VOICE_TEXT", "这是一条模拟语音输入").strip()
            if not text:
                raise AudioRequestError("没有识别到有效语音", HTTPStatus.UNPROCESSABLE_ENTITY)
            return {"text": text, "duration_ms": 0, "request_id": request_id}

        pcm, duration_ms = _decode_mobile_audio(audio_bytes)
        with self.voice_lock:
            if self.voice is None:
                from jaka_robot.perception.voice import VoiceAssistant

                self.voice = VoiceAssistant()
            text = (self.voice.transcribe_pcm16(pcm, sr=16000) or "").strip()
        if not text:
            raise AudioRequestError("没有识别到有效语音", HTTPStatus.UNPROCESSABLE_ENTITY)
        return {"text": text, "duration_ms": duration_ms, "request_id": request_id}

    def close(self):
        task = self.tasks.snapshot()
        if task and task.get("status") in ("running", "canceling"):
            try:
                self.tasks.cancel(task["id"])
            except Exception:
                pass
        self.map_updates.close()
        self.tasks.close()
        if getattr(self, 'perception', None):
            self.perception.close()
        if self.voice is not None:
            voice = self.voice
            try:
                from jaka_robot.navigation import executor

                if executor._VOICE is voice:
                    executor._VOICE = None
            except Exception:
                pass
            try:
                voice.close()
            except Exception:
                pass
            self.voice = None

"""JAKA Vision HTTP handlers, UI assets and server startup."""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from jaka_robot.agent.skills import skill_catalog
from jaka_robot.paths import VISION_UI
from jaka_robot.perception.journal import evidence, perception_scope
from jaka_robot.web.common import (
    AUDIO_CONTENT_TYPES,
    LOG_PATH,
    LOGGER,
    MAP_ICON_DIR,
    MAP_ICON_NAMES,
    MAX_AUDIO_BYTES,
    MAX_BODY_BYTES,
    MAX_REFERENCE_BYTES,
    REFERENCE_IMAGE_TYPES,
    VIDEO_DIR,
    AudioRequestError,
    _log_exception,
)
from jaka_robot.web.state import RobotWebState
from jaka_robot.web.tasks import TaskSafetyError

# ======================================================================
#  单页界面
# ======================================================================
PAGE_PATH = VISION_UI / "robot_web_page.html"
SCENE_VIEWER_PATH = VISION_UI / "scene_viewer.html"
PWA_MANIFEST_PATH = VISION_UI / "manifest.webmanifest"
SERVICE_WORKER_PATH = VISION_UI / "service-worker.js"
PWA_ICON_PATH = VISION_UI / "pwa-icon.svg"


def _document() -> bytes:
    """读取前端片段并组装完整 HTML 文档。"""
    try:
        page_html = PAGE_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"前端页面文件不可用: {PAGE_PATH}") from exc
    head = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#f6f7f8">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="default">
  <meta name="apple-mobile-web-app-title" content="JAKA Vision">
  <link rel="manifest" href="/manifest.webmanifest">
  <link rel="icon" href="/pwa-icon.svg" type="image/svg+xml">
  <link rel="apple-touch-icon" href="/pwa-icon.svg">
  <title>JAKA Vision</title>
</head>
<body>
"""
    return (head + page_html + "\n</body>\n</html>\n").encode("utf-8")


# ======================================================================
#  HTTP API
# ======================================================================
class RobotWebHandler(BaseHTTPRequestHandler):
    server_version = "JakaVision/1.0"

    @property
    def state(self) -> RobotWebState:
        return self.server.state

    def log_message(self, fmt, *args):
        LOGGER.info("[http] %s %s - %s", self.command, self.path, fmt % args)

    def log_request(self, code='-', size='-'):
        if self.path == '/api/manual-drive/input' and code == HTTPStatus.OK:
            return
        super().log_request(code, size)

    def _headers(self, status, content_type, length):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "microphone=(self), camera=(self)")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; "
            "media-src 'self' blob:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://unpkg.com",
        )
        self.end_headers()

    def _send_bytes(self, body, content_type, status=HTTPStatus.OK):
        self._headers(status, content_type, len(body))
        self.wfile.write(body)

    def _send_json(self, value, status=HTTPStatus.OK):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _error(self, message, status=HTTPStatus.BAD_REQUEST):
        self._send_json({"error": str(message)}, status)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效 Content-Length") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("请求体为空或过大")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("请求体不是合法 JSON") from exc

    def _read_reference_image(self) -> bytes:
        """读取与 /captures 相同的原始图片字节 HTTP body。"""
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type not in {info[0] for info in REFERENCE_IMAGE_TYPES.values()}:
            raise ValueError("参考图片 Content-Type 不支持")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效 Content-Length") from exc
        if length <= 0 or length > MAX_REFERENCE_BYTES:
            raise ValueError("参考图片请求体为空或过大")
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise ValueError("参考图片上传不完整")
        return payload

    def _read_mobile_audio(self) -> bytes:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type not in AUDIO_CONTENT_TYPES:
            raise AudioRequestError("录音格式不支持", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise AudioRequestError("无效 Content-Length", HTTPStatus.BAD_REQUEST) from exc
        if length <= 0:
            raise AudioRequestError("录音内容为空", HTTPStatus.BAD_REQUEST)
        if length > MAX_AUDIO_BYTES:
            raise AudioRequestError(
                f"录音不能超过 {MAX_AUDIO_BYTES // (1024 * 1024)} MB",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise AudioRequestError("录音上传不完整", HTTPStatus.BAD_REQUEST)
        return payload

    def do_GET(self):
        request_url = urlparse(self.path)
        path = request_url.path
        if path in ('/map-history', '/map-history/'):
            self._send_bytes((VISION_UI / 'robot_map_history_page.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path == '/api/map-history':
            from jaka_robot.scene_graph.versions import snapshot
            query = parse_qs(request_url.query)
            try:
                self._send_json(snapshot(self.state, (query.get('revision') or [None])[0],
                                         (query.get('q') or [''])[0]))
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            except OSError:
                self._error('地图记录不可用', HTTPStatus.NOT_FOUND)
            return
        if path == '/api/conversation/media':
            query = parse_qs(request_url.query)
            try:
                cid = (query.get('id') or [''])[0]
                turn_id = (query.get('turn_id') or [None])[0]
                limit = int((query.get('limit') or ['200'])[0])
                offset = int((query.get('offset') or ['0'])[0])
                rows = self.state.media_archive.list(cid, turn_id, limit, offset)
                self._send_json({'media':rows, 'limit':limit, 'offset':offset,
                                 'next_offset':offset+len(rows) if len(rows)==limit else None})
            except ValueError as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            return
        if path in ('/api/conversations', '/api/conversation'):
            try:
                store = self.state.conversation_store
                if path == '/api/conversations':
                    self._send_json({'conversations':store.list()})
                else:
                    cid = (parse_qs(request_url.query).get('id') or [''])[0]
                    self._send_json({'conversation':store.conversation(cid)})
            except ValueError as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
            return
        if path == "/":
            self._send_bytes(_document(), "text/html; charset=utf-8")
            return
        if path in ('/viewpoints', '/viewpoints/'):
            self._send_bytes((VISION_UI / 'robot_viewpoints_page.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path in ('/api/viewpoints', '/api/viewpoints/image'):
            from jaka_robot.perception.viewpoints import ViewpointChanged, comparisons
            query = parse_qs(request_url.query)
            cid = (query.get('conversation_id') or [''])[0]
            try:
                manager = comparisons(self.state)
                if path.endswith('/image'):
                    body, content_type = manager.image(cid,(query.get('comparison_id') or [''])[0],
                        (query.get('side') or [''])[0],(query.get('sha256') or [''])[0],
                        (query.get('asset_id') or [''])[0])
                    self._send_bytes(body,content_type)
                else:
                    self._send_json(manager.snapshot(cid))
            except ViewpointChanged as exc:
                self._error(exc,HTTPStatus.CONFLICT)
            except (ValueError,TypeError,KeyError) as exc:
                self._error(exc,HTTPStatus.BAD_REQUEST)
            except OSError:
                self._error('对照照片不可用',HTTPStatus.NOT_FOUND)
            return
        if path in ('/acquisition', '/acquisition/'):
            self._send_bytes((VISION_UI / 'robot_acquisition_page.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path in ('/api/acquisition', '/api/acquisition/media', '/api/acquisition/voice'):
            from jaka_robot.perception.acquisition import media, snapshot, voice_snapshot
            from jaka_robot.scene_graph.evidence import EvidenceChanged
            query = parse_qs(request_url.query)
            cid = (query.get('conversation_id') or [''])[0]
            task_id = (query.get('task_id') or [None])[0]
            frame_id = (query.get('frame_id') or [None])[0]
            try:
                if path.endswith('/voice'):
                    self._send_json(voice_snapshot(self.state,cid))
                elif path.endswith('/media'):
                    body, content_type = media(self.state,cid,task_id,frame_id,
                        (query.get('batch_token') or [''])[0], (query.get('kind') or ['rgb'])[0])
                    self._send_bytes(body,content_type)
                else:
                    self._send_json(snapshot(self.state,cid,task_id,frame_id))
            except EvidenceChanged as exc:
                self._error(exc,HTTPStatus.CONFLICT)
            except (FileNotFoundError, OSError):
                self._error('所选封存记录或原始图像不可用',HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc,HTTPStatus.BAD_REQUEST)
            except ImportError:
                self._error('图像解码依赖不可用，未使用替代图像',HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if path in ('/object-detail', '/object-detail/'):
            try:
                self._send_bytes((VISION_UI / 'robot_object_detail_page.html').read_bytes(), 'text/html; charset=utf-8')
            except OSError:
                self._error('多模态详情页不可用', HTTPStatus.NOT_FOUND)
            return
        if path in ('/scene-graph', '/scene-graph/'):
            self._send_bytes((VISION_UI / 'robot_scene_graph_page.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path == '/api/image-edges':
            from jaka_robot.scene_graph.evidence import EvidenceChanged
            from jaka_robot.scene_graph.image_edges import snapshot
            query = parse_qs(request_url.query)
            try:
                selected = (query.get('object_ids') or [''])[0]
                roots = selected.split(',') if selected else []
                self._send_json(snapshot(self.state, roots,
                    (query.get('snapshot') or [None])[0],
                    int((query.get('max_images') or ['4'])[0]),
                    int((query.get('max_edges') or ['80'])[0]),
                    (query.get('edge_id') or [None])[0]))
            except EvidenceChanged as exc:
                self._error(exc, HTTPStatus.CONFLICT)
            except (FileNotFoundError, OSError):
                self._error('所选对象或共同观测文件不可用', HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            except ImportError:
                self._error('图像解码依赖不可用', HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if path in ('/api/object-evidence', '/api/object-evidence/media'):
            from jaka_robot.scene_graph.evidence import EvidenceChanged, media, snapshot
            query = parse_qs(request_url.query)
            aid = (query.get('ann_id') or [''])[0]
            version = (query.get('snapshot') or [None])[0]
            try:
                if path.endswith('/media'):
                    body, content_type = media(self.state, aid, version,
                        (query.get('observation_id') or [''])[0], (query.get('kind') or ['rgb'])[0])
                    self._send_bytes(body, content_type)
                else:
                    self._send_json(snapshot(self.state, aid, version))
            except EvidenceChanged as exc:
                self._error(exc, HTTPStatus.CONFLICT)
            except (FileNotFoundError, OSError):
                self._error('对象或原始观测文件不可用', HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            except ImportError:
                self._error('图像解码依赖不可用，未使用替代图像', HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if path in ('/perception', '/perception/'):
            self._send_bytes((VISION_UI / 'robot_perception_page.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path in ('/api/perception', '/api/perception/export', '/api/perception/asset'):
            from jaka_robot.web.evidence import asset, snapshot
            query = parse_qs(request_url.query)
            cid = (query.get('conversation_id') or [''])[0]
            tid = (query.get('task_id') or ['inputs'])[0]
            sid = (query.get('mapping_id') or [None])[0]
            try:
                if path.endswith('/asset'):
                    image = asset(self.state, cid, tid, sid,
                        (query.get('frame_id') or [None])[0], (query.get('kind') or ['rgb'])[0])
                    self._send_bytes(image.read_bytes(), mimetypes.guess_type(str(image))[0] or 'image/jpeg')
                else:
                    result = snapshot(self.state, cid, tid, sid, limit=500 if path.endswith('/export') else 80)
                    self._send_json(result)
            except (ValueError, OSError, TypeError) as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            return
        static_assets = {
            "/manifest.webmanifest": (PWA_MANIFEST_PATH, "application/manifest+json; charset=utf-8"),
            "/service-worker.js": (SERVICE_WORKER_PATH, "text/javascript; charset=utf-8"),
            "/pwa-icon.svg": (PWA_ICON_PATH, "image/svg+xml; charset=utf-8"),
        }
        if path in static_assets:
            asset_path, content_type = static_assets[path]
            try:
                self._send_bytes(asset_path.read_bytes(), content_type)
            except OSError as exc:
                self._error(f"PWA 资源不可用: {exc}", HTTPStatus.NOT_FOUND)
            return
        if path in {"/scene-viewer", "/scene-viewer/", "/scene-viewer.html"}:
            try:
                self._send_bytes(SCENE_VIEWER_PATH.read_bytes(), "text/html; charset=utf-8")
            except OSError as exc:
                self._error(f"三维拟物体查看页不可用: {exc}", HTTPStatus.NOT_FOUND)
            return
        if path == "/api/health":
            self._send_json({"ok": True, "mock": self.state.mock})
            return
        if path == '/api/map-updates/configuration':
            from jaka_robot.scene_graph.protocol import digest_json
            self._send_json({'current_base_map_sha256': digest_json(self.state.raw_graph_snapshot()),
                             'slam_signature': self.state.map_slam_signature(),
                             'declared_coordinate_frame_id': self.state.raw_graph_snapshot().get('coordinate_frame_id'),
                             'readiness': self.state.map_updates.readiness(),
                             'calibration_requires_site_verification': True})
            return
        if path in ('/api/map-updates/review', '/api/map-updates/review-image'):
            query = parse_qs(request_url.query)
            try:
                cid = (query.get('conversation_id') or [''])[0]
                turn_id = (query.get('turn_id') or [''])[0]
                task_id = (query.get('task_id') or [''])[0]
                self.state.conversation_store.conversation(cid)
                if path.endswith('/review-image'):
                    frame_id = int((query.get('frame_id') or [''])[0])
                    image = self.state.map_updates.review_image(task_id, cid, turn_id, frame_id)
                    self._send_bytes(image.read_bytes(), 'image/jpeg')
                else:
                    self._send_json({'review': self.state.map_updates.review(task_id, cid, turn_id)})
            except (ValueError, OSError) as exc:
                self._error(exc)
            return
        if path == "/api/skills":
            self._send_json({"skills": skill_catalog()})
            return
        if path == "/api/maps":
            graph = self.state.graph_snapshot()
            self._send_json({"current": graph["name"], "files": self.state.map_files()})
            return
        if path == "/api/map":
            self._send_json(self.state.graph_snapshot(include_object_edit=True))
            return
        if path == "/api/slam":
            self._send_json(self.state.slam_snapshot())
            return
        if path == "/slam-map/image":
            try:
                body, content_type = self.state.slam_image()
                self._send_bytes(body, content_type)
            except FileNotFoundError as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
            return
        if path == "/api/robot/status":
            cid = (parse_qs(request_url.query).get('conversation_id') or [None])[0]
            self._send_json({
                "robot": self.state.tasks.robot_status(),
                "task": self.state.conversation_task(cid) if getattr(self.state,'conversation_store',None) else self.state.tasks.snapshot(),
                "robot_busy": self.state.tasks.is_busy(),
                "map_updates": self.state.map_updates.snapshots(cid),
                "map_update_readiness": self.state.map_updates.readiness(),
                "map_object_edit": self.state.map_updates.object_edit_status(),
                "map_snapshot": self.state.graph_snapshot()['snapshot'],
            })
            return
        if path == "/api/tracks":
            self._send_json(self.state.tasks.tracks_snapshot())
            return
        if path == "/api/task/status":
            cid = (parse_qs(request_url.query).get('conversation_id') or [None])[0]
            task = self.state.tasks.snapshot()
            self._send_json({"task": self.state.conversation_task(cid) if getattr(self.state,'conversation_store',None) else task,
                             "busy": self.state.tasks.is_busy(),
                             "pending": bool(task and task.get('status') in ('planned','needs_clarification'))})
            return
        if path == "/api/mapping/sessions":
            self._send_json(self.state.mapping.sessions_snapshot())
            return
        if path == "/api/mapping/status":
            session_id = (parse_qs(request_url.query).get("session_id") or [None])[0]
            self._send_json(self.state.mapping.snapshot(session_id))
            return
        if path == "/api/mapping/preview":
            query = parse_qs(request_url.query)
            session_id = (query.get("session_id") or [""])[0]
            name = (query.get("name") or [""])[0]
            try:
                preview_path = self.state.mapping.preview_path(session_id, name)
                content_type = mimetypes.guess_type(preview_path.name)[0] or "image/jpeg"
                self._send_bytes(preview_path.read_bytes(), content_type)
            except FileNotFoundError as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._error(exc, HTTPStatus.BAD_REQUEST)
            return
        icon_match = re.fullmatch(r"/map-icons/([a-z]+)\.svg", path)
        if icon_match:
            name = icon_match.group(1)
            if name not in MAP_ICON_NAMES:
                self._error("图标不存在", HTTPStatus.NOT_FOUND)
                return
            icon_path = MAP_ICON_DIR / f"{name}.svg"
            if not icon_path.exists():
                self._error("图标文件不存在", HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(icon_path.read_bytes(), "image/svg+xml; charset=utf-8")
            return
        match = re.fullmatch(r"/captures/([0-9a-f]{32})\.jpg", path)
        if match:
            image_path = self.state.capture_path(match.group(1))
            if not image_path.exists():
                self._error("图片不存在", HTTPStatus.NOT_FOUND)
                return
            body = image_path.read_bytes()
            content_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
            self._send_bytes(body, content_type)
            return
        video_match = re.fullmatch(r"/videos/([0-9a-f]{32})\.(mp4|avi)", path)
        if video_match:
            video_id, suffix = video_match.groups()
            archive = getattr(self.state, 'media_archive', None)
            video_path = archive.resolve(path) if archive else VIDEO_DIR / f"{video_id}.{suffix}"
            if not video_path.exists():
                self._error("视频不存在", HTTPStatus.NOT_FOUND)
                return
            content_type = "video/mp4" if suffix == "mp4" else "video/x-msvideo"
            self._send_bytes(video_path.read_bytes(), content_type)
            return
        reference_match = re.fullmatch(r"/references/([0-9a-f]{32})(\.(?:png|jpg|jpeg|webp))", path)
        if reference_match:
            reference_id, suffix = reference_match.groups()
            try:
                image_path = self.state.reference_path(reference_id, suffix)
            except ValueError as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
                return
            if not image_path.exists():
                self._error("参考图片不存在", HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(image_path.read_bytes(), REFERENCE_IMAGE_TYPES[suffix][0])
            return
        self._error("接口不存在", HTTPStatus.NOT_FOUND)

    def _conversation_plan(self, payload, callback):
        store = getattr(self.state, 'conversation_store', None)
        if not store:
            return callback()
        cid = payload.get('conversation_id')
        user_id = payload.get('user_message_id') or uuid.uuid4().hex
        assistant_id = payload.get('assistant_message_id') or uuid.uuid4().hex
        store.validate_turn_ids(cid, user_id, assistant_id)
        reference = payload.get('reference') or {}
        if not isinstance(reference, dict) or (reference and not store.owns_media(cid, reference.get('image_url', ''))):
            raise ValueError('参考图片未绑定当前会话，请重新上传')
        task = self.state.plan_for_conversation(cid, callback, user_id)
        now = time.time()*1000
        store.message(cid, {'id': user_id,
                           'role':'user','text':payload.get('instruction',''), 'createdAt':now,
                           'referenceStoredImage':(payload.get('reference') or {}).get('image_url','')})
        store.message(cid, {'id':assistant_id,
                           'role':'assistant','text':'任务计划已生成，请检查任务卡并确认后执行。',
                           'state':'done','createdAt':now+1,'taskId':task['id'],'task':task})
        return task

    def do_POST(self):
        request_url = urlparse(self.path)
        path = request_url.path
        try:
            if path in ('/api/viewpoints/capture','/api/viewpoints/third-person'):
                from jaka_robot.perception.viewpoints import (
                    ViewpointBusy,
                    ViewpointChanged,
                    ViewpointUnavailable,
                    comparisons,
                )
                try:
                    manager = comparisons(self.state)
                    if path.endswith('/third-person'):
                        query = parse_qs(request_url.query)
                        value = {key:(query.get(key) or [''])[0] for key in
                                 ('conversation_id','comparison_id','revision','instruction','name')}
                        value['revision'] = value['revision'] or '0'
                        result = manager.update(value['conversation_id'],'third',value['instruction'],
                            value['comparison_id'],value['revision'],payload=self._read_reference_image(),name=value['name'])
                    else:
                        value = self._read_json()
                        result = manager.update(value.get('conversation_id'),'first',value.get('instruction',''),
                            value.get('comparison_id'),value.get('revision',0))
                    self._send_json(result)
                except (ViewpointBusy,ViewpointChanged) as exc:
                    self._error(exc,HTTPStatus.CONFLICT)
                except ViewpointUnavailable as exc:
                    self._error(exc,HTTPStatus.SERVICE_UNAVAILABLE)
                return
            if path == "/api/audio/transcribe":
                cid = (parse_qs(request_url.query).get('conversation_id') or [None])[0]
                if cid:
                    from jaka_robot.web.evidence import validate_conversation
                    validate_conversation(self.state, cid)
                audio_bytes = self._read_mobile_audio()
                with perception_scope(getattr(self.state, 'perception', None), conversation_id=cid):
                    evidence('audio_uploaded', owner='browser_voice', audio_bytes=len(audio_bytes), source='server_received')
                    self._send_json(self.state.transcribe_mobile_audio(audio_bytes))
                return
            if path == "/api/reference/upload" and self.headers.get("Content-Type", "").lower().startswith("image/"):
                name = (parse_qs(request_url.query).get("name") or [""])[0]
                if getattr(self.state, 'conversation_store', None):
                    cid = (parse_qs(request_url.query).get('conversation_id') or [''])[0]
                    self.state.conversation_store.conversation(cid)
                image_bytes = self._read_reference_image()
                if getattr(self.state, 'media_archive', None):
                    turn_id = (parse_qs(request_url.query).get('turn_id') or [uuid.uuid4().hex])[0]
                    result = self.state.save_reference_upload(name, image_bytes,
                        media_scope={'conversation_id':cid,'turn_id':turn_id})
                else:
                    result = self.state.save_reference_upload(name, image_bytes)
                if getattr(self.state, 'conversation_store', None):
                    cid = (parse_qs(request_url.query).get('conversation_id') or [''])[0]
                    self.state.conversation_store.event(cid, 'reference_upload', result)
                self._send_json(result)
                return
            if path.startswith('/api/manual-drive/'):
                if self.headers.get('Content-Type', '').partition(';')[0].strip().lower() != 'application/json':
                    raise ValueError('自由移动端点需要 JSON 请求')
                drive_input = self._read_json()
                if not isinstance(drive_input, dict):
                    raise ValueError('自由移动参数无效')
                if path == '/api/manual-drive/start':
                    self._send_json(self.state.tasks.start_manual(drive_input.get('conversation_id'), drive_input.get('settings')))
                elif path in ('/api/manual-drive/input', '/api/manual-drive/end'):
                    command = ({'completed': drive_input.get('completed')} if path.endswith('/end')
                               else {'direction': drive_input.get('direction'), 'sequence': drive_input.get('sequence')})
                    result = self.state.tasks.manual_command(drive_input.get('task_id'), drive_input.get('control_token'), command)
                    try:
                        self._send_json(result)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass  # The browser may time out while recovering the control connection.
                else:
                    self._error('接口不存在', HTTPStatus.NOT_FOUND)
                return
            payload = self._read_json()
            if path == '/api/conversation/map-update-settings':
                value = self.state.conversation_store.set_map_update_settings(
                    payload.get('conversation_id'), payload.get('settings'))
                self._send_json({'settings': value, 'readiness': self.state.map_updates.readiness()})
                return
            if path == '/api/perception/client-state':
                from jaka_robot.web.evidence import validate_conversation
                cid = payload.get('conversation_id')
                validate_conversation(self.state, cid)
                kind = payload.get('kind')
                if kind not in ('voice_permission_requested','voice_recording','voice_permission_denied',
                                'voice_uploading','voice_canceled','voice_failed'):
                    raise ValueError('浏览器输入状态类型无效')
                with perception_scope(getattr(self.state, 'perception', None), conversation_id=cid):
                    evidence(kind, owner='browser_voice', source='browser_reported', reason=str(payload.get('reason') or '')[:200],
                             action='浏览器上报：结束本次语音流程，保留文字输入，未自动执行机器人任务'
                             if kind in ('voice_permission_denied','voice_failed','voice_canceled') else None)
                self._send_json({'ok': True, 'source': 'browser_reported'})
                return
            if path == '/api/map-updates/submit':
                cid = payload.get('conversation_id')
                # Also reject deleted/nonexistent conversations. The durable
                # outbox checks task AND turn ownership, including older tasks.
                self.state.conversation_store.conversation(cid)
                update = self.state.map_updates.submit(
                    payload.get('task_id'), cid, payload.get('turn_id'))
                self._send_json({'map_update': update})
                return
            if path == '/api/map-updates/confirm-review':
                cid = payload.get('conversation_id')
                self.state.conversation_store.conversation(cid)
                update = self.state.map_updates.confirm_review(payload.get('task_id'), cid,
                    payload.get('turn_id'), payload.get('selection'))
                self._send_json({'map_update': update})
                return
            if path == '/api/map-updates/rollback':
                cid = payload.get('conversation_id')
                self.state.conversation_store.conversation(cid)
                result = self.state.map_updates.rollback_task(payload.get('task_id'), cid, payload.get('turn_id'))
                self._send_json(result)
                return
            if path in ('/api/conversation/create','/api/conversation/import','/api/conversation/delete'):
                store = self.state.conversation_store
                managing_delete = path.endswith('/delete')
                if managing_delete and not self.state.agent_lock.acquire(blocking=False):
                    raise ValueError('对话正在处理，请稍后再管理会话')
                try:
                    if path.endswith('/create'):
                        result = store.create(payload.get('id'), payload.get('title','新对话'))
                    elif path.endswith('/import'):
                        store.import_legacy(payload)
                        result = None
                    else:
                        with self.state.tasks.lock:
                            live_task = self.state.tasks.snapshot() or {}
                            if live_task.get('conversation_id') == payload.get('id') and self.state.tasks.is_busy():
                                raise ValueError('任务仍在运行或清理资源，请稍后再删除会话')
                            store.delete(payload.get('id'))
                        self.state.agent_sessions.pop(payload.get('id'), None)
                        result = None
                    self._send_json({'ok':True,'conversation':result})
                finally:
                    if managing_delete:
                        self.state.agent_lock.release()
                return
            if path == "/api/agent/chat":
                if not isinstance(payload, dict):
                    raise ValueError("请求体必须是对象")
                if self.headers.get("Accept") != "application/x-ndjson":
                    self._send_json(self.state.agent_chat(payload))
                    return
                # Close-delimited NDJSON: flush progress immediately, never cache robot data.
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                disconnected = False
                def emit(event):
                    nonlocal disconnected
                    if disconnected:
                        return
                    try:
                        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        # Closing a browser does not discard the originating conversation's result.
                        disconnected = True

                try:
                    result = self.state.agent_chat(payload, emit)
                    emit({"type": "final", **result})
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    LOGGER.warning("[agent] request failed type=%s", type(exc).__name__)
                    try:
                        emit({"type": "error", "text": str(exc) if isinstance(exc, ValueError) else "对话服务暂时不可用，请稍后重试；机器人没有通过此对话自动执行动作。"})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return
            if path == "/api/capture":
                cid = payload.get('conversation_id')
                if cid:
                    from jaka_robot.web.evidence import validate_conversation
                    validate_conversation(self.state, cid)
                with perception_scope(getattr(self.state, 'perception', None), conversation_id=cid):
                    capture_id, _ = self.state.capture()
                self._send_json({
                    "capture_id": capture_id,
                    "image_url": f"/captures/{capture_id}.jpg",
                })
                return
            if path == "/api/route":
                question = str(payload.get("question") or "").strip()
                if not question:
                    raise ValueError("问题不能为空")
                history = payload.get("history") or []
                if not isinstance(history, list):
                    raise ValueError("history 必须是列表")
                has_reference = payload.get("has_reference", False)
                if not isinstance(has_reference, bool):
                    raise ValueError("has_reference 必须是布尔值")
                LOGGER.info(
                    "[route] request question=%r has_reference=%s history_items=%d",
                    question,
                    has_reference,
                    len(history),
                )
                decision = self.state.route(question, history, has_reference=has_reference)
                self._send_json({
                    "mode": decision["mode"],
                    "needs_camera": decision["mode"] == "vision",
                    "text": decision["answer"],
                    "target_ids": decision.get("target_ids") or [],
                })
                return
            if path == "/api/reference/upload":
                name = str(payload.get("name") or "")
                encoded = str(payload.get("image_base64") or "")
                if not name or not encoded:
                    raise ValueError("请提供参考图片文件名和内容")
                if getattr(self.state, 'conversation_store', None):
                    self.state.conversation_store.conversation(payload.get('conversation_id'))
                if getattr(self.state, 'media_archive', None):
                    result = self.state.save_reference_image(name, encoded, media_scope={
                        'conversation_id':payload.get('conversation_id'), 'turn_id':payload.get('turn_id') or uuid.uuid4().hex})
                else:
                    result = self.state.save_reference_image(name, encoded)
                if getattr(self.state, 'conversation_store', None):
                    self.state.conversation_store.event(payload.get('conversation_id'), 'reference_upload', result)
                self._send_json(result)
                return
            if path == "/api/map/select":
                graph = self.state.select_map(str(payload.get("name") or ""))
                self._send_json(graph)
                return
            if path == '/api/map/objects/edit':
                if self.state.mock:
                    raise ValueError('模拟服务不修改正式地图')
                if self.headers.get_content_type() != 'application/json' or not isinstance(payload, dict):
                    raise ValueError('物体编辑需要 JSON 请求')
                result = self.state.map_updates.edit_object(payload.get('ann_id'), payload.get('action'), payload.get('map_hash'))
                self._send_json(result, HTTPStatus.CONFLICT if result['status'] == 'rejected' else HTTPStatus.OK)
                return
            if path == "/api/map/upload":
                graph_data = payload.get("graph")
                if not isinstance(graph_data, dict):
                    raise ValueError("graph 必须是 JSON 对象")
                graph = self.state.upload_map(str(payload.get("name") or "浏览器地图.json"), graph_data)
                self._send_json(graph)
                return
            if path == "/api/slam/upload":
                name = str(payload.get("name") or "slam.png")
                encoded = str(payload.get("image_base64") or "")
                self._send_json(self.state.upload_slam_image(name, encoded))
                return
            if path == "/api/slam/calibration":
                calibration = payload.get("calibration")
                if not isinstance(calibration, dict):
                    raise ValueError("calibration 必须是对象")
                self._send_json(self.state.update_slam_calibration(calibration))
                return
            if path == "/api/slam/refresh":
                self._send_json(self.state.refresh_slam_from_chassis())
                return
            if path == "/api/slam/reload-local":
                self._send_json(self.state.reload_local_slam())
                return
            if path == "/api/slam/auto-calibrate":
                self._send_json(self.state.reset_slam_calibration())
                return
            if path == "/api/task/plan":
                instruction = str(payload.get("instruction") or "").strip()
                if not instruction:
                    raise ValueError("任务指令不能为空")
                self._send_json({"task": self._conversation_plan(payload, lambda: self.state.tasks.plan(instruction))})
                return
            if path == "/api/task/patrol/plan":
                instruction = str(payload.get("instruction") or "").strip()
                snapshot = payload.get("map_snapshot")
                if not instruction or not isinstance(snapshot, str) or not snapshot:
                    raise ValueError("请先加载地图并选择巡逻地点")
                self._send_json({"task": self._conversation_plan(payload, lambda: self.state.tasks.plan_skill(
                    "patrol", instruction, target_ann_ids=payload.get("target_ann_ids"),
                    rounds=payload.get("rounds", -1), expected_map_snapshot=snapshot,
                ))})
                return
            if path == "/api/task/find-object/plan":
                instruction = str(payload.get("instruction") or "").strip()
                reference = payload.get("reference")
                if not instruction:
                    raise ValueError("寻物指令不能为空")
                if not isinstance(reference, dict):
                    raise ValueError("请先上传参考图片")
                reference_id = str(reference.get("reference_id") or "")
                suffix = str(reference.get("suffix") or "").lower()
                reference_path = self.state.reference_path(reference_id, suffix)
                if not reference_path.exists():
                    raise FileNotFoundError("参考图片不存在或已过期")
                content_type = REFERENCE_IMAGE_TYPES[suffix][0]
                expected_url = f"/references/{reference_id}{suffix}"
                if reference.get("image_url") != expected_url or reference.get("content_type") != content_type:
                    raise ValueError("参考图片元信息无效")
                safe_reference = {
                    "reference_id": reference_id,
                    "suffix": suffix,
                    "content_type": content_type,
                    "image_url": expected_url,
                }
                self._send_json({"task": self._conversation_plan(payload, lambda: self.state.tasks.plan_skill("find_object", instruction, reference=safe_reference))})
                return
            if path == "/api/task/welcome/plan":
                instruction = str(payload.get("instruction") or "").strip()
                reference = payload.get("reference")
                if not instruction:
                    raise ValueError("迎宾指令不能为空")
                if not isinstance(reference, dict):
                    raise ValueError("请先上传目标人物的参考照片")
                reference_id = str(reference.get("reference_id") or "")
                suffix = str(reference.get("suffix") or "").lower()
                reference_path = self.state.reference_path(reference_id, suffix)
                if not reference_path.exists():
                    raise FileNotFoundError("人物参考图片不存在或已过期")
                content_type = REFERENCE_IMAGE_TYPES[suffix][0]
                expected_url = f"/references/{reference_id}{suffix}"
                if (
                    reference.get("image_url") != expected_url
                    or reference.get("content_type") != content_type
                ):
                    raise ValueError("人物参考图片元信息无效")
                try:
                    pickup_ann_id = int(payload.get("pickup_ann_id"))
                    return_ann_id = int(payload.get("return_ann_id"))
                except (TypeError, ValueError) as exc:
                    raise ValueError("请在地图中分别选择接人点和返回点") from exc
                safe_reference = {
                    "reference_id": reference_id,
                    "suffix": suffix,
                    "content_type": content_type,
                    "image_url": expected_url,
                }
                self._send_json({
                    "task": self._conversation_plan(payload, lambda: self.state.tasks.plan_skill(
                        "welcome", instruction,
                        reference=safe_reference,
                        pickup_ann_id=pickup_ann_id,
                        return_ann_id=return_ann_id,
                    ))
                })
                return
            if path == "/api/task/execute":
                task_id = str(payload.get("task_id") or "")
                if getattr(self.state, 'conversation_store', None):
                    self.state.require_task_owner(task_id, payload.get('conversation_id'))
                    self.state.conversation_store.event(payload.get('conversation_id'), 'user_confirmed_task', {'task_id':task_id})
                self._send_json({"task": self.state.tasks.execute(task_id)})
                return
            if path == "/api/task/welcome-confirm":
                task_id = str(payload.get("task_id") or "")
                if getattr(self.state, 'conversation_store', None):
                    self.state.require_task_owner(task_id, payload.get('conversation_id'))
                self._send_json({"task": self.state.tasks.confirm_welcome_guest(
                    task_id, payload.get("confirmation_id"), payload.get("accepted"),
                    payload.get("conversation_id"),
                )})
                return
            if path == "/api/task/cancel":
                task_id = str(payload.get("task_id") or "")
                if getattr(self.state, 'conversation_store', None):
                    self.state.require_task_owner(task_id, payload.get('conversation_id'))
                    self.state.conversation_store.event(payload.get('conversation_id'), 'user_canceled_task', {'task_id':task_id})
                self._send_json({"task": self.state.tasks.cancel(task_id)})
                return
            if path == "/api/mapping/plan":
                if payload.get('conversation_id'):
                    from jaka_robot.web.evidence import validate_conversation
                    validate_conversation(self.state, payload['conversation_id'])
                self._send_json({"session": self.state.mapping.plan(payload)})
                return
            if path == "/api/mapping/start":
                session_id = str(payload.get("session_id") or "")
                self._send_json({"session": self.state.mapping.start(session_id, resume=False)})
                return
            if path == "/api/mapping/resume":
                session_id = str(payload.get("session_id") or "")
                self._send_json({"session": self.state.mapping.start(session_id, resume=True)})
                return
            if path == "/api/mapping/cancel":
                session_id = str(payload.get("session_id") or "")
                self._send_json({"session": self.state.mapping.cancel(session_id)})
                return
            if path == "/api/mapping/apply":
                session_id = str(payload.get("session_id") or "")
                self._send_json({"map": self.state.mapping.apply(session_id)})
                return
            if path == "/api/tracks/save":
                track = self.state.tasks.save_current_track(str(payload.get("name") or ""))
                result = self.state.tasks.tracks_snapshot()
                result["track"] = track
                self._send_json(result)
                return
            if path == "/api/tracks/delete":
                track_id = str(payload.get("track_id") or "")
                if not track_id:
                    raise ValueError("缺少轨迹 ID")
                self._send_json(self.state.tasks.delete_saved_track(track_id))
                return
            if path == "/api/tracks/clear-current":
                self._send_json(self.state.tasks.clear_current_track())
                return
            if path == "/api/infer":
                capture_id = str(payload.get("capture_id") or "")
                question = str(payload.get("question") or "").strip()
                if not question:
                    raise ValueError("问题不能为空")
                history = payload.get("history") or []
                if not isinstance(history, list):
                    raise ValueError("history 必须是列表")
                answer = self.state.infer(capture_id, question, history)
                self._send_json({"text": answer})
                return
            if path == "/api/listen":
                cid = payload.get('conversation_id')
                if cid:
                    from jaka_robot.web.evidence import validate_conversation
                    validate_conversation(self.state, cid)
                with perception_scope(getattr(self.state, 'perception', None), conversation_id=cid):
                    self._send_json({"text": self.state.listen()})
                return
            self._error("接口不存在", HTTPStatus.NOT_FOUND)
        except TaskSafetyError as exc:
            LOGGER.warning("[task] execution blocked: %s", exc)
            self._error(exc, HTTPStatus.CONFLICT)
        except AudioRequestError as exc:
            self._error(exc, exc.status)
        except FileNotFoundError as exc:
            self._error(exc, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._error(exc, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            _log_exception(
                "[http] POST request failed",
                exc,
                method="POST",
                path=path,
                client=self.address_string(),
            )
            self._error(exc, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self):
        request_url = urlparse(self.path)
        if request_url.path != "/api/mapping/session":
            self._error("接口不存在", HTTPStatus.NOT_FOUND)
            return
        session_id = (parse_qs(request_url.query).get("session_id") or [""])[0]
        try:
            self._send_json(self.state.mapping.delete(session_id))
        except ValueError as exc:
            self._error(exc, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._error(exc, HTTPStatus.CONFLICT)
        except Exception as exc:
            _log_exception(
                "[http] DELETE request failed",
                exc,
                method="DELETE",
                path=request_url.path,
                client=self.address_string(),
            )
            self._error(exc, HTTPStatus.INTERNAL_SERVER_ERROR)


class RobotWebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, state):
        super().__init__(address, handler)
        self.state = state

    def handle_error(self, request, client_address):
        """记录未被请求处理器捕获的异常，避免只在终端看到连接断开。"""
        exc_type, exc, _ = sys.exc_info()
        if exc is not None:
            _log_exception(
                "[http] unhandled request exception",
                exc,
                method=getattr(request, "command", None),
                client=client_address,
                exception_type=getattr(exc_type, "__name__", None),
            )
        else:
            LOGGER.error("[http] unhandled request exception client=%r", client_address)


def main():
    parser = argparse.ArgumentParser(description="JAKA 视觉助手 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mock", action="store_true", help="不连接相机/模型/麦克风")
    args = parser.parse_args()

    from jaka_robot.agent.model_config import load_model_config
    model_config = load_model_config()
    for key, value in sorted(model_config.items()):
        LOGGER.info("[models] %s=%s", key, value)

    state = RobotWebState(mock=args.mock)
    server = RobotWebServer((args.host, args.port), RobotWebHandler, state)
    print(f"[web] JAKA Vision 正在监听: http://{args.host}:{server.server_port}")
    if args.host == "0.0.0.0":
        print(f"[web] 远程浏览器请访问: http://<树莓派IP>:{server.server_port}")
        print(f"[web] SSH 转发后请访问: http://127.0.0.1:{args.port}")
    print(f"[web] mode={'mock' if args.mock else 'hardware'} | Ctrl+C 退出")
    LOGGER.info("[web] backend log file: %s", LOG_PATH)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 正在关闭")
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()

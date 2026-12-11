"""Measured, task-scoped perception evidence. Never captures or moves hardware.

Camera threads update bounded memory/queues only. A separate writer persists
events; missing/history gaps remain explicit rather than fabricated successes.
"""
from collections import deque
from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
import copy
import hashlib
import json
import math
from pathlib import Path
import queue
import sqlite3
import struct
import threading
import time
import uuid

_scope = ContextVar('perception_evidence_scope', default=(None, {}))
ALLOWED_DETAILS = {'owner', 'request_id', 'wait_ms', 'duration_ms', 'reason', 'action',
    'image_url', 'width', 'height', 'frames', 'audio_bytes', 'characters', 'duration_audio_ms',
    'queue_current', 'queue_capacity', 'queue_peak', 'queue_rejected', 'frame_count',
    'skipped_frames', 'phase', 'source', 'state', 'error_type', 'camera_serial'}


@contextmanager
def perception_scope(journal=None, **identity):
    current, previous = _scope.get()
    if journal is None:
        journal = current
    value = {**previous, **{k: v for k, v in identity.items() if v is not None}}
    token = _scope.set((journal, value))
    try:
        yield
    finally:
        _scope.reset(token)


def evidence(kind, **details):
    journal, identity = _scope.get()
    if journal is not None:
        journal.record(identity, kind, details)


def perception_input(owner):
    """Observe existing methods without changing return values or fallbacks."""
    def decorate(function):
        @wraps(function)
        def call(self, *args, **kwargs):
            identity = kwargs.get('media_scope') or {}
            with perception_scope(getattr(self, 'perception', None), **identity):
                try:
                    with perception_operation(owner):
                        result = function(self, *args, **kwargs)
                        if owner == 'image' and isinstance(result, tuple):
                            evidence('image_saved', owner=owner, image_url='/captures/'+result[0]+'.jpg')
                        elif owner == 'voice':
                            text = result.get('text') if isinstance(result, dict) else result
                            evidence('voice_result', owner=owner, characters=len(str(text or '')),
                                     duration_audio_ms=result.get('duration_ms') if isinstance(result, dict) else None)
                        return result
                except Exception:
                    evidence('fallback', owner=owner,
                             action='本次输入失败，不复用旧输入、不自动发送任务；保留文本交互入口')
                    raise
        return call
    return decorate


@contextmanager
def perception_operation(owner, **details):
    request_id = uuid.uuid4().hex
    started = time.monotonic()
    evidence('input_started', owner=owner, request_id=request_id, **details)
    try:
        yield
    except Exception as exc:
        evidence('input_canceled' if type(exc).__name__ == 'TaskCancelled' else 'input_failed', owner=owner, request_id=request_id,
                 duration_ms=round((time.monotonic()-started)*1000, 2),
                 reason=str(exc), error_type=type(exc).__name__)
        raise
    else:
        evidence('input_completed', owner=owner, request_id=request_id,
                 duration_ms=round((time.monotonic()-started)*1000, 2))


@contextmanager
def camera_access(lock, owner, blocking=True):
    request_id = uuid.uuid4().hex
    started = time.monotonic()
    evidence('camera_requested', owner=owner, request_id=request_id)
    acquired = lock.acquire(blocking=blocking)
    waited = round((time.monotonic()-started)*1000, 2)
    if not acquired:
        evidence('camera_deferred', owner=owner, request_id=request_id,
                 wait_ms=waited, action='相机忙，延迟重试，不抢占现有使用者')
        yield False
        return
    acquired_at = time.monotonic()
    evidence('camera_acquired', owner=owner, request_id=request_id, wait_ms=waited)
    try:
        yield True
    except Exception as exc:
        evidence('camera_canceled' if type(exc).__name__ == 'TaskCancelled' else 'camera_failed', owner=owner, request_id=request_id,
                 reason=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        lock.release()
        evidence('camera_released', owner=owner, request_id=request_id,
                 duration_ms=round((time.monotonic()-acquired_at)*1000, 2))


class PerceptionJournal:
    def __init__(self, path, mode='hardware', max_pending=512, source_revision=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.source_revision = source_revision
        self.lock = threading.RLock()
        self.pending = queue.Queue(maxsize=max_pending)
        self.stop = threading.Event()
        self.states, self.recent, self.active = {}, deque(maxlen=512), {}
        self.dropped = 0
        self.error = None
        self.unclean_history = False
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript('''PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS perception_states (
                    conversation_id TEXT, task_id TEXT, body TEXT,
                    PRIMARY KEY(conversation_id,task_id));
                CREATE TABLE IF NOT EXISTS perception_events (
                    id TEXT PRIMARY KEY, conversation_id TEXT, task_id TEXT,
                    created REAL, body TEXT);
                CREATE INDEX IF NOT EXISTS perception_events_scope
                    ON perception_events(conversation_id,task_id,created);
                CREATE TABLE IF NOT EXISTS perception_health (key TEXT PRIMARY KEY,value TEXT);
            ''')
            health = dict(db.execute('SELECT key,value FROM perception_health'))
            self.dropped = int(health.get('dropped_records', '0'))
            self.unclean_history = health.get('clean_shutdown') == '0' or health.get('unclean_history') == '1'
            with db:
                db.execute('INSERT OR REPLACE INTO perception_health VALUES(?,?)',('clean_shutdown','0'))
                db.execute('INSERT OR REPLACE INTO perception_health VALUES(?,?)',('unclean_history','1' if self.unclean_history else '0'))
            self.states = {(row[0], row[1]): json.loads(row[2]) for row in
                db.execute('SELECT conversation_id,task_id,body FROM perception_states')}
        self.thread = threading.Thread(target=self._write, daemon=True, name='PerceptionEvidenceWriter')
        self.thread.start()

    def _state(self, key):
        if key not in self.states:
            self.states[key] = {
                'task_id': key[1] or None, 'counters': {}, 'latest': {}, 'started_at': time.time()}
        return self.states[key]

    def record(self, identity, kind, details):
        # Diagnostics may never change the outcome of a camera/robot operation.
        try:
            cid, tid = identity.get('conversation_id') or '', identity.get('task_id') or ''
            if not cid:  # No cross-conversation attribution by guessing the latest task.
                return
            clean = {}
            for key, value in details.items():
                if key not in ALLOWED_DETAILS or value is None:
                    continue
                if type(value) not in (str, int, float, bool):
                    continue  # Never serialize SDK objects, arrays or raw audio/images.
                if key == 'camera_serial' and not isinstance(value, str):
                    continue
                if type(value) in (int, float) and not math.isfinite(value):
                    continue
                clean[key] = value[:600] if isinstance(value, str) else value
            now = time.time()
            event = {'id': uuid.uuid4().hex, 'conversation_id': cid, 'task_id': tid or None,
                     'turn_id': identity.get('turn_id'), 'created_at': now, 'kind': kind,
                     'mode': self.mode, 'details': clean}
            event['source_revision'] = self.source_revision
            key = (cid, tid)
            with self.lock:
                state = self._state(key)
                state['observed_modes'] = sorted(set(state.get('observed_modes', [])+
                                                    ([state['mode']] if state.get('mode') else [])+[self.mode]))
                counters = state['counters']
                counters[kind] = counters.get(kind, 0)+1
                state['latest'][clean.get('owner') or kind] = event
                state.update(updated_at=now, mode=self.mode)
                if 'queue_current' in clean:
                    state['queue'] = {k: clean[k] for k in (
                        'queue_current', 'queue_capacity', 'queue_peak', 'queue_rejected',
                        'frame_count', 'skipped_frames') if k in clean}
                if kind == 'camera_acquired':
                    counters['camera_wait_ms'] = counters.get('camera_wait_ms', 0)+clean.get('wait_ms', 0)
                    counters['camera_wait_max_ms'] = max(counters.get('camera_wait_max_ms', 0), clean.get('wait_ms', 0))
                operation_id = clean.get('request_id')
                if operation_id:
                    if kind in ('input_started', 'camera_acquired'):
                        self.active[operation_id] = event
                    elif kind in ('input_failed', 'input_canceled', 'input_completed', 'camera_released'):
                        self.active.pop(operation_id, None)
                self.recent.append(event)
                # Bounded queue; do not wait for SQLite while owning the camera.
                try:
                    self.pending.put_nowait((event, copy.deepcopy(state)))
                except queue.Full:
                    self.dropped += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: evidence record unavailable'

    def _write(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=2)) as db:
                while not self.stop.is_set() or not self.pending.empty():
                    try:
                        first = self.pending.get(timeout=.15)
                    except queue.Empty:
                        continue
                    batch = [first]
                    while len(batch) < 64:
                        try: batch.append(self.pending.get_nowait())
                        except queue.Empty: break
                    try:
                        with db:
                            for event, state in batch:
                                cid, tid = event['conversation_id'], event['task_id'] or ''
                                db.execute('INSERT OR REPLACE INTO perception_events VALUES(?,?,?,?,?)',
                                    (event['id'], cid, tid, event['created_at'], json.dumps(event, ensure_ascii=False)))
                                db.execute('INSERT OR REPLACE INTO perception_states VALUES(?,?,?)',
                                    (cid, tid, json.dumps(state, ensure_ascii=False)))
                            db.execute('INSERT OR REPLACE INTO perception_health VALUES(?,?)',
                                       ('dropped_records',str(self.dropped)))
                        self.error = None
                    except Exception as exc:
                        self.error = f'{type(exc).__name__}: evidence persistence unavailable'
                        self.dropped += len(batch)
                    finally:
                        for _ in batch: self.pending.task_done()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: evidence writer unavailable'

    def snapshot(self, cid, tid=None, limit=80):
        limit = min(500, max(1, int(limit)))
        # Never hold the camera-facing journal mutex across SQLite I/O.
        with closing(sqlite3.connect(self.path, timeout=.5)) as db:
            states = {row[0]: json.loads(row[1]) for row in db.execute(
                'SELECT task_id,body FROM perception_states WHERE conversation_id=?', (cid,))}
            rows = db.execute('SELECT body FROM perception_events WHERE conversation_id=? '
                'AND (? IS NULL OR task_id=?) ORDER BY created DESC,rowid DESC LIMIT ?',
                (cid, tid, tid, limit)).fetchall()
        with self.lock:
            states.update({key[1]: copy.deepcopy(value) for key, value in self.states.items() if key[0] == cid})
            events = {value['id']: value for value in [json.loads(row[0]) for row in rows]}
            events.update({event['id']: copy.deepcopy(event) for event in self.recent
                           if event['conversation_id'] == cid and (tid is None or (event['task_id'] or '') == tid)})
            return {'recording_mode': self.mode, 'states': [s for key, s in states.items() if tid is None or key == tid],
                    'events_limit': limit, 'event_window_only': True,
                    'events': sorted(events.values(), key=lambda event: event['created_at'], reverse=True)[:limit],
                    'active': [copy.deepcopy(e) for e in self.active.values()
                               if e['conversation_id'] == cid and (tid is None or (e['task_id'] or '') == tid)],
                    'persistence': {'healthy': self.error is None and self.dropped == 0 and not self.unclean_history,
                                    'error': self.error, 'dropped_records': self.dropped,
                                    'unclean_history': self.unclean_history,
                                    'pending_records': self.pending.qsize()},
                    'history_note': '只包含启用取证记录之后的实际操作；历史空白不代表零次或成功。'}

    def voice_snapshot(self, cid, limit=40):
        """Conversation-wide speech events, not evicted by RGB-D frame traffic.

        Read existing records only; do not attribute a pre-task utterance to a
        later task or treat server processing time as microphone sample time.
        """
        limit = min(80, max(1, int(limit)))
        with closing(sqlite3.connect(self.path, timeout=.5)) as db:
            rows = db.execute('SELECT body FROM perception_events WHERE conversation_id=? '
                "AND json_extract(body,'$.details.owner') IN ('voice','browser_voice') "
                'ORDER BY created DESC,rowid DESC LIMIT ?', (cid, limit)).fetchall()
        with self.lock:
            events = {value['id']: value for value in [json.loads(row[0]) for row in rows]}
            events.update({event['id']: copy.deepcopy(event) for event in self.recent
                if event['conversation_id'] == cid
                and event.get('details', {}).get('owner') in ('voice', 'browser_voice')})
            return {'recording_mode': self.mode, 'event_window_only': True,
                'events': sorted(events.values(), key=lambda e:e['created_at'], reverse=True)[:limit],
                'persistence': {'healthy': self.error is None and self.dropped == 0 and not self.unclean_history}}

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)
        if not self.thread.is_alive() and self.pending.empty():
            try:
                with closing(sqlite3.connect(self.path, timeout=.2)) as db:
                    with db:
                        db.execute('INSERT OR REPLACE INTO perception_health VALUES(?,?)',('clean_shutdown','1'))
                        db.execute('INSERT OR REPLACE INTO perception_health VALUES(?,?)',('dropped_records',str(self.dropped)))
            except Exception:
                self.error = 'evidence shutdown marker unavailable'


class UnavailableJournal:
    """Explicitly unavailable diagnostics; never pretend zero measured events."""
    def __init__(self, mode, source_revision, reason):
        self.mode, self.source_revision, self.reason = mode, source_revision, reason
    def record(self, *args, **kwargs): pass
    def close(self): pass
    def snapshot(self, *args, **kwargs):
        return {'recording_mode': self.mode, 'states': [], 'events': [], 'active': [],
                'persistence': {'healthy': False, 'error': self.reason,
                                'dropped_records': None, 'pending_records': None},
                'history_note': '诊断存储不可用，未记录不代表零次或成功。'}

    voice_snapshot = snapshot


def read_metadata(folder, limit=120):
    """Read a bounded tail. Explicitly mark partial results; reject unsafe paths."""
    path = Path(folder)/'metadata.jsonl'
    if not path.is_file():
        return [], False
    with path.open('rb') as stream:
        size = path.stat().st_size
        offset = max(0, size-256*1024)
        stream.seek(offset)
        if offset: stream.readline()
        lines = stream.read().decode('utf-8', 'replace').splitlines()
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
            if isinstance(row, dict): rows.append(row)
        except ValueError: pass  # A concurrent append may leave an incomplete last line.
    return rows[-limit:], bool(offset or len(rows) > limit)


def recorded_image(folder, row):
    folder = Path(folder).resolve()
    name = row.get('rgb_path') or ''
    if not isinstance(name, str): raise ValueError('采集图像记录无效')
    for candidate in (folder/name, folder.parent/name):
        resolved = candidate.resolve()
        if resolved.is_relative_to(folder) and resolved.suffix.lower() in ('.jpg', '.jpeg', '.png') and resolved.is_file():
            return resolved
    raise FileNotFoundError('记录对应的真实采集图像不存在')


def route_evidence(session, folder):
    if not session: return None
    plan = session.get('plan') or {}
    points, route = plan.get('points') or [], plan.get('route') or []
    initial = plan.get('initial_pose') or [0, 0, 0]
    step = float((plan.get('options') or session.get('options') or {}).get('heading_step_deg') or 120)
    headings = int(plan.get('heading_count') or max(1, math.ceil(360/step)))
    rows, partial = read_metadata(folder)
    progress = session.get('progress') or {}
    completed = {value['point'] for value in progress.get('completed') or []}
    failed = {value['point'] for value in progress.get('failed') or []}
    waypoints = []
    for order, index in enumerate(route):
        x, y = points[index]
        following = route[order+1] if order+1 < len(route) else index
        nx, ny = points[following]
        theta = math.atan2(ny-y, nx-x) if following != index else float(initial[2])
        status = ('failed' if index in failed else 'completed' if index in completed else
                  'current' if progress.get('status') == 'running' and progress.get('current_point') == index else 'planned')
        waypoints.append({'point_index': index, 'order': order+1, 'xy': [x, y], 'status': status,
                          'headings_rad': [(theta+math.radians(step*h)) % (2*math.pi) for h in range(headings)]})
    dimensions = None
    image_path = Path(folder)/'slam_map.png'
    if image_path.is_file():
        with image_path.open('rb') as stream: header = stream.read(24)
        if header.startswith(b'\x89PNG\r\n\x1a\n') and len(header) == 24:
            dimensions = list(struct.unpack('>II', header[16:24]))
    return {'session_id': session['id'], 'name': session.get('name'), 'status': session.get('status'),
            'plan_fingerprint': hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16],
            'source': 'explore_plan.json + metadata.jsonl + explore_progress.json',
            'created_at': plan.get('created_at'), 'options': session.get('options'),
            'map': plan.get('map'), 'initial_pose': initial, 'waypoints': waypoints,
            'observations': [{k: row.get(k) for k in ('frame_id','timestamp','chassis_xyz','explore_point','heading_index')}
                             for row in rows if recorded_image_exists(folder, row)],
            'observations_partial': partial, 'frames': progress.get('frames'),
            'map_asset_available': (Path(folder)/'slam_map.png').is_file(),
            'map_dimensions': dimensions,
            'reachable_mask_available': (Path(folder)/'reachable_mask.png').is_file(),
            'algorithm': '可达安全区域采样 + 最近邻访问顺序；不宣称全局最短路径。'}


def recorded_image_exists(folder, row):
    try: recorded_image(folder, row); return True
    except (ValueError, OSError): return False

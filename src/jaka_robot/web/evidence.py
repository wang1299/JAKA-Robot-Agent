"""Read-only evidence DTOs and controlled asset lookup. No camera/robot calls."""
import copy
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode

from jaka_robot.agent.memory import valid_id
from jaka_robot.perception.journal import (
    read_metadata,
    recorded_image,
    recorded_image_exists,
    route_evidence,
)


def source_revision():
    """Fingerprint the deployed Python sources independently of the data directory."""
    from jaka_robot.paths import PACKAGE
    fingerprint = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        fingerprint.update(path.relative_to(PACKAGE).as_posix().encode() + b"\0")
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    return fingerprint.hexdigest()[:16]


def validate_conversation(web, cid):
    with web.conversation_store.db() as db:
        web.conversation_store._exists(db, cid)


def _task(web, cid, task_id):
    if task_id == 'inputs': return None
    valid_id(task_id)
    with web.conversation_store.db() as db:
        row = db.execute('SELECT body FROM tasks WHERE conversation_id=? AND id=?', (cid, task_id)).fetchone()
    if not row: raise ValueError('任务不属于所选会话')
    return json.loads(row['body'])


def _session(web, sid):
    if not re.fullmatch(r'[0-9a-f]{32}', str(sid or '')): raise ValueError('建图任务ID非法')
    with web.mapping.lock:
        session = copy.deepcopy(web.mapping.sessions.get(sid))
    if not session: raise ValueError('建图任务不存在')
    folder = Path(web.mapping._session_path(sid))
    if folder.is_symlink(): raise ValueError('建图归档目录不允许为符号链接')
    return session, folder


def _job(web, cid, tid):
    _task(web, cid, tid)
    with web.map_updates.lock:
        job = copy.deepcopy(web.map_updates.jobs.get(tid))
    if not job or job.get('conversation_id') != cid: raise ValueError('该任务没有本会话的RGB-D记录')
    folder = Path(job['directory']).resolve()
    if not folder.is_relative_to(web.media_archive.root.resolve()): raise ValueError('采集目录不在媒体归档中')
    return job, folder


def asset(web, cid, tid, sid, frame_id=None, kind='rgb'):
    validate_conversation(web, cid)
    if sid:
        session, folder = _session(web, sid)
        # Existing mapping sessions are shared robot resources, not guessed conversation tasks.
        if kind in ('map', 'reachable'):
            name = 'slam_map.png' if kind == 'map' else 'reachable_mask.png'
            path = (folder/name).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file(): raise FileNotFoundError('规划底图未记录')
            return path
    else:
        if kind != 'rgb': raise ValueError('资源类型非法')
        _, folder = _job(web, cid, tid)
    rows, _ = read_metadata(folder)
    for row in rows:
        if row.get('frame_id') == int(frame_id): return recorded_image(folder, row)
    raise FileNotFoundError('采集帧不在当前记录窗口内')


def snapshot(web, cid, tid='inputs', sid=None, limit=80):
    validate_conversation(web, cid)
    task = _task(web, cid, tid)
    with web.conversation_store.db() as db:
        tasks = [json.loads(row[0]) for row in db.execute(
            'SELECT body FROM tasks WHERE conversation_id=? ORDER BY updated DESC LIMIT 100', (cid,))]
    with web.mapping.lock:
        mappings = [{'id': value['id'], 'name': value.get('name'), 'status': value.get('status'),
                     'created_at': value.get('created_at')} for value in web.mapping.sessions.values()]
    result = {'schema_version': 1, 'source_revision': web.perception.source_revision,
              'captured_at': time.time(), 'timezone': 'Asia/Shanghai',
              'mode': 'mock' if web.mock else 'hardware', 'conversation_id': cid,
              'task_id': task.get('id') if task else None,
              'task_status': task.get('status') if task else None,
              'tasks': [{k: t.get(k) for k in ('id','instruction','status','turn_id')} for t in tasks],
              'mapping_sessions': sorted(mappings, key=lambda value: value.get('created_at') or 0, reverse=True),
              'settings': web.conversation_store.map_update_settings(cid),
              'map': {k: web.graph_snapshot().get(k) for k in ('name','snapshot','map_revision')},
              'telemetry': web.perception.snapshot(cid, '' if tid == 'inputs' else tid, limit),
              'route': None, 'capture': None,
              'read_only': True,
              'evidence_note': '数据来自实际调用和已有文件；mock测试记录不能作为硬件验收证据。'}
    common = {'conversation_id': cid, 'task_id': tid}
    if sid:
        session, folder = _session(web, sid)
        result['route'] = route_evidence(session, folder)
        result['route']['shared_robot_session'] = session.get('conversation_id') != cid
        result['route']['mode'] = session.get('execution_mode') or 'unrecorded'
        if session.get('conversation_id') == cid:
            result['telemetry'] = web.perception.snapshot(cid, sid, limit)
        result['telemetry_scope_note'] = ('所选建图计划 '+sid if session.get('conversation_id') == cid
                                          else '所选机器人任务/即时输入；共享建图计划不属于当前会话')
        result['route']['map_url'] = '/api/perception/asset?'+urlencode({**common, 'mapping_id': sid, 'kind': 'map'})
        result['route']['reachable_url'] = '/api/perception/asset?'+urlencode({**common, 'mapping_id': sid, 'kind': 'reachable'})
        for row in result['route']['observations']:
            row['image_url'] = '/api/perception/asset?'+urlencode({**common, 'mapping_id': sid, 'frame_id': row['frame_id']})
    if task:
        try:
            job, folder = _job(web, cid, tid)
        except ValueError:
            pass
        else:
            rows, partial = read_metadata(folder)
            result['capture'] = {k: job.get(k) for k in ('status','frame_count','skipped_frames','capture_mode','arrival_capture')}
            result['capture'].update(observations_partial=partial,
                observations=[{**{k: row.get(k) for k in ('frame_id','timestamp','chassis_xyz','capture_phase')},
                    'image_url': '/api/perception/asset?'+urlencode({**common, 'frame_id': row['frame_id']})}
                    for row in rows if recorded_image_exists(folder, row)])
    return result

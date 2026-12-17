"""Read-only view of saved RGB-D, voice and independent IMU recordings.

Only registered sealed batches are readable. No SDK, robot queries, inference,
upload, schema migration or capture settings are invoked by this page.
"""
import copy
import csv
import hashlib
from io import StringIO
import json
import re
from urllib.parse import urlencode
import wave

from jaka_robot.scene_graph.protocol import camera_pose, validate_camera_geometry, validate_pose
from jaka_robot.perception.timing import validate_timing
from jaka_robot.agent.memory import valid_id
from jaka_robot.scene_graph.evidence import (ObjectEvidenceReader, EvidenceChanged, ID, SHA,
    _decode_images, _depth_preview, _finite, _image_path, _matrix, _vector)

MAX_BATCHES = 80
MAX_FRAMES = 256
IMU_RUN = re.compile(r'(?:IMU|RF1)-[0-9]{8}-[0-9]{6}')
IMU_FIELDS = ['device_timestamp_us', 'host_received_us', 'x', 'y', 'z']
MAX_IMU_CSV_BYTES = 4 * 1024 * 1024
TIME_FIELDS = ('timestamp', 'rgb_timestamp', 'depth_timestamp', 'pose_timestamp',
    'rgb_received_timestamp', 'depth_received_timestamp', 'rgb_device_timestamp_us',
    'depth_device_timestamp_us', 'rgb_global_timestamp_us', 'depth_global_timestamp_us',
    'pose_before_timestamp', 'pose_after_timestamp', 'pose_bracket_seconds',
    'device_clock_sync_started_at', 'device_clock_sync_finished_at', 'device_clock_sync_age_seconds')


def _text(value):
    return value[:500] if isinstance(value, str) else None


def _intrinsic(value):
    return copy.deepcopy(value) if isinstance(value, list) and len(value) == 3 and all(_vector(r, 3) for r in value) else None


def _check(function):
    try:
        function()
        return {'status': 'verified', 'reason': None}
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {'status': 'invalid', 'reason': str(exc)[:600]}


def _pose_evidence(value):
    if not isinstance(value, dict):
        return None
    result = {k: value[k] if _finite(value.get(k)) else None for k in
        ('timestamp', 'before_timestamp', 'after_timestamp', 'bracket_seconds')}
    result.update({k:copy.deepcopy(value[k]) if _vector(value.get(k), 3) else None
                   for k in ('xyz', 'before_xyz', 'after_xyz')})
    return result


class AcquisitionReader(ObjectEvidenceReader):
    def batch(self, job):
        with self.lock:
            batch = self._batch(job)
            if batch is None:
                raise FileNotFoundError('本批次尚未封存，不能读取配对图像')
            manifest = batch['manifest']
            if type(manifest.get('frame_count')) is not int:
                raise ValueError('封存帧数必须为整数')
            if batch['mode']=='formal_capture' and manifest.get('capture_mode')=='validation_only':
                raise ValueError('验证批次不能借用正式封存文件名')
            if (manifest.get('conversation_id') != job.get('conversation_id')
                    or manifest.get('turn_id') != job.get('turn_id')):
                raise ValueError('封存记录的会话或对话轮次与登记任务不一致')
            rows = list(batch['rows'].values())
            ids = [r['frame_id'] for r in rows]
            if any(i < 0 for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('封存记录含非法或重复帧 ID')
            raw = json.dumps(manifest, sort_keys=True, ensure_ascii=True, allow_nan=False)
            batch = {**batch, 'token': hashlib.sha256(raw.encode()).hexdigest(),
                     'frames': sorted(rows, key=lambda r:r['timestamp'])}
            return batch

    def files(self, batch, row, kind=None):
        manifest = batch['manifest']
        if manifest.get('depth_unit') != 'millimeter':
            raise ValueError('原始深度单位未明确为毫米')
        paths = [_image_path(batch['folder'], row.get(field), folder) for field,folder in
                 (('rgb_path','rgb'), ('depth_path','depth'))]
        expected = [manifest.get('file_sha256', {}).get(row.get(field)) for field in ('rgb_path','depth_path')]
        if not all(SHA.fullmatch(str(h or '')) for h in expected):
            raise ValueError('RGB-D 文件校验值缺失')
        payloads = [path.read_bytes() for path in paths]
        if [hashlib.sha256(raw).hexdigest() for raw in payloads] != expected:
            raise ValueError('原始 RGB-D 文件已改变，拒绝读取')
        decoded = _decode_images(*payloads)
        if decoded['size'] != manifest.get('dimensions_wh'):
            raise ValueError('RGB-D 原始尺寸与封存记录不一致')
        if kind == 'rgb':
            return payloads[0], 'image/png' if paths[0].suffix.lower()=='.png' else 'image/jpeg'
        if kind == 'depth_raw':
            return payloads[1], 'image/png'
        if kind == 'depth':
            return _depth_preview(decoded), 'image/png'
        return {'status':'verified', 'image_wh':decoded['size'], 'depth_unit':'millimeter',
                'depth_range_mm':decoded['depth_range'], 'rgb_file_sha256':expected[0],
                'depth_file_sha256':expected[1]}


def _scope(web, cid):
    valid_id(cid)
    with web.conversation_store.db() as db:
        web.conversation_store._exists(db, cid)
        tasks = {}
        for row in db.execute('SELECT id,updated,body FROM tasks WHERE conversation_id=? ORDER BY updated DESC', (cid,)):
            try:
                body = json.loads(row['body'])
            except (ValueError, TypeError):
                body = {}
            tasks[row['id']] = {'updated': row['updated'], 'instruction':_text(body.get('instruction'))}
    with web.map_updates.lock:
        jobs = [copy.deepcopy(j) for j in web.map_updates.jobs.values()
                if j.get('conversation_id')==cid and j.get('task_id') in tasks]
    if len({job['task_id'] for job in jobs})!=len(jobs):
        raise ValueError('同一任务有冲突的采集登记，禁止关联')
    jobs.sort(key=lambda j: tasks[j['task_id']]['updated'] or 0, reverse=True)
    reader = getattr(web, 'acquisition_reader', None)
    if reader is None:
        reader = AcquisitionReader(web.media_archive.root)
        web.acquisition_reader = reader
    return jobs, tasks, reader


def _voice(web, cid):
    result = {'status':'unrecorded', 'synchronized_to_rgbd':False,
              'scope':'conversation', 'conversation_id':cid, 'input_state':'unrecorded',
              'latest_event':None, 'latest_result':None, 'event_window_only':True,
              'time_source':'server_processing_event_time_not_audio_sample_time',
              'audio_start_timestamp':None, 'audio_end_timestamp':None, 'samples':None,
              'events':[], 'note':'录音处理事件不等于原始音频与 RGB-D 时间配对'}
    journal = getattr(web, 'perception', None)
    if journal is None:
        return result
    try:
        read_voice = getattr(journal, 'voice_snapshot', None)
        telemetry = read_voice(cid, limit=40) if read_voice else journal.snapshot(cid, None, limit=500)
        result['persistence_healthy'] = telemetry.get('persistence', {}).get('healthy')
        for event in telemetry.get('events', []):
            details = event.get('details') or {}
            if (event.get('conversation_id')!=cid
                    or details.get('owner') not in ('voice','browser_voice')
                    or not _finite(event.get('created_at'))):
                continue
            result['events'].append({'kind':_text(event.get('kind')), 'timestamp':event['created_at'],
                'mode':_text(event.get('mode')), 'owner':details['owner'],
                'task_id':_text(event.get('task_id')), 'turn_id':_text(event.get('turn_id')),
                **{key:details[key] if _finite(details.get(key)) and details[key]>=0 else None
                   for key in ('duration_audio_ms','duration_ms','characters')}})
        result['events'].sort(key=lambda event:event['timestamp'], reverse=True)
        if result['events']:
            result['status'] = 'processing_events_only'
            result['latest_event'] = latest = result['events'][0]
            states = {'voice_permission_requested':'permission_requested',
                'voice_permission_denied':'permission_denied', 'voice_recording':'recording',
                'voice_uploading':'uploading', 'audio_uploaded':'uploading',
                'input_started':'processing', 'voice_result':'recognized',
                'input_completed':'completed', 'input_failed':'failed', 'voice_failed':'failed',
                'fallback':'failed', 'input_canceled':'canceled', 'voice_canceled':'canceled'}
            result['input_state'] = states.get(latest['kind'], 'unknown')
            # A new recording/failure must not borrow an older successful result.
            if result['input_state'] in ('recognized','completed'):
                for event in result['events']:
                    if event['kind']=='voice_result':
                        result['latest_result'] = event
                        result['input_state'] = 'recognized'
                        break
                    if event['kind'] in ('input_started','voice_recording','voice_permission_requested',
                                         'input_failed','voice_failed','voice_canceled','input_canceled'):
                        break
        elif result['persistence_healthy'] is False:
            result.update(status='unavailable', input_state='unavailable')
    except Exception:
        result.update(status='unavailable', input_state='unavailable',
                      note='语音处理事件记录暂不可读；不影响已有 RGB-D 记录')
    return result


def voice_snapshot(web, cid):
    """Lightweight read-only endpoint, independent of selected RGB-D task/files."""
    valid_id(cid)
    with web.conversation_store.db() as db:
        web.conversation_store._exists(db, cid)
    return {'read_only':True, 'conversation_id':cid, 'voice':_voice(web,cid)}


def _imu_file(folder, name, limit):
    path = folder / name
    if path.is_symlink():
        raise ValueError('IMU record must stay in its archive')
    with path.open('rb') as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError('IMU record is too large')
    return data


def _imu_stream(folder, stream, count):
    data = _imu_file(folder, stream + '.csv', MAX_IMU_CSV_BYTES).decode('utf-8')
    rows = csv.DictReader(StringIO(data))
    if rows.fieldnames != IMU_FIELDS or type(count) is not int or count < 1:
        raise ValueError('Invalid IMU stream header or sample count')
    samples = []
    previous = -1
    size = 0
    for size, row in enumerate(rows, 1):
        timestamp = int(row['device_timestamp_us'])
        received = int(row['host_received_us'])
        xyz = [float(row[axis]) for axis in ('x', 'y', 'z')]
        if timestamp <= previous or received <= 0 or not all(_finite(value) for value in xyz):
            raise ValueError('Invalid IMU sample')
        previous = timestamp
        if size > count - 3:
            samples.append({'device_timestamp_us': timestamp, 'received_at': received / 1e6, 'xyz': xyz})
    if size != count:
        raise ValueError('IMU sample count differs from saved recording')
    return {'count': count, 'latest_samples': samples}


def _alignment_record(folder, value):
    if not isinstance(value, dict):
        return None
    try:
        rgb, depth = (value[key] for key in ('rgb', 'depth'))
        before, after = (value[key] for key in ('pose_before', 'pose_after'))
        audio = value['audio']
        start, end = (audio[key] for key in ('start', 'end'))
        if (not all(_finite(t) for t in (rgb, depth, before, after, start, end))
                or not start <= min(rgb, depth) <= max(rgb, depth) <= end
                or not 0 < end - start < 10 or abs(rgb - depth) > .100001
                or not before <= rgb <= after or after - before > .100001
                or value['alignment'] != 'depth_to_color'
                or value['clock_source'] not in ('sdk_global_timestamp', 'device_timestamp_synced')):
            return None
        validate_pose(value['pose'])
        reference = value['rgb_device_us']
        if type(reference) is not int or reference <= 0:
            return None
        imu = {}
        for key in ('accel', 'gyro'):
            sample = value['imu'][key]
            device_us = sample['device_us']
            if type(device_us) is not int or abs(device_us - reference) > 30000 or not _vector(sample['xyz'], 3):
                return None
            imu[key] = {'device_us': device_us, 'offset_ms': (device_us - reference) / 1000, 'xyz': sample['xyz']}
        envelope = audio['envelope']
        if (not isinstance(envelope, list) or not 1 <= len(envelope) <= 64
                or any(not _finite(v) or not 0 <= v <= 32768 for v in envelope)
                or not _finite(audio['clock_observation_span_ms']) or not 0 <= audio['clock_observation_span_ms'] <= 30):
            return None
        audio_path = folder / 'audio.wav'
        if audio_path.is_symlink():
            return None
        with wave.open(str(audio_path), 'rb') as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                return None
            rate, count = wav.getframerate(), wav.getnframes()
            if (not 8000 <= rate <= 192000 or rate != audio['rate'] or not 0 < count < 10 * rate
                    or count != audio['sample_count'] or abs(count / rate - (end - start)) > .035
                    or len(wav.readframes(count)) != 2 * count):
                return None
        return {'rgb': rgb, 'depth': depth, 'pose_before': before, 'pose_after': after,
                'pose': value['pose'], 'imu': imu, 'alignment': 'depth_to_color',
                'audio': {'start': start, 'end': end, 'rate': rate, 'envelope': envelope,
                          'device': _text(audio['device']), 'clock_observation_span_ms': audio['clock_observation_span_ms']}}
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error, OverflowError):
        return None


def _latest_imu(web, cid=None):
    if web.mock:
        return None
    # IMU takes from the device are shared independently of the selected conversation and RGB-D task.
    root = web.media_archive.root / 'imu'
    try:
        if root.is_symlink():
            return None
        folders = sorted((p for p in root.iterdir() if IMU_RUN.fullmatch(p.name)
                          and p.is_dir() and not p.is_symlink()), key=lambda p: p.name[4:], reverse=True)
    except OSError:
        return None
    for folder in folders:
        try:
            summary = json.loads(_imu_file(folder, 'manifest.json', 16 * 1024))
            if (summary['run_id'] != folder.name or not _text(summary['serial'])
                    or summary['units']['accel'] != 'm/s^2' or summary['units']['gyro'] != 'rad/s'):
                continue
            streams = {key: _imu_stream(folder, key, summary['streams'][key]['samples'])
                       for key in ('accel', 'gyro')}
            received = max(stream['latest_samples'][-1]['received_at'] for stream in streams.values())
            recording = {'camera': _text(summary.get('camera')), 'serial': _text(summary['serial']),
                         'recorded_at': received, **streams}
            if cid and (folder / 'rgb.jpg').is_file() and (folder / 'depth.png').is_file():
                recording['images'] = {key: '/api/acquisition/media?' + urlencode({
                    'conversation_id': cid, 'kind': 'independent_' + key, 'batch_token': folder.name})
                    for key in ('rgb', 'depth')}
                paired = _alignment_record(folder, summary.get('alignment_record'))
                if paired:
                    recording['alignment'] = paired
            return recording
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            continue
    return None


def _geometry(manifest, row):
    def pose_consistency():
        validate_pose(row.get('pose_4x4'))
        expected = camera_pose(row.get('chassis_xyz'), manifest.get('t_camera_to_body'))
        if any(abs(a-b)>1e-4 for left,right in zip(expected,row['pose_4x4']) for a,b in zip(left,right)):
            raise ValueError('保存的相机位姿与底盘位姿及安装外参不一致')
        if row.get('coordinate_frame_id') != manifest.get('coordinate_frame_id'):
            raise ValueError('帧坐标系与批次声明不一致')
    return {'camera_serial':_text(manifest.get('camera_serial')),
        'calibration_profile_id':_text(manifest.get('calibration_profile_id')),
        'alignment':_text(manifest.get('alignment')),
        'effective_intrinsics_k':_intrinsic(manifest.get('effective_intrinsics_k')),
        'aligned_depth_intrinsics_k':_intrinsic(manifest.get('aligned_depth_intrinsics_k')),
        't_camera_to_body':_matrix(manifest.get('t_camera_to_body')),
        'actual_stream_profiles':{key:{field:manifest['actual_stream_profiles'][key].get(field)
            for field in ('width','height','fps','format')} for key in ('color','depth')
            if isinstance((manifest.get('actual_stream_profiles') or {}).get(key),dict)},
        'calibration_declared_verified':manifest.get('calibration_verified') is True,
        'coordinate_frame_declared_verified':manifest.get('coordinate_frame_verified') is True,
        'coordinate_frame_id':_text(manifest.get('coordinate_frame_id')),
        'profile_record_check':_check(lambda:validate_camera_geometry(manifest)),
        'pose_record_check':_check(pose_consistency),
        'alignment_accuracy_verified_by_this_page':False}


def _frame(reader, batch, row, cid, task_id):
    times = {field:row[field] if _finite(row.get(field)) else None for field in TIME_FIELDS}
    result = {'frame_id':row['frame_id'], **times,
        'capture_time_source':_text(row.get('capture_time_source')),
        'pose_time_source':_text(row.get('pose_time_source')),
        'capture_phase':_text(row.get('capture_phase')),
        'camera_pose':_matrix(row.get('pose_4x4')),
        'chassis_xyz':copy.deepcopy(row['chassis_xyz']) if _vector(row.get('chassis_xyz'),3) else None,
        'pose_before_xyz':copy.deepcopy(row['pose_before_xyz']) if _vector(row.get('pose_before_xyz'),3) else None,
        'pose_after_xyz':copy.deepcopy(row['pose_after_xyz']) if _vector(row.get('pose_after_xyz'),3) else None,
        'pose_association_version':2 if row.get('pose_association_version')==2 else None,
        'pose_reference_stream':_text(row.get('pose_reference_stream')),
        'rgb_pose':_pose_evidence(row.get('rgb_pose')), 'depth_pose':_pose_evidence(row.get('depth_pose')),
        'exposure_motion':{k:row['exposure_motion'].get(k) if _finite(row['exposure_motion'].get(k)) else None
            for k in ('translation_m','yaw_rad')} if isinstance(row.get('exposure_motion'),dict) else None,
        'pose_measurements':[{'xyz':copy.deepcopy(m['xyz']),'timestamp':m['timestamp']}
            for m in (row.get('pose_measurements') or [])[:128]
            if isinstance(m,dict) and _vector(m.get('xyz'),3) and _finite(m.get('timestamp'))]
            if isinstance(row.get('pose_measurements'),list) else [],
        'timing_check':_check(lambda:validate_timing(row, contract_version=batch['manifest'].get('contract_version')))}
    result['rgb_depth_delta_ms'] = (abs(times['rgb_timestamp']-times['depth_timestamp'])*1000
        if times['rgb_timestamp'] is not None and times['depth_timestamp'] is not None else None)
    for prefix in ('rgb','depth'):
        result[prefix+'_receipt_delay_ms'] = ((times[prefix+'_received_timestamp']-times[prefix+'_timestamp'])*1000
            if times[prefix+'_received_timestamp'] is not None and times[prefix+'_timestamp'] is not None else None)
    try:
        result['files'] = reader.files(batch, row)
    except ImportError:
        result['files'] = {'status':'unavailable','reason':'图像解码依赖不可用'}
    except (ValueError, OSError, TypeError):
        result['files'] = {'status':'unavailable','reason':'原始 RGB-D 文件缺失、格式不合格或校验失败'}
    if result['files']['status']=='verified':
        for kind in ('rgb','depth','depth_raw'):
            result[kind+'_url'] = '/api/acquisition/media?'+urlencode({
                'conversation_id':cid,'task_id':task_id,'frame_id':row['frame_id'],
                'batch_token':batch['token'],'kind':kind})
    return result


def _find(jobs, task_id):
    if not ID.fullmatch(str(task_id or '')):
        raise ValueError('采集任务 ID 无效')
    matches = [job for job in jobs if job['task_id']==task_id]
    if len(matches)!=1:
        raise FileNotFoundError('任务不属于所选会话或采集记录已删除')
    return matches[0]


def _row(batch, frame_id):
    if isinstance(frame_id,bool) or not re.fullmatch(r'\d{1,10}',str(frame_id)):
        raise ValueError('采集帧 ID 无效')
    matches = [row for row in batch['frames'] if row['frame_id']==int(frame_id)]
    if len(matches)!=1:
        raise FileNotFoundError('该帧不存在于所选封存批次')
    return matches[0]


def snapshot(web, cid, task_id=None, frame_id=None):
    jobs, tasks, reader = _scope(web, cid)
    result = {'schema_version':1, 'read_only':True, 'mode':'mock' if web.mock else 'hardware',
        'live_device_status_queried':False, 'conversation_id':cid, 'batches':[],
        'batches_partial':len(jobs)>MAX_BATCHES, 'selected':None,
        'voice':_voice(web,cid), 'imu':_latest_imu(web,cid),
        'evidence_note':'真实保存记录的只读查看；不采集、不移动、不上传、不更新地图。硬件模式不代表当前设备在线，验证批次和缺失模态不视为验收通过。'}
    available = {}
    for job in jobs[:MAX_BATCHES]:
        entry = {'task_id':job['task_id'], 'instruction':tasks[job['task_id']]['instruction'],
                 'status':_text(job.get('status')), 'sealed':False, 'frame_count':0}
        try:
            batch = reader.batch(job)
            manifest = batch['manifest']
            entry.update(sealed=True, frame_count=len(batch['frames']), capture_mode=batch['mode'],
                         timestamp=batch['frames'][-1]['timestamp'] if batch['frames'] else None)
            available[job['task_id']] = batch
        except (OSError, ValueError, KeyError, TypeError):
            entry['reason'] = '采集尚未封存或封存记录校验未通过'
        result['batches'].append(entry)
    if task_id:
        job = _find(jobs, task_id)
        batch = available.get(task_id) or reader.batch(job)
    else:
        task_id, batch = next(iter(available.items()), (None,None))
    if batch is None:
        return result
    rows = batch['frames'][-MAX_FRAMES:]
    row = _row(batch,frame_id) if frame_id is not None else (rows[-1] if rows else None)
    manifest = batch['manifest']
    selected = {'task_id':task_id, 'turn_id':manifest['turn_id'], 'batch_token':batch['token'],
        'capture_mode':batch['mode'], 'contract_version':manifest.get('contract_version'),
        'frame_count':len(batch['frames']), 'frames_partial':len(batch['frames'])>MAX_FRAMES,
        'frames':[{'frame_id':r['frame_id'],'timestamp':r['timestamp'],
                   'capture_phase':_text(r.get('capture_phase'))} for r in rows],
        'capture_interval_seconds':manifest.get('capture_interval_seconds')
            if _finite(manifest.get('capture_interval_seconds')) else None,
        'frame':_frame(reader,batch,row,cid,task_id) if row else None,
        'geometry':_geometry(manifest,row) if row else None}
    frame, geometry = selected['frame'], selected['geometry']
    if (frame and geometry and frame['timing_check']['status']=='verified'
            and geometry['pose_record_check']['status']=='verified' and frame['depth_pose']
            and frame['depth_pose']['xyz'] and geometry['t_camera_to_body']):
        frame['derived_depth_camera_pose'] = camera_pose(frame['depth_pose']['xyz'],geometry['t_camera_to_body'])
    result['selected'] = selected
    return result


def media(web, cid, task_id, frame_id, batch_token, kind):
    if kind in ('independent_rgb', 'independent_depth'):
        valid_id(cid)
        with web.conversation_store.db() as db:
            web.conversation_store._exists(db, cid)
        if web.mock or not IMU_RUN.fullmatch(batch_token or ''):
            raise FileNotFoundError('独立采集图像不可用')
        root = web.media_archive.root / 'imu'
        folder = root / batch_token
        if root.is_symlink() or folder.is_symlink():
            raise FileNotFoundError('独立采集图像不可用')
        rgb = _imu_file(folder, 'rgb.jpg', MAX_IMU_CSV_BYTES)
        depth = _imu_file(folder, 'depth.png', MAX_IMU_CSV_BYTES)
        decoded = _decode_images(rgb, depth)
        return (rgb, 'image/jpeg') if kind == 'independent_rgb' else (_depth_preview(decoded), 'image/png')
    if kind not in ('rgb','depth','depth_raw'):
        raise ValueError('资源类型无效')
    jobs, _, reader = _scope(web,cid)
    batch = reader.batch(_find(jobs,task_id))
    if not batch_token or batch_token!=batch['token']:
        raise EvidenceChanged('封存批次已变化，请重新读取采集记录')
    return reader.files(batch,_row(batch,frame_id),kind)

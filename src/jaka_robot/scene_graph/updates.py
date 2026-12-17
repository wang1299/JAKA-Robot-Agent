"""Task-scoped RGB-D capture and durable, non-motion map-update outbox."""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import queue
import shlex
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

from jaka_robot.paths import CONFIGS, PROJECT_ROOT
from jaka_robot.perception.stationary import (
    HOLD_SECONDS,
    arrival_evidence,
    stationary_window,
    validate_arrival_stationary,
)
from jaka_robot.perception.timing import validate_timing
from jaka_robot.scene_graph.protocol import (
    HEAD_RGBD_PROFILE,
    atomic_json,
    camera_pose,
    contained,
    digest_file,
    digest_json,
    edit_map_object,
    finite,
    identifier,
    physical_baseline,
    validate_camera_geometry,
    validate_capture,
    validate_scene,
    validate_validation_capture,
)
from jaka_robot.scene_graph.review import validate_decisions, validate_review

LOGGER = logging.getLogger('jaka_vision.map_update')
PENDING = {'queued', 'uploading', 'building', 'awaiting_review', 'review_submitting', 'merging', 'waiting_apply'}


def load_config(path=None):
    root = PROJECT_ROOT
    path = Path(path or os.getenv('JAKA_MAP_UPDATE_CONFIG', root/'map_update_config.json'))
    try:
        config = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if not isinstance(config, dict):
            raise ValueError('configuration must be an object')
    except (OSError, ValueError) as exc:
        config = {'_configuration_error': '地图更新配置不可用：'+str(exc)}
    contract = json.loads((CONFIGS / 'mapping_data_contract.json').read_text(encoding='utf-8'))
    config.setdefault('camera_serial', os.getenv('JAKA_HEAD_CAM_SN', contract['camera']['project_head_camera_serial']).strip())
    config.setdefault('calibration_profile_id', contract['calibration']['profile_id'])
    config.setdefault('effective_intrinsics_k', contract['calibration']['effective_intrinsics_k'])
    config.setdefault('t_camera_to_body', contract['calibration']['t_camera_to_body'])
    config.setdefault('max_capture_bytes', 2*1024**3)
    config.setdefault('validation_capture_only', False)
    return config


def configuration_problem(config):
    if config.get('_configuration_error'):
        return config['_configuration_error']
    if config.get('calibration_verified') is not True:
        return '尚未确认初始相机标定，地图更新未启用'
    if config.get('coordinate_frame_verified') is not True or not config.get('coordinate_frame_id'):
        return '尚未确认与旧地图共用SLAM坐标系，地图更新未启用'
    if not config.get('verified_base_map_sha256') or not config.get('slam_signature'):
        return '缺少已确认的地图基线或SLAM标识，地图更新未启用'
    if not config.get('server', {}).get('host'):
        return '未配置地图更新服务器'
    return None


class SSHMapTransport:
    """Uses the Pi's existing OpenSSH identity and pinned host keys; no passwords."""
    def __init__(self, config):
        self.config = config
        self.process = None
        self.lock = threading.Lock()

    def _argv(self, operation, task_id=None, review_id=None):
        server = self.config['server']
        host, user = server['host'], server.get('user', 'root')
        if any(c.isspace() for c in host+user) or host.startswith('-') or user.startswith('-'):
            raise ValueError('invalid SSH destination')
        remote = [server['python'], server['entrypoint'], operation, '--root', server['queue_root']]
        if operation == 'rollback':
            remote.extend(['--profile', server.get('profile',
                str(PurePosixPath(server['entrypoint']).parent/'map_pipeline.task-updates.json'))])
        if task_id:
            remote.extend(['--task-id', identifier(task_id)])
        if review_id:
            remote.extend(['--review-id', identifier(review_id)])
        return ['ssh', '-T', '-p', str(int(server.get('port', 5017))),
                '-i', server['identity_file'], '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
                '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=8',
                '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                '-o', 'UserKnownHostsFile='+server['known_hosts_file'], user+'@'+host, shlex.join(remote)]

    def _request(self, operation, task_id=None, payload=None):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8') if payload is not None else None
        result = subprocess.run(self._argv(operation, task_id), input=body, capture_output=True, timeout=30)
        if result.returncode:
            raise ConnectionError(result.stderr.decode('utf-8', errors='replace')[-1000:])
        # Result maps are fetched separately, not put into command stdout.
        value = json.loads(result.stdout.decode('utf-8'))
        if value.get('status') == 'failed' and operation in ('inventory', 'rollback'):
            raise ValueError(value.get('error') or '服务器拒绝不合格数据')
        return value

    def upload(self, task_id, directory):
        directory = Path(directory)
        manifest, _ = validate_capture(directory)
        inventory = self._request('inventory', task_id)
        names = ['capture_manifest.json'] + [name for name, digest in manifest['file_sha256'].items()
                  if inventory.get('file_sha256', {}).get(name) != digest]
        # Bounded memory streaming. A retry reuses individually verified remote files.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(self._argv('receive', task_id), stdin=subprocess.PIPE,
                                       stdout=output, stderr=errors)
            with self.lock:
                self.process = process
            try:
                with tarfile.open(fileobj=process.stdin, mode='w|') as archive:
                    for name in names:
                        archive.add(contained(directory, name), arcname=name, recursive=False)
                process.stdin.close()
                process.wait(timeout=60)
                if process.returncode:
                    errors.seek(0)
                    raise ConnectionError(errors.read().decode('utf-8', errors='replace')[-1000:])
                output.seek(0)
                return json.loads(output.read().decode('utf-8'))
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                with self.lock:
                    self.process = None

    def status(self, task_id):
        return self._request('status', task_id)

    def approve(self, task_id, selection):
        return self._request('approve', task_id, selection)

    def rollback(self, payload):
        return self._request('rollback', payload=payload)

    def download_rollback(self, request_id, destination, expected_hash):
        return self.download(request_id, destination, expected_hash, operation='rollback-result')

    def download_review(self, task_id, destination, expected_hash, review_id):
        return self.download(task_id, destination, expected_hash, operation='review', review_id=review_id)

    def download(self, task_id, destination, expected_hash, *, operation='result', review_id=None):
        destination = Path(destination)
        temporary = destination.with_suffix('.download')
        try:
            with temporary.open('wb') as output, tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(self._argv(operation, task_id, review_id), stdout=output, stderr=errors)
                with self.lock:
                    self.process = process
                try:
                    process.wait(timeout=60)
                    if process.returncode:
                        errors.seek(0)
                        raise ConnectionError(errors.read().decode('utf-8', errors='replace')[-1000:])
                finally:
                    if process.poll() is None:
                        process.terminate()
                    with self.lock:
                        self.process = None
            if digest_file(temporary) != expected_hash:
                raise ValueError('downloaded map checksum mismatch')
            validator = validate_review if operation == 'review' else validate_scene
            validator(json.loads(temporary.read_text(encoding='utf-8')))
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()


class TaskRGBDRecorder:
    def __init__(self, directory, task, config, driver, progress, perception=None, *, status_source=None):
        self.directory = Path(directory)
        self.task, self.config, self.driver = copy.deepcopy(task), copy.deepcopy(config), driver
        self.progress = progress
        self.perception = perception
        self.status_source = status_source
        self.queue_peak, self.queue_rejected = 0, 0
        self.stop_event = threading.Event()
        self.count, self.skipped, self.bytes = 0, 0, 0
        self.error = None
        self.thread = None
        self.actual_stream_profiles = None
        self.camera_geometry = None
        self.fatal_error = None
        self.pending = queue.Queue(maxsize=2)
        self.schedule_lock = threading.Lock()
        self.next_sample_at = 0.
        self.last_accepted_timestamp = -math.inf
        self.last_saved_timestamp = -math.inf
        self.sink = self.offer_packet
        self.subscribed = False
        self.interval = self.task['map_update_settings']['interval_seconds']
        self.validation_only = self.config.get('validation_capture_only') is True
        self.arrival_capture = None
        self.timing_contract_version = None
        if self.interval not in (1, 2):
            raise ValueError('建图采样间隔只能为1秒或2秒')

    def start(self):
        (self.directory/'rgb').mkdir(parents=True, exist_ok=True)
        (self.directory/'depth').mkdir(exist_ok=True)
        if callable(getattr(self.driver, 'register_mapping_sink', None)):
            shared_status = {'status_source': self.status_source} if self.status_source is not None else {}
            self.driver.register_mapping_sink(self.sink, self.wants_sample, **shared_status)
            self.subscribed = True
        LOGGER.info('[map-update] task=%s mode=%s snapshot_interval=%ss; one RGB-D/pose group per sample, shared camera',
                    self.task['id'], 'validation_only' if self.validation_only else 'map_update', self.interval)
        self.thread = threading.Thread(target=self._run, daemon=True, name='TaskMapRGBD-'+self.task['id'][:8])
        self.thread.start()

    def _evidence(self, kind, **details):
        from jaka_robot.perception.journal import evidence, perception_scope
        with perception_scope(self.perception, **{key: self.task.get(key) for key in
                              ('conversation_id','turn_id')}, task_id=self.task.get('id')):
            evidence(kind, owner='rgbd', queue_current=self.pending.qsize(),
                     queue_capacity=self.pending.maxsize, queue_peak=self.queue_peak,
                     queue_rejected=self.queue_rejected, frame_count=self.count,
                     skipped_frames=self.skipped, **details)

    def wants_sample(self):
        with self.schedule_lock:
            return (not self.stop_event.is_set() and not self.pending.full()
                    and time.monotonic() >= self.next_sample_at)

    def offer_packet(self, packet):
        """Lightweight subscription callback: never encode/write in the vision thread."""
        with self.schedule_lock:
            now = time.monotonic()
            timestamp = packet.get('timestamp')
            if (self.stop_event.is_set() or now < self.next_sample_at
                    or not finite(timestamp) or timestamp <= self.last_accepted_timestamp):
                return False
            if self.pending.full():
                self.queue_rejected += 1
                self._evidence('queue_deferred', action='保存队列已满，拒绝本次入队，保留原有帧')
                return False
            # SDK buffers may be reused; the recorder must own its image arrays.
            owned = {**packet, 'color': packet['color'].copy(), 'depth': packet['depth'].copy()}
            self.pending.put_nowait(owned)
            self.queue_peak = max(self.queue_peak, self.pending.qsize())
            self._evidence('queue_enqueued')
            self.last_accepted_timestamp = timestamp
            self.next_sample_at = now+self.interval
            return True

    def _sample(self):
        # This method only reads pose/camera. It must never call movement APIs.
        packet = self.driver.try_mapping_sample(self.config)
        if packet is None:
            self.skipped += 1
            return
        self._save_packet(packet)

    def _save_packet(self, packet):
        import cv2
        import numpy as np
        if packet.get('mapping_error'):
            raise ValueError(packet['mapping_error'])
        if self.config['calibration_profile_id'] == HEAD_RGBD_PROFILE:
            validate_timing(packet)
            version = 4 if packet.get('pose_association_version') == 2 else 3
            if self.timing_contract_version is not None and self.timing_contract_version != version:
                self.fatal_error = '同一批次混入不同位姿配对规范，禁止提交'
                raise ValueError(self.fatal_error)
        if packet.get('capture_phase') == 'arrival_stationary':
            validate_arrival_stationary(packet)
        color, depth = packet['color'], packet['depth']
        if color.shape != (800, 1280, 3) or color.dtype != np.uint8 or depth.shape != (800, 1280) or depth.dtype != np.uint16:
            raise ValueError('建图需要1280×800原始配对RGB-D；禁止拉伸或补边凑尺寸')
        if packet.get('camera_serial') != self.config['camera_serial'] or packet.get('depth_unit') != 'millimeter':
            raise ValueError('相机序列号或深度单位与标定不符')
        geometry = {key: copy.deepcopy(packet.get(key)) for key in (
            'camera_serial', 'alignment', 'effective_intrinsics_k',
            'aligned_depth_intrinsics_k', 'actual_stream_profiles')}
        geometry['calibration_profile_id'] = self.config['calibration_profile_id']
        try:
            validate_camera_geometry(geometry)
            if any(abs(a-b) > .01 for row, expected in zip(
                    geometry['effective_intrinsics_k'], self.config['effective_intrinsics_k'])
                    for a,b in zip(row, expected)):
                raise ValueError('实际内参与已确认配置不一致')
            if self.camera_geometry is not None and geometry != self.camera_geometry:
                raise ValueError('同一任务中相机标定或流配置发生变化')
        except ValueError as exc:
            self.fatal_error = '建图标定不一致，禁止提交本批次：'+str(exc)
            raise ValueError(self.fatal_error) from exc
        timestamps = [packet[k] for k in ('timestamp', 'rgb_timestamp', 'depth_timestamp', 'pose_timestamp')]
        if not all(finite(t) for t in timestamps) or max(timestamps)-min(timestamps) > .1:
            raise ValueError('图像和位姿不同步，已跳过本帧')
        if packet['timestamp'] <= self.last_saved_timestamp:
            raise ValueError('重复或倒序采集帧，已跳过')
        valid = (depth > 0) & (depth < 65535)
        if float(valid.mean()) < .05:
            raise ValueError('有效深度不足，已跳过本帧')
        depth = depth.copy()
        depth[~valid] = 0
        ok_rgb, rgb = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ok_depth, png = cv2.imencode('.png', depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok_rgb or not ok_depth:
            raise ValueError('RGB-D编码失败')
        if self.bytes+rgb.nbytes+png.nbytes > self.config['max_capture_bytes']:
            self.fatal_error = '本次建图采集达到容量上限，不自动提交不完整批次'
            raise ValueError(self.fatal_error)
        pose = camera_pose(packet['chassis_xyz'], self.config['t_camera_to_body'])
        stem = f'{self.count:08d}'
        (self.directory/f'rgb/{stem}.jpg').write_bytes(rgb.tobytes())
        (self.directory/f'depth/{stem}.png').write_bytes(png.tobytes())
        self.bytes += rgb.nbytes+png.nbytes
        row = {key: packet[key] for key in ('timestamp', 'rgb_timestamp', 'depth_timestamp', 'pose_timestamp')}
        row.update(frame_id=self.count, rgb_path=f'rgb/{stem}.jpg', depth_path=f'depth/{stem}.png',
                   chassis_xyz=list(packet['chassis_xyz']),
                   pose_4x4=pose,
                   coordinate_frame_id=self.config.get('coordinate_frame_id'),
                   pose_time_source=packet.get('pose_time_source', 'bracketed_queries'))
        row['capture_phase'] = packet.get('capture_phase', 'task_running')
        if packet.get('capture_phase') == 'arrival_stationary':
            row['arrival_stationary_evidence'] = copy.deepcopy(packet['arrival_stationary_evidence'])
        for key in ('pose_bracket_seconds', 'pose_before_timestamp', 'pose_after_timestamp',
                    'pose_before_xyz', 'pose_after_xyz', 'capture_time_source',
                    'rgb_received_timestamp', 'depth_received_timestamp',
                    'rgb_device_timestamp_us', 'depth_device_timestamp_us',
                    'rgb_global_timestamp_us', 'depth_global_timestamp_us',
                    'device_clock_sync_started_at', 'device_clock_sync_finished_at',
                    'device_clock_sync_age_seconds', 'device_clock_sync_generation'):
            if key in packet:
                row[key] = packet[key]
        from jaka_robot.perception.timing import DUAL_EXPOSURE_FIELDS
        for key in DUAL_EXPOSURE_FIELDS:
            if key in packet:
                row[key] = copy.deepcopy(packet[key])
        with (self.directory/'metadata.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        self.actual_stream_profiles = packet.get('actual_stream_profiles')
        self.camera_geometry = geometry
        if self.config['calibration_profile_id'] == HEAD_RGBD_PROFILE:
            self.timing_contract_version = version
        self.last_saved_timestamp = packet['timestamp']
        self.count += 1
        self._evidence('rgbd_saved', phase=packet.get('capture_phase') or 'task', width=1280, height=800)
        self.error = None

    def _run(self):
        from jaka_robot.perception.journal import perception_scope
        with perception_scope(self.perception, **{key: self.task.get(key) for key in
                              ('conversation_id','turn_id')}, task_id=self.task.get('id')):
            self._evidence('rgbd_started', state='capturing')
            self._run_writer()

    def _run_writer(self):
        while not self.stop_event.is_set() or not self.pending.empty():
            try:
                try:
                    packet = self.pending.get(timeout=.1)
                except queue.Empty:
                    if not self.wants_sample():
                        continue
                    # Navigation without a snapshot consumer still needs a sample.
                    # This uses the SAME shared driver/pipeline with a nonblocking lock.
                    packet = self.driver.try_mapping_sample(self.config)
                    if packet is not None:
                        self.offer_packet(packet)
                    continue
                try:
                    self._evidence('queue_dequeued')
                    self._save_packet(packet)
                finally:
                    self.pending.task_done()
            except Exception as exc:
                self.skipped += 1
                self.error = str(exc)
                self._evidence('rgbd_skipped', reason=str(exc), error_type=type(exc).__name__,
                               action='跳过不合格RGB-D，不进入建图；主机器人任务结果不由此改写')
                LOGGER.warning('[map-update] task=%s skipped RGB-D: %s', self.task['id'], exc)
                with self.schedule_lock:
                    self.next_sample_at = max(self.next_sample_at, time.monotonic()+self.interval)
                if self.fatal_error:
                    self.stop_event.set()
            try:
                self.progress(frame_count=self.count, skipped_frames=self.skipped, capture_warning=self.error)
            except Exception:
                LOGGER.exception('[map-update] capture progress notification failed')

    def _stop_writer(self):
        # Drain already-owned packets before the final, single-writer capture.
        # Keep the subscription/pose history alive until the batch is sealed.
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        if self.thread and self.thread.is_alive():
            raise ValueError('建图采集线程未停止，禁止提交仍写入的数据')

    def capture_arrival_stationary(self, *, cancel_check=None, timeout=5):
        """Supplement successful tasks with one fresh stopped-view frame, no motion."""
        self._stop_writer()
        requested = time.time()
        deadline = time.monotonic()+timeout
        self.arrival_capture = {'status': 'waiting', 'requested_at': requested}
        self.progress(arrival_capture=copy.deepcopy(self.arrival_capture))
        reason = '未取得合格的到点停稳RGB-D，保留已有采集数据'
        try:
            if self.fatal_error:
                raise ValueError(self.fatal_error)
            established = None
            while time.monotonic() < deadline:
                if cancel_check and cancel_check():
                    raise ValueError('任务取消，停止到点补拍')
                try:
                    history = self.driver.mapping_pose_snapshot()
                    window = stationary_window(history, not_before=requested, now=time.time())
                    if established is None or window[0][1] > established-HOLD_SECONDS+1e-6:
                        established = window[-1][1]
                    packet = self.driver.try_mapping_sample(self.config)
                    if packet is None:
                        reason = '共享相机忙，未获得到点补拍'
                    else:
                        evidence = arrival_evidence(self.driver.mapping_pose_snapshot(), packet,
                            requested_at=requested, established_at=established, now=time.time())
                        if cancel_check and cancel_check():
                            raise ValueError('任务取消，停止到点补拍')
                        self._save_packet({**packet, 'capture_phase': 'arrival_stationary',
                                           'arrival_stationary_evidence': evidence})
                        self.arrival_capture.update(status='saved', frame_id=self.count-1,
                                                    timestamp=packet['timestamp'])
                        LOGGER.info('[map-update] task=%s saved fresh arrival-stationary frame=%s',
                                    self.task['id'], self.count-1)
                        return True
                except Exception as exc:
                    reason = str(exc)
                    # A new stable tail must be established if the robot moved.
                    try:
                        stationary_window(self.driver.mapping_pose_snapshot(),
                                          not_before=requested, now=time.time())
                    except Exception:
                        established = None
                    if self.fatal_error:
                        break
                time.sleep(.05)
            self.arrival_capture.update(status='skipped', warning=reason)
            self.error = reason
            LOGGER.warning('[map-update] task=%s arrival capture skipped: %s', self.task['id'], reason)
            return False
        except Exception as exc:
            self.arrival_capture.update(status='skipped', warning=str(exc))
            self.error = str(exc)
            return False
        finally:
            self.progress(arrival_capture=copy.deepcopy(self.arrival_capture),
                          frame_count=self.count, capture_warning=self.error)

    def stop(self):
        try:
            self._stop_writer()
        finally:
            if self.subscribed:
                self.driver.unregister_mapping_sink(self.sink)
                self.subscribed = False

    def seal(self, status):
        self.stop()
        if self.validation_only:
            return self._seal_validation(status)
        if status != 'succeeded':
            atomic_json(self.directory/'retained.json', {'task_status': status, 'frame_count': self.count})
            return False
        if self.fatal_error or not self.count:
            raise ValueError(self.fatal_error or self.error or '没有合格的RGB-D数据，未提交地图更新')
        base = json.loads((self.directory/'base_map.json').read_text(encoding='utf-8'))
        manifest = {key: self.config.get(key) for key in (
            'calibration_verified', 'coordinate_frame_verified', 'coordinate_frame_id',
            'camera_serial', 'calibration_profile_id', 'effective_intrinsics_k', 't_camera_to_body')}
        # Calibration belongs to the captured output, never a guessed/default K.
        manifest.update(self.camera_geometry)
        manifest.update(contract_version=(self.timing_contract_version or 3)
                        if self.config['calibration_profile_id'] == HEAD_RGBD_PROFILE else 1,
                        task_id=self.task['id'], task_status=status,
                        conversation_id=self.task['conversation_id'], turn_id=self.task['turn_id'],
                        frame_count=self.count, dimensions_wh=[1280, 800], depth_unit='millimeter',
                        capture_interval_seconds=self.task['map_update_settings']['interval_seconds'],
                        actual_stream_profiles=self.actual_stream_profiles, base_map_sha256=digest_json(base),
                        base_map_revision=self.task['map_update_settings'].get('base_map_revision'),
                        lineage_id=self.config['verified_base_map_sha256'])
        if self.config.get('update_generation') is not None:
            manifest['update_generation'] = self.config['update_generation']
        manifest['arrival_capture'] = copy.deepcopy(self.arrival_capture)
        names = ['metadata.jsonl', 'base_map.json'] + [f'{folder}/{i:08d}.{suffix}'
                for i in range(self.count) for folder, suffix in (('rgb', 'jpg'), ('depth', 'png'))]
        manifest['file_sha256'] = {name: digest_file(self.directory/name) for name in names}
        atomic_json(self.directory/'capture_manifest.json', manifest)
        validate_capture(self.directory)
        # No source marker is ever created for canceled/failed/malformed tasks.
        atomic_json(self.directory/'CAPTURE_COMPLETE.json', {
            'schema_version': 1, 'metadata_sha256': manifest['file_sha256']['metadata.jsonl'],
            'frame_ids': None, 'coordinate_frame_id': manifest['coordinate_frame_id']})
        return True

    def _seal_validation(self, status):
        """Keep unverified moving-task evidence separate from update-ready batches."""
        if self.fatal_error or not self.count:
            raise ValueError(self.fatal_error or self.error or '没有合格的RGB-D验证数据')
        base = json.loads((self.directory/'base_map.json').read_text(encoding='utf-8'))
        manifest = {key: self.config.get(key) for key in (
            'calibration_verified', 'coordinate_frame_verified', 'coordinate_frame_id',
            'camera_serial', 'calibration_profile_id', 'effective_intrinsics_k', 't_camera_to_body')}
        manifest.update(self.camera_geometry)
        manifest.update(contract_version=self.timing_contract_version or 3,
                        capture_mode='validation_only', assessment_status='needs_review',
                        task_id=self.task['id'], task_status=status,
                        conversation_id=self.task['conversation_id'], turn_id=self.task['turn_id'],
                        frame_count=self.count, skipped_frames=self.skipped,
                        dimensions_wh=[1280, 800], depth_unit='millimeter',
                        capture_interval_seconds=self.interval, base_map_sha256=digest_json(base),
                        base_map_revision=self.task['map_update_settings'].get('base_map_revision'),
                        lineage_id=None)
        manifest['arrival_capture'] = copy.deepcopy(self.arrival_capture)
        names = ['metadata.jsonl', 'base_map.json', 'capture_context.json'] + [f'{folder}/{i:08d}.{suffix}'
                for i in range(self.count) for folder, suffix in (('rgb', 'jpg'), ('depth', 'png'))]
        manifest['file_sha256'] = {name: digest_file(self.directory/name) for name in names}
        atomic_json(self.directory/'validation_manifest.json', manifest)
        validate_validation_capture(self.directory)
        atomic_json(self.directory/'VALIDATION_CAPTURE_COMPLETE.json', {
            'capture_mode': 'validation_only', 'assessment_status': 'needs_review',
            'task_status': status, 'frame_count': self.count,
            'metadata_sha256': manifest['file_sha256']['metadata.jsonl']})
        return False


class MapUpdateManager:
    def __init__(self, root, media_root, config, *, baseline, slam_signature, apply_map, notify,
                 transport=None, start_worker=True, can_apply=None, transition_lock=None):
        self.root, self.media_root = Path(root), Path(media_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = copy.deepcopy(config)
        self.baseline, self.slam_signature = baseline, slam_signature
        self.apply_map, self.notify = apply_map, notify
        self.can_apply = can_apply or (lambda: not self.recorders)
        self.transition_lock = transition_lock or threading.RLock()
        self.transport = transport or SSHMapTransport(config)
        self.lock, self.operation_lock = threading.RLock(), threading.RLock()
        self.stop_event, self.wake = threading.Event(), threading.Event()
        self.recorders, self.jobs = {}, {}
        journal = self.root/'ACTIVATING.json'
        if journal.exists():
            try:
                activation = json.loads(journal.read_text(encoding='utf-8'))
                if digest_json(self.baseline()) == activation.get('active_hash'):
                    atomic_json(self.root/'ACTIVE.json', activation)
                    journal.unlink()
            except (OSError, ValueError) as exc:
                self.config['_configuration_error'] = '地图启用日志损坏，已暂停自动更新：'+str(exc)
                LOGGER.exception('[map-update] activation recovery failed')
        for path in self.root.glob('job-*.json'):
            try:
                job = json.loads(path.read_text(encoding='utf-8'))
                identifier(job['task_id'])
                if job.get('status') == 'capturing':
                    job.update(status='retained', error='服务重启中断了任务，数据保留但不自动提交')
                    atomic_json(path, job)
                self.jobs[job['task_id']] = job
            except Exception as exc:
                LOGGER.error('[map-update] invalid retained job %s: %s', path, exc)
        self.thread = None
        if start_worker:
            self.thread = threading.Thread(target=self._run, daemon=True, name='TaskMapUpdateOutbox')
            self.thread.start()

    def readiness(self):
        try:
            result = self._readiness()
        except (OSError, ValueError) as exc:
            result = {'ready': False, 'reason': '地图更新状态需检查，已暂停自动更新：'+str(exc)}
        validation_only = self.config.get('validation_capture_only') is True and not self.config.get('_configuration_error')
        result['validation_capture_only'] = bool(validation_only)
        if validation_only:
            result.update(ready=False, reason='当前仅采集验证数据，不上传、不更新地图；现场标定与坐标系仍需复核')
        return result

    def _readiness(self):
        reason = configuration_problem(self.config)
        pointer = self.root/'ACTIVE.json'
        if not reason and (self.root/'ROLLBACK_PENDING.json').exists():
            reason = '地图变更正在与服务器同步，完成后可继续更新'
        if not reason and pointer.exists() and json.loads(pointer.read_text(encoding='utf-8')).get('paused'):
            reason = '地图已回退，自动更新暂停；重新确认当前地图基线后才能恢复'
        if not reason and self.slam_signature() != self.config['slam_signature']:
            reason = '当前SLAM标识与确认时不同，禁止混合坐标系'
        if not reason:
            raw = self.baseline()
            if pointer.exists():
                active = json.loads(pointer.read_text(encoding='utf-8'))
                if digest_json(raw) != active.get('active_hash'):
                    reason = '当前地图已被外部切换，自动更新暂停以避免覆盖'
            elif digest_json(raw) != self.config['verified_base_map_sha256']:
                reason = '当前地图与已确认基线不一致，自动更新未启用'
        return {'ready': reason is None, 'reason': reason}

    def _generation(self):
        pointer = self.root/'ACTIVE.json'
        return json.loads(pointer.read_text(encoding='utf-8')).get('update_generation') if pointer.exists() else None

    def _active_revision(self):
        pointer = self.root/'ACTIVE.json'
        return json.loads(pointer.read_text(encoding='utf-8')).get('revision') if pointer.exists() else None

    def _change(self, task_id, **values):
        with self.lock:
            job = self.jobs[task_id]
            job.update(values, updated_at=time.time())
            atomic_json(self.root/('job-'+identifier(task_id)+'.json'), job)
            public = self.public(job)
            cid = job['conversation_id']
        try:
            self.notify(task_id, cid, public)
        except Exception:
            # The outbox is authoritative even if the original conversation was
            # deleted or its display record is temporarily locked.
            LOGGER.exception('[map-update] unable to update original task card task=%s', task_id)
        return public

    @staticmethod
    def public(job):
        return {key: copy.deepcopy(job.get(key)) for key in (
            'task_id', 'turn_id', 'status', 'frame_count', 'skipped_frames', 'capture_warning', 'error',
            'revision', 'parent_revision', 'server_status', 'retry_at', 'updated_at', 'capture_mode', 'arrival_capture',
            'comparison', 'review_id', 'review_object_count')}

    def snapshots(self, cid):
        with self.lock:
            return [self.public(job) for job in self.jobs.values() if job.get('conversation_id') == cid]

    def begin(self, task, driver, *, status_source=None):
        settings = task.get('map_update_settings') or {}
        if not settings.get('enabled'):
            return
        aid, cid, turn = (identifier(task[k]) for k in ('id', 'conversation_id', 'turn_id'))
        validation_only = self.config.get('validation_capture_only') is True
        with self.lock:
            if aid in self.jobs:
                raise ValueError('本任务的建图采集已创建，禁止重复启动')
            folder = self.media_root/cid/turn/'map_updates'/aid
            job = {'task_id': aid, 'conversation_id': cid, 'turn_id': turn,
                   'status': 'capturing', 'directory': str(folder), 'created_at': time.time(), 'frame_count': 0,
                   'capture_mode': 'validation_only' if validation_only else 'map_update'}
            job['update_generation'] = self._generation()
            job['rollback_target_revision'] = self._active_revision() or 'baseline'
            self.jobs[aid] = job
        readiness = self.readiness()
        if not readiness['ready'] and not readiness.get('validation_capture_only'):
            self._change(aid, status='blocked', error=readiness['reason'])
            return
        folder.mkdir(parents=True, exist_ok=False)
        base = copy.deepcopy(self.baseline())
        self._change(aid, rollback_target_hash=digest_json(base))
        recorder_config = copy.deepcopy(self.config)
        recorder_config['update_generation'] = job['update_generation']
        if validation_only:
            # Observe the existing frame declaration, without fabricating a verified one.
            recorder_config['coordinate_frame_id'] = base.get('coordinate_frame_id')
            atomic_json(folder/'capture_context.json', {
                'capture_mode': 'validation_only', 'assessment_status': 'needs_review',
                'slam_signature_at_start': self.slam_signature(),
                'configured_coordinate_frame_id': self.config.get('coordinate_frame_id'),
                'declared_coordinate_frame_id': base.get('coordinate_frame_id'),
                'calibration_verified': self.config.get('calibration_verified'),
                'coordinate_frame_verified': self.config.get('coordinate_frame_verified')})
        elif base.get('coordinate_frame_id') not in (None, self.config['coordinate_frame_id']):
            self._change(aid, status='blocked', error='旧地图已声明不同坐标系，拒绝覆盖坐标系名称')
            return
        else:
            base['coordinate_frame_id'] = self.config['coordinate_frame_id']
        atomic_json(folder/'base_map.json', base)
        capture_task = copy.deepcopy(task)
        capture_task['map_update_settings']['base_map_revision'] = (
            None if job['rollback_target_revision'] == 'baseline' else job['rollback_target_revision'])
        recorder = TaskRGBDRecorder(folder, capture_task, recorder_config, driver, lambda **kw: self._change(aid, **kw),
                                     perception=getattr(self, 'perception', None), status_source=status_source)
        self.recorders[aid] = recorder
        self._change(aid, status='capturing')
        recorder.start()

    def finish(self, task_id, task_status, *, capture_arrival=False, cancel_check=None):
        recorder = self.recorders.pop(task_id, None)
        if recorder is None:
            return
        try:
            if capture_arrival and task_status == 'succeeded':
                recorder.capture_arrival_stationary(cancel_check=cancel_check)
            eligible = recorder.seal(task_status)
            # Sealing is not permission to upload. A successful capture stays
            # on the Pi until the owner chooses this specific task/turn.
            status = 'validation_saved' if recorder.validation_only and task_status == 'succeeded' else (
                'awaiting_selection' if eligible else 'retained')
            self._change(task_id, status=status,
                         task_status=task_status, frame_count=recorder.count, error=None,
                         arrival_capture=copy.deepcopy(recorder.arrival_capture), capture_warning=recorder.error)
            recorder._evidence('rgbd_stopped', state=status)
        except Exception as exc:
            LOGGER.exception('[map-update] capture seal failed task=%s', task_id)
            self._change(task_id, status='failed', error=str(exc))
        finally:
            try:
                recorder.stop()
            except Exception:
                LOGGER.exception('[map-update] capture shutdown failed task=%s', task_id)
        self.wake.set()

    def submit(self, task_id, conversation_id, turn_id):
        """Accept an explicit, task-scoped choice; never run/capture a robot task."""
        aid, cid, turn = (identifier(value) for value in (task_id, conversation_id, turn_id))
        with self.operation_lock:
            with self.lock:
                job = copy.deepcopy(self.jobs.get(aid))
            if not job or job.get('conversation_id') != cid or job.get('turn_id') != turn:
                raise ValueError('本轮任务没有可更新的数据，或不属于所选会话和对话轮次')
            if job.get('capture_mode') == 'validation_only' or self.config.get('validation_capture_only') is True:
                raise ValueError('本批为验证采集数据，禁止上传或更新地图')
            if job['status'] in PENDING or job['status'] in ('updated', 'reviewed_no_change'):
                # Retrying a timed-out/double click cannot reset an upload or
                # create another server batch/version.
                return self.public(job)
            if job['status'] != 'awaiting_selection' or job.get('task_status') != 'succeeded':
                raise ValueError('仅成功结束且已封存合格RGB-D数据的任务可以更新地图')
            readiness = self.readiness()
            if not readiness['ready']:
                raise ValueError(readiness['reason'])
            folder = Path(job['directory'])
            try:
                if not (folder/'CAPTURE_COMPLETE.json').is_file():
                    raise ValueError('建图采集尚未封存，不能提交')
                manifest, _ = validate_capture(folder)
                if any(manifest.get(key) != value for key, value in (
                        ('task_id', aid), ('conversation_id', cid), ('turn_id', turn),
                        ('coordinate_frame_id', self.config['coordinate_frame_id']),
                        ('lineage_id', self.config['verified_base_map_sha256']))):
                    raise ValueError('建图数据不属于本轮任务或当前地图基线，拒绝提交')
                if manifest.get('update_generation') != self._generation():
                    raise ValueError('地图已回退，旧分支采集不能合入当前地图；请使用后续任务的数据')
            except (OSError, ValueError) as exc:
                self._change(aid, status='failed', error='建图数据校验失败：'+str(exc))
                raise ValueError('建图数据校验失败，未提交：'+str(exc)) from exc
            result = self._change(aid, status='queued', error=None, retry_at=0,
                                  selected_at=time.time())
            LOGGER.info('[map-update] manually selected task_id=%s conversation_id=%s turn_id=%s', aid, cid, turn)
        self.wake.set()
        return result

    def _owned_job(self, task_id, conversation_id, turn_id):
        aid, cid, turn = (identifier(value) for value in (task_id, conversation_id, turn_id))
        with self.lock:
            job = copy.deepcopy(self.jobs.get(aid))
        if not job or job.get('conversation_id') != cid or job.get('turn_id') != turn:
            raise ValueError('审核数据不属于所选任务、会话和对话轮次')
        return job

    def review(self, task_id, conversation_id, turn_id):
        job = self._owned_job(task_id, conversation_id, turn_id)
        if job['status'] != 'awaiting_review':
            raise ValueError('局部地图尚未完成或已确认，请刷新任务卡')
        path = Path(job['directory'])/'review.json'
        if digest_file(path) != job.get('review_sha256'):
            raise ValueError('局部地图审核文件校验失败')
        return validate_review(json.loads(path.read_text(encoding='utf-8')))

    def review_image(self, task_id, conversation_id, turn_id, frame_id):
        """Serve only an immutable RGB file that appears in this task's review."""
        review = self.review(task_id, conversation_id, turn_id)
        job = self._owned_job(task_id, conversation_id, turn_id)
        evidence = [e for obj in review['objects']+review.get('missing_objects', [])
                    for e in obj['evidence'] if e['frame_id'] == frame_id]
        if not evidence:
            raise ValueError('审核照片不属于本任务')
        path = contained(job['directory'], evidence[0]['rgb_path'])
        manifest = json.loads((Path(job['directory'])/'capture_manifest.json').read_text(encoding='utf-8'))
        if (digest_json(manifest) != review.get('capture_sha256')
                or digest_file(path) != manifest['file_sha256'].get(evidence[0]['rgb_path'])):
            raise ValueError('审核照片校验失败')
        return path

    def confirm_review(self, task_id, conversation_id, turn_id, payload):
        with self.operation_lock:
            job = self._owned_job(task_id, conversation_id, turn_id)
            if job['status'] in ('review_submitting', 'merging', 'waiting_apply', 'updated', 'reviewed_no_change'):
                review = validate_review(json.loads((Path(job['directory'])/'review.json').read_text(encoding='utf-8')))
                if job.get('approval') == validate_decisions(review, payload):
                    return self.public(job)
                raise ValueError('本任务已经确认，不能重复提交不同决定')
            review = self.review(task_id, conversation_id, turn_id)
            selection = validate_decisions(review, payload)
            if job.get('capture_mode') == 'validation_only' or self.config.get('validation_capture_only') is True:
                raise ValueError('验证数据不能通过人工审核绕过标定校验')
            readiness = self.readiness()
            if not readiness['ready']:
                raise ValueError(readiness['reason'])
            base = copy.deepcopy(self.baseline())
            if base.get('coordinate_frame_id') is None:
                base['coordinate_frame_id'] = self.config['coordinate_frame_id']
            pointer = self.root/'ACTIVE.json'
            active = json.loads(pointer.read_text(encoding='utf-8')) if pointer.exists() else {}
            if (digest_json(physical_baseline(base)) != review['base_sha256']
                    or active.get('revision') != review['base_revision']):
                raise ValueError('当前共享地图已变化，请等待刷新后重新审核')
            manifest, _ = validate_capture(job['directory'])
            if manifest.get('update_generation') != self._generation():
                raise ValueError('地图已回退，旧分支审核不能合入当前地图')
            if manifest['task_status'] != 'succeeded' or digest_json(manifest) != review.get('capture_sha256'):
                raise ValueError('仅成功结束的机器人任务可以合并地图')
            result = self._change(job['task_id'], status='review_submitting', approval=selection,
                                  approval_sha256=digest_json(selection), approved_at=time.time(), retry_at=0, error=None)
        self.wake.set()
        return result

    def _accept_review(self, aid, folder, response):
        if response.get('review_sha256') != self.jobs[aid].get('review_sha256'):
            self.transport.download_review(aid, folder/'review.json', response['review_sha256'], response['review_id'])
        review = validate_review(json.loads((folder/'review.json').read_text(encoding='utf-8')))
        manifest, rows = validate_capture(folder)
        if (review['task_id'] != aid or review['conversation_id'] != self.jobs[aid]['conversation_id']
                or review['turn_id'] != self.jobs[aid]['turn_id'] or review['frame_count'] != len(rows)
                or review['coordinate_frame_id'] != self.config['coordinate_frame_id']
                or review['lineage_id'] != self.config['verified_base_map_sha256']
                or review['review_id'] != response.get('review_id')
                or review.get('capture_sha256') != digest_json(manifest)):
            raise ValueError('服务器审核数据不属于本轮任务或当前地图基线')
        if review.get('update_generation') != self._generation():
            raise ValueError('服务器审核数据来自回退前的旧分支')
        evidence = {row['frame_id']: row['rgb_path'] for row in rows}
        if any(evidence.get(e['frame_id']) != e['rgb_path']
               for obj in review['objects']+review.get('missing_objects', []) for e in obj['evidence']):
            raise ValueError('服务器审核照片与本轮采集帧不一致')
        self._change(aid, status='awaiting_review', review_id=review['review_id'],
                     review_sha256=response['review_sha256'], review_object_count=len(review['objects']),
                     approval=None, approval_sha256=None, retry_at=time.time()+5, error=response.get('error'))

    def _validate_approved_result(self, aid, graph):
        job = self.jobs[aid]
        expected = job.get('approval')
        receipt = graph.get('task_map_review') or {}
        if (not expected or receipt.get('task_id') != aid
                or receipt.get('review_id') != expected['review_id']
                or receipt.get('approval_sha256') != digest_json(expected)
                or receipt.get('decisions') != expected['decisions']):
            raise ValueError('地图结果未经本轮人工审核确认，拒绝启用')
        if (graph.get('task_map_branch') or {}).get('update_generation') != self._generation():
            raise ValueError('地图结果来自回退前的旧分支，拒绝启用')

    def _step(self, job):
        aid, folder = job['task_id'], Path(job['directory'])
        if job.get('update_generation') != self._generation():
            self._change(aid, status='retained', error=None, retained_reason='地图已回退，旧分支不自动合入')
            return
        if job.get('capture_mode') == 'validation_only' or (folder/'validation_manifest.json').exists():
            self._change(aid, status='retained', error='验证采集数据不得进入地图更新队列')
            return
        if job.get('retry_at', 0) > time.time():
            return
        try:
            if job['status'] in ('queued', 'uploading'):
                self._change(aid, status='uploading', error=None)
                received = self.transport.upload(aid, folder)
                if received.get('status') == 'failed':
                    raise ValueError(received.get('error') or '服务器拒绝本次数据')
                if received.get('status') == 'retained':
                    self._change(aid, status='retained', error=None)
                    return
                self._change(aid, status='building', retry_at=0)
            if self.jobs[aid]['status'] == 'review_submitting':
                response = self.transport.approve(aid, self.jobs[aid]['approval'])
                if response.get('status') == 'failed':
                    self._change(aid, status='awaiting_review', approval=None, approval_sha256=None,
                                 error=response.get('error') or '审核确认未被接受', retry_at=0)
                    return
                self._change(aid, status='merging', retry_at=0, error=None)
            if self.jobs[aid]['status'] in ('building', 'awaiting_review', 'merging'):
                response = self.transport.status(aid)
                if response['status'] == 'failed':
                    raise ValueError(response.get('error') or '服务器增量建图失败')
                if response['status'] == 'retained':
                    self._change(aid, status='retained', error=None)
                    return
                if (response.get('coordinate_frame_id') != self.config['coordinate_frame_id']
                        or response.get('lineage_id') != self.config['verified_base_map_sha256']
                        or response.get('update_generation') != self._generation()):
                    raise ValueError('服务器返回了不同基线/坐标系的地图，拒绝启用')
                if response['status'] == 'awaiting_review':
                    self._accept_review(aid, folder, response)
                    return
                if response['status'] == 'no_change':
                    if not self.jobs[aid].get('approval') or response.get('approval_sha256') != self.jobs[aid].get('approval_sha256'):
                        raise ValueError('没有本轮人工确认，不接受审核结束回执')
                    self._change(aid, status='reviewed_no_change', error=None, retry_at=0)
                    return
                if response['status'] != 'done':
                    self._change(aid, status='merging' if self.jobs[aid].get('approval') else 'building',
                                 server_status=response['status'], retry_at=time.time()+5, error=response.get('error'))
                    return
                if not self.jobs[aid].get('approval'):
                    raise ValueError('服务器返回未经人工确认的地图，禁止直接更新')
                self.transport.download(aid, folder/'result.json', response['sha256'])
                from jaka_robot.scene_graph.changes import public_comparison
                graph = validate_scene(json.loads((folder/'result.json').read_text(encoding='utf-8')))
                self._validate_approved_result(aid, graph)
                # The immutable, checksum-validated map is authoritative, not an
                # independently supplied status summary from another task.
                comparison = public_comparison(graph.get('task_map_update_report'))
                if comparison and comparison['frame_count'] != validate_capture(folder)[0]['frame_count']:
                    raise ValueError('whole-route result frame count differs from this task capture')
                self._change(aid, status='waiting_apply', revision=response['revision'],
                             parent_revision=response.get('parent_revision'), retry_at=0, error=None,
                             comparison=comparison)
            if self.jobs[aid]['status'] == 'waiting_apply':
                readiness = self.readiness()
                if not readiness['ready']:
                    raise ValueError(readiness['reason'])
                graph = validate_scene(json.loads((folder/'result.json').read_text(encoding='utf-8')))
                self._validate_approved_result(aid, graph)
                if graph.get('map_revision') != self.jobs[aid]['revision']:
                    raise ValueError('地图版本与服务器回执不一致')
                pointer = self.root/'ACTIVE.json'
                current = json.loads(pointer.read_text(encoding='utf-8')) if pointer.exists() else {}
                if current.get('revision') == self.jobs[aid]['revision'] and current.get('active_hash') == digest_json(graph):
                    self._change(aid, status='updated', error=None)
                    return
                if current.get('revision') != self.jobs[aid].get('parent_revision'):
                    # A different task may have been approved first, regardless
                    # of capture time. Wait for its exact parent, not an old
                    # unrelated review, and never skip a revision while busy.
                    with self.lock:
                        parent_pending = any(other['task_id'] != aid
                            and other['status'] in PENDING
                            and (other.get('revision') == self.jobs[aid].get('parent_revision')
                                 or (other['status'] in ('review_submitting', 'merging')
                                     and other.get('approval') and not other.get('revision')))
                            for other in self.jobs.values())
                    if parent_pending:
                        return
                    raise ValueError('地图版本链不连续，禁止跳过尚未启用的版本')
                activated = self.apply_map(graph, self.jobs[aid]['revision'], current)
                if activated is not None:
                    atomic_json(pointer, activated)
                    self._change(aid, status='updated', error=None)
        except (OSError, ConnectionError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            attempts = job.get('attempts', 0)+1
            self._change(aid, error='连接暂不可用，将自动重试：'+str(exc)[-500:], attempts=attempts,
                         retry_at=time.time()+min(300, 5*2**min(attempts, 6)))
        except Exception as exc:
            LOGGER.exception('[map-update] job failed task=%s', aid)
            self._change(aid, status='failed', error=str(exc))

    def tick(self):
        if self.config.get('validation_capture_only') is True:
            return  # Even previously authorized updates wait while diagnostics are enabled.
        with self.operation_lock:
            if (self.root/'ROLLBACK_PENDING.json').exists():
                pending = json.loads((self.root/'ROLLBACK_PENDING.json').read_text(encoding='utf-8'))
                if pending.get('retry_at', 0) > time.time():
                    return
                try:
                    self._complete_rollback()
                except Exception:
                    LOGGER.exception('[map-update] map version synchronization pending; will retry')
                    atomic_json(self.root/'ROLLBACK_PENDING.json', {**pending, 'retry_at': time.time()+15})
                return
            with self.lock:
                jobs = [copy.deepcopy(j) for j in self.jobs.values()
                        if j['status'] in PENDING and j.get('retry_at', 0) <= time.time()]
            # Capture-only jobs never enter these lanes. Human review is not
            # work that blocks a different user's explicit upload. Keep only
            # publication/activation serialized, with exact parent checks above.
            priority = {'waiting_apply': 0, 'review_submitting': 1, 'merging': 2,
                        'queued': 3, 'uploading': 3, 'building': 4, 'awaiting_review': 5}
            jobs.sort(key=lambda j: (priority[j['status']],
                j.get('last_serviced_at', 0),
                j.get('approved_at', j.get('selected_at', j['created_at'])), j['task_id']))
            uploads = serviced = 0
            deadline = time.monotonic()+10
            for job in jobs:
                if self.stop_event.is_set() or serviced >= 8 or time.monotonic() >= deadline:
                    break
                is_upload = job['status'] in ('queued', 'uploading')
                if is_upload and uploads:
                    continue  # Bound upload I/O; keep polling other lanes.
                uploads += int(is_upload)
                serviced += 1
                self._change(job['task_id'], last_serviced_at=time.time())
                self._step(job)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                self.tick()
            except Exception:
                LOGGER.exception('[map-update] outbox iteration failed')
            self.wake.wait(2)
            self.wake.clear()

    def rollback(self, revision, *, source_task_id=None):
        if revision != 'baseline' and (not isinstance(revision, str) or len(revision) != 32
                                       or any(c not in '0123456789abcdef' for c in revision)):
            raise ValueError('地图版本标识无效')
        with self.operation_lock, self.transition_lock:
            if not self.can_apply():
                raise ValueError('机器人忙碌，不能回退地图')
            journal = self.root/'ROLLBACK_PENDING.json'
            if journal.exists():
                pending = json.loads(journal.read_text(encoding='utf-8'))
                if pending['request'].get('target_revision') != revision:
                    raise ValueError('上一项地图变更尚在同步，请稍后再操作')
                return self._complete_rollback()
            problem = configuration_problem(self.config)
            if problem or self.slam_signature() != self.config['slam_signature']:
                raise ValueError(problem or '当前SLAM标识与确认时不同，禁止回退混合坐标系')
            graph = validate_scene(json.loads((self.root/'versions'/(revision+'.json')).read_text(encoding='utf-8')))
            previous = json.loads((self.root/'ACTIVE.json').read_text(encoding='utf-8'))
            if digest_json(self.baseline()) != previous['active_hash']:
                raise ValueError('当前地图已被外部修改，不能回退覆盖')
            if graph.get('coordinate_frame_id') not in (None, self.config['coordinate_frame_id']):
                raise ValueError('回退地图坐标系不一致')
            request = {'request_id': uuid.uuid4().hex, 'target_revision': revision,
                       'target_hash': digest_json(graph), 'current_revision': previous['revision'],
                       'current_hash': previous['active_hash'], 'update_generation': previous.get('update_generation'),
                       'coordinate_frame_id': self.config['coordinate_frame_id'],
                       'lineage_id': self.config['verified_base_map_sha256']}
            atomic_json(journal, {'request': request, 'previous': previous,
                                 'source_task_id': source_task_id})
            if source_task_id:
                self._change(source_task_id, status='rollback_pending', error=None)
            try:
                return self._complete_rollback()
            except (OSError, ConnectionError, subprocess.TimeoutExpired):
                LOGGER.exception('[map-update] rollback will resume when the connection recovers')
                self.wake.set()
                return {'ok': True, 'status': 'syncing', 'automatic_updates_paused': True}

    def object_edit_status(self):
        journal = self.root/'ROLLBACK_PENDING.json'
        try:
            request = json.loads(journal.read_bytes())['request']
        except FileNotFoundError:
            request = None
        if request and request.get('operation') == 'edit_object':
            return {'status': 'syncing', 'request_id': request['request_id']}
        try:
            return json.loads((self.root/'OBJECT_EDIT_LAST.json').read_bytes())
        except FileNotFoundError:
            return None

    @staticmethod
    def _object_edit_hash(graph):
        return digest_json({key: graph.get(key) for key in ('objects', 'doorways', 'relationships',
                           'manual_object_archive', 'scene_graph_version')})

    def edit_object(self, ann_id, action, map_hash):
        with self.operation_lock, self.transition_lock:
            if not self.can_apply():
                raise ValueError('机器人忙碌，请在任务结束后编辑地图')
            readiness = self.readiness()
            if not readiness['ready']:
                raise ValueError(readiness['reason'])
            prior = self.baseline()
            if digest_json(prior) != map_hash:
                raise ValueError('地图已变化，请刷新并重新选择物体')
            check = edit_map_object(prior, ann_id, action)
            request = {'operation': 'edit_object', 'request_id': uuid.uuid4().hex,
                       'ann_id': ann_id, 'action': action, 'current_revision': self._active_revision(),
                       'current_hash': map_hash, 'update_generation': self._generation(),
                       'coordinate_frame_id': self.config['coordinate_frame_id'],
                       'lineage_id': self.config['verified_base_map_sha256']}
            previous = {'revision': request['current_revision'], 'active_hash': map_hash}
            journal = self.root/'ROLLBACK_PENDING.json'
            atomic_json(journal, {'request': request, 'previous': previous,
                                 'result_identity': self._object_edit_hash(check)})
            try:
                return self._complete_rollback()
            except (OSError, ConnectionError, subprocess.TimeoutExpired):
                LOGGER.exception('[map-update] object edit will resume when the connection recovers')
                self.wake.set()
                return {'status': 'syncing', 'request_id': request['request_id']}

    def _complete_object_edit(self, pending, journal):
        request = pending['request']
        rid = request['request_id']
        response = self.transport.rollback(request)
        status = response.get('status')
        if response.get('request_id') != rid:
            raise ValueError('物体编辑回执与请求不一致')
        if status == 'busy':
            atomic_json(journal, {**pending, 'retry_at': time.time() + 5})
            return {'status': 'syncing', 'request_id': rid}
        if status == 'rejected':
            result = {'status': 'rejected', 'request_id': rid, 'error': response.get('error') or '物体编辑未通过校验'}
        else:
            if (status != 'done' or response.get('operation') != 'edit_object'
                    or any(response.get(key) != request[key] for key in ('coordinate_frame_id', 'lineage_id', 'update_generation'))):
                raise ValueError('服务器物体编辑回执校验失败')
            revision = response.get('revision')
            if not isinstance(revision, str) or len(revision) != 32 or any(c not in '0123456789abcdef' for c in revision):
                raise ValueError('物体编辑版本标识无效')
            destination = self.root/('object-edit-'+rid+'.json')
            self.transport.download_rollback(rid, destination, response['sha256'])
            graph = validate_scene(json.loads(destination.read_bytes()))
            if (graph.get('map_revision') != revision or graph.get('coordinate_frame_id') != request['coordinate_frame_id']
                    or self._object_edit_hash(graph) != pending['result_identity']):
                raise ValueError('服务器返回的物体或关联记录与人工确认不一致')
            with self.transition_lock:
                if digest_json(self.baseline()) != digest_json(graph):
                    if not self.can_apply() or self.apply_map(graph, revision, pending['previous']) is None:
                        return {'status': 'syncing', 'request_id': rid}
            result = {'status': 'done', 'request_id': rid, 'revision': revision, 'action': request['action']}
        atomic_json(self.root/'OBJECT_EDIT_LAST.json', result)
        journal.unlink()
        self.wake.set()
        return result

    def rollback_task(self, task_id, conversation_id, turn_id):
        with self.operation_lock:
            job = self._owned_job(task_id, conversation_id, turn_id)
            if job['status'] == 'rolled_back':
                return {'ok': True, 'status': 'done', 'revision': job['rollback_revision'],
                        'automatic_updates_paused': False}
            if job['status'] not in ('updated', 'rollback_pending'):
                raise ValueError('仅已更新的本轮任务可以撤销地图更新')
            revision = job.get('rollback_target_revision')
            folder = Path(job['directory'])
            if revision is None and (folder/'capture_manifest.json').exists():
                # Upgrade legacy task cards using their immutable capture-time
                # snapshot. The merge parent may be a later, unrelated turn.
                manifest, _ = validate_capture(folder)
                revision = manifest.get('base_map_revision') or 'baseline'
                target = validate_scene(json.loads((self.root/'versions'/(revision+'.json')).read_text(encoding='utf-8')))
                declared = copy.deepcopy(target)
                declared.setdefault('coordinate_frame_id', self.config['coordinate_frame_id'])
                if digest_json(declared) != manifest['base_map_sha256']:
                    raise ValueError('本轮对话前的地图快照与历史版本不一致，不能回退')
            revision = revision or job.get('parent_revision') or 'baseline'
            if job.get('rollback_target_hash'):
                if digest_json(json.loads((self.root/'versions'/(revision+'.json')).read_text(encoding='utf-8'))) != job['rollback_target_hash']:
                    raise ValueError('本轮对话前的地图历史快照已变化，不能回退')
            return self.rollback(revision, source_task_id=job['task_id'])

    def _complete_rollback(self):
        """Resume the same cross-host transaction after network loss/restart."""
        journal = self.root/'ROLLBACK_PENDING.json'
        pending = json.loads(journal.read_text(encoding='utf-8'))
        request = pending['request']
        problem = configuration_problem(self.config)
        if problem or self.slam_signature() != self.config['slam_signature']:
            raise ValueError(problem or 'SLAM标识已变化，回退同步暂停')
        if request.get('operation') == 'edit_object':
            return self._complete_object_edit(pending, journal)
        response = self.transport.rollback(request)
        if response.get('status') == 'busy':
            atomic_json(journal, {**pending, 'retry_at': time.time()+5})
            return {'ok': True, 'status': 'syncing', 'automatic_updates_paused': True}
        if (response.get('status') != 'done' or response.get('request_id') != request['request_id']
                or response.get('update_generation') != request['request_id']
                or response.get('rollback_to') != request['target_revision']
                or response.get('coordinate_frame_id') != request['coordinate_frame_id']
                or response.get('lineage_id') != request['lineage_id']):
            raise ValueError('服务器回退回执与当前请求不一致')
        revision = response['revision']
        if not isinstance(revision, str) or len(revision) != 32 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('回退版本标识无效')
        destination = self.root/('rollback-'+request['request_id']+'.json')
        self.transport.download_rollback(request['request_id'], destination, response['sha256'])
        graph = validate_scene(json.loads(destination.read_text(encoding='utf-8')))
        target = json.loads((self.root/'versions'/(request['target_revision']+'.json')).read_text(encoding='utf-8'))
        if (digest_json(target) != request['target_hash'] or graph.get('map_revision') != revision
                or (graph.get('task_map_branch') or {}).get('update_generation') != request['request_id']
                or graph.get('coordinate_frame_id') != request['coordinate_frame_id']
                or any(graph.get(k, {}) != target.get(k, {}) for k in ('objects', 'doorways', 'relationships'))):
            raise ValueError('回退结果没有恢复指定地图的物体、人工名称或导航信息')
        with self.transition_lock:
            if not self.can_apply():
                return {'ok': True, 'status': 'waiting_apply', 'automatic_updates_paused': True}
            current = json.loads((self.root/'ACTIVE.json').read_text(encoding='utf-8'))
            if current.get('revision') == revision and current.get('active_hash') == digest_json(graph):
                if digest_json(self.baseline()) != digest_json(graph):
                    raise ValueError('回退版本已在磁盘启用，但当前运行地图不同，拒绝解除暂停')
                activated = current  # Disk activation committed just before a crash.
            else:
                if digest_json(self.baseline()) != pending['previous']['active_hash']:
                    raise ValueError('回退同步期间当前地图被外部修改，拒绝覆盖')
                activated = self.apply_map(graph, revision, pending['previous'], rollback=True)
                if activated is None:
                    return {'ok': True, 'status': 'waiting_apply', 'automatic_updates_paused': True}
            activated = {**activated, 'paused': False, 'update_generation': request['request_id'],
                         'rollback_to': request['target_revision']}
            atomic_json(self.root/'ACTIVE.json', activated)
            for aid, job in list(self.jobs.items()):
                if aid == pending.get('source_task_id'):
                    self._change(aid, status='rolled_back', error=None, rollback_revision=revision)
                elif job['status'] in PENDING | {'awaiting_selection'}:
                    self._change(aid, status='retained', error=None, retained_reason='地图已回退，旧分支不自动合入')
            journal.unlink()
        self.wake.set()
        return {'ok': True, 'status': 'done', 'revision': revision,
                'rollback_to': request['target_revision'], 'automatic_updates_paused': False}

    def close(self):
        self.stop_event.set()
        self.wake.set()
        for recorder in list(self.recorders.values()):
            recorder.stop_event.set()
        self.transport.close()
        if self.thread:
            self.thread.join(timeout=5)
        for aid in list(self.recorders):
            self.finish(aid, 'interrupted')

"""Bounded exposure/pose association. No SDK, image, motion or inference imports."""
from collections import deque
import math
import threading
import time

MAX_SKEW_SECONDS = .1
MAX_POSE_BRACKET_SECONDS = .100001  # Existing 100ms bound + float/1us precision.
CAPTURE_CLOCK_SOURCES = ('sdk_global_timestamp', 'device_timestamp_synced')
# V4 is a separate contract, not a relabelling of historical v3 captures.
# The measured 10Hz status stream has sub-ms period jitter. Permit only 2ms
# of scheduling jitter; a missing 200ms measurement interval still fails.
DUAL_EXPOSURE_VERSION = 2
MAX_SAMPLE_GAP_SECONDS = .102001
MAX_BRACKET_TRANSLATION_M = .08
MAX_BRACKET_YAW_RAD = math.radians(10)
MAX_LINEAR_SPEED_M_S = .8
MAX_ANGULAR_SPEED_RAD_S = math.radians(100)
# D2C is geometric, not temporal motion compensation. Bound the measured
# motion between exposures before using its output with the RGB-time pose.
MAX_EXPOSURE_TRANSLATION_M = .02
MAX_EXPOSURE_YAW_RAD = math.radians(1)
DUAL_EXPOSURE_FIELDS = ('pose_association_version', 'pose_reference_stream',
                        'rgb_pose', 'depth_pose', 'pose_measurements', 'exposure_motion')


class PosePairingError(ValueError):
    """Actionable timing diagnostics; safe to print through the recorder log."""
    def __init__(self, reason, details):
        self.reason, self.details = reason, dict(details)
        parts = []
        for key, value in self.details.items():
            if finite(value):
                parts.append(f'{key}={value:.6f}')
            elif isinstance(value, str):
                parts.append(f'{key}={value}')
        super().__init__(f'位姿配对失败[{reason}]：'+', '.join(parts))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_pose(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(finite(v) for v in value)


def interpolate_pose(before, after, timestamp):
    a, at, source = before
    b, bt, other_source = after
    if (not valid_pose(a) or not valid_pose(b)
            or source != other_source or source != 'robot_status_ts_interpolation'
            or not all(finite(v) for v in (*a, *b, at, bt, timestamp))
            or not at <= timestamp <= bt or bt-at > MAX_POSE_BRACKET_SECONDS):
        raise ValueError('位姿查询与曝光时间不能可靠对应，已跳过建图帧')
    return _interpolate(before, after, timestamp)


def _interpolate(before, after, timestamp):
    a, at, _ = before
    b, bt, _ = after
    ratio = (timestamp-at)/max(1e-9, bt-at)
    yaw = (b[2]-a[2]+math.pi) % (2*math.pi)-math.pi
    return [a[0]+ratio*(b[0]-a[0]), a[1]+ratio*(b[1]-a[1]),
            (a[2]+ratio*yaw+math.pi) % (2*math.pi)-math.pi]


def _motion(a, b):
    return (math.hypot(b[0]-a[0], b[1]-a[1]),
            abs((b[2]-a[2]+math.pi) % (2*math.pi)-math.pi))


def _bracket(rows, timestamp):
    return (next((r for r in reversed(rows) if r[1] <= timestamp), None),
            next((r for r in rows if r[1] >= timestamp), None))


def _diagnostics(rows, rgb, depth, **extra):
    result = {'rgb_timestamp': rgb, 'depth_timestamp': depth,
              'skew_ms': abs(rgb-depth)*1000 if all(finite(t) for t in (rgb, depth)) else None}
    for prefix, stamp in (('rgb', rgb), ('depth', depth)):
        if not finite(stamp):
            continue
        before, after = _bracket(rows, stamp)
        result[prefix+'_before_timestamp'] = before[1] if before else None
        result[prefix+'_after_timestamp'] = after[1] if after else None
        if before and after:
            result[prefix+'_gap_ms'] = (after[1]-before[1])*1000
    if rows:
        result['history_latest_timestamp'] = rows[-1][1]
    return {**result, **extra}


def associate_exposures(rows, rgb, depth):
    """Pure association, reused by live capture and server evidence validation.

    Each exposure has its own adjacent measured bracket. No receipt timestamps,
    missing-pose fallback, extrapolation, or temporal reprojection is performed.
    """
    rows = list(rows)
    if (not rows or any(not isinstance(r, (list, tuple)) or len(r) != 3
                       or not valid_pose(r[0]) or not finite(r[1])
                       or r[2] != 'robot_status_ts_interpolation' for r in rows)):
        raise PosePairingError('invalid_measurements', {'rgb_timestamp': rgb, 'depth_timestamp': depth})
    details = _diagnostics(rows, rgb, depth)
    if not all(finite(t) for t in (rgb, depth)) or abs(rgb-depth) > MAX_SKEW_SECONDS:
        raise PosePairingError('rgb_depth_skew', details)
    if any(b[1] <= a[1] for a,b in zip(rows, rows[1:])):
        raise PosePairingError('invalid_measurements', details)
    brackets = {}
    for prefix, stamp in (('rgb', rgb), ('depth', depth)):
        before, after = _bracket(rows, stamp)
        if before is None or after is None:
            raise PosePairingError('missing_'+prefix+'_bracket', details)
        brackets[prefix] = (before, after)
    low = min(pair[0][1] for pair in brackets.values())
    high = max(pair[1][1] for pair in brackets.values())
    used = [r for r in rows if low <= r[1] <= high]
    for a,b in zip(used, used[1:]):
        gap = b[1]-a[1]
        distance, yaw = _motion(a[0], b[0])
        segment = {**details, 'segment_before_timestamp': a[1], 'segment_after_timestamp': b[1],
                   'gap_ms': gap*1000, 'translation_mm': distance*1000,
                   'yaw_deg': math.degrees(yaw), 'linear_m_s': distance/gap,
                   'angular_deg_s': math.degrees(yaw/gap)}
        if gap > MAX_SAMPLE_GAP_SECONDS:
            raise PosePairingError('measurement_gap', segment)
        if (distance > MAX_BRACKET_TRANSLATION_M or yaw > MAX_BRACKET_YAW_RAD
                or distance/gap > MAX_LINEAR_SPEED_M_S or yaw/gap > MAX_ANGULAR_SPEED_RAD_S):
            raise PosePairingError('bracket_motion', segment)
    poses = {}
    for prefix, stamp in (('rgb', rgb), ('depth', depth)):
        before, after = brackets[prefix]
        poses[prefix] = {'timestamp': stamp, 'xyz': _interpolate(before, after, stamp),
                         'before_timestamp': before[1], 'after_timestamp': after[1],
                         'before_xyz': list(before[0]), 'after_xyz': list(after[0]),
                         'bracket_seconds': after[1]-before[1]}
    # Sum the path through intermediate measurements: endpoint agreement alone
    # must not hide an out-and-back movement or a yaw reversal.
    first, last = sorted((rgb, depth))
    start_pose = poses['rgb' if rgb <= depth else 'depth']['xyz']
    end_pose = poses['depth' if rgb <= depth else 'rgb']['xyz']
    path = [start_pose]+[r[0] for r in used if first < r[1] < last]+[end_pose]
    translation = sum(_motion(a,b)[0] for a,b in zip(path, path[1:]))
    yaw = sum(_motion(a,b)[1] for a,b in zip(path, path[1:]))
    if translation > MAX_EXPOSURE_TRANSLATION_M or yaw > MAX_EXPOSURE_YAW_RAD:
        raise PosePairingError('exposure_motion', {**details, 'translation_mm': translation*1000,
                                                  'yaw_deg': math.degrees(yaw)})
    color = poses['rgb']
    return {'pose_association_version': DUAL_EXPOSURE_VERSION, 'pose_reference_stream': 'rgb',
            'rgb_pose': color, 'depth_pose': poses['depth'],
            'pose_measurements': [{'xyz': list(pose), 'timestamp': stamp} for pose,stamp,_ in used],
            'exposure_motion': {'translation_m': translation, 'yaw_rad': yaw},
            'chassis_xyz': list(color['xyz']), 'pose_timestamp': rgb,
            'pose_time_source': 'robot_status_ts_interpolation',
            'pose_bracket_seconds': color['bracket_seconds'],
            'pose_before_timestamp': color['before_timestamp'], 'pose_after_timestamp': color['after_timestamp'],
            'pose_before_xyz': color['before_xyz'], 'pose_after_xyz': color['after_xyz']}


class PoseHistory:
    """Short, task-owned history of timestamped *measured* chassis poses.

    Queries independently of USB delivery/decoding. Query start/midpoint times
    never substitute for a missing robot timestamp. Uncertain frames are skipped.
    """
    def __init__(self, provider):
        self.provider = provider
        self.condition = threading.Condition()
        self.rows = deque(maxlen=128)
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None
        self.generation = 0

    def push(self, row):
        pose, stamp, source = row
        if (not valid_pose(pose) or not finite(stamp)
                or source != 'robot_status_ts_interpolation'):
            raise ValueError('建图位姿必须有底盘测量时间戳；查询时间不能冒充测量时间')
        row = (list(pose), stamp, source)
        with self.condition:
            if self.rows and stamp < self.rows[-1][1]:
                self.rows.clear()
                self.generation += 1
            if self.rows and stamp == self.rows[-1][1]:
                if pose != self.rows[-1][0]:
                    self.rows.clear()
                    self.generation += 1
                    self.error = '同一测量时间戳返回不同位姿'
                    self.condition.notify_all()
                    return
                return  # Cached status, not a new measurement.
            self.rows.append(row)
            self.error = None
            self.condition.notify_all()

    def start(self):
        with self.condition:
            if self.thread is not None and self.thread.is_alive():
                if self.stop_event.is_set():
                    raise RuntimeError('上一轮位姿采样线程尚未停止')
                return
            self.stop_event = threading.Event()
            self.rows.clear()
            self.generation += 1
            self.error = None
            self.thread = threading.Thread(target=self._run, daemon=True, name='MappingPoseHistory')
            self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                row = self.provider()  # Only robot_status reads; no movement APIs.
                if not self.stop_event.is_set():
                    self.push(row)
            except Exception as exc:
                with self.condition:
                    self.error = str(exc)
                    self.condition.notify_all()
            self.stop_event.wait(max(.01, .05-(time.monotonic()-started)))

    def associate(self, rgb_time, depth_time, timeout=.25):
        if not all(finite(t) for t in (rgb_time, depth_time)) or abs(rgb_time-depth_time) > MAX_SKEW_SECONDS:
            raise PosePairingError('rgb_depth_skew', _diagnostics([], rgb_time, depth_time))
        low = min(rgb_time, depth_time)
        deadline = time.monotonic()+timeout
        with self.condition:
            generation = self.generation
            while True:
                if self.stop_event.is_set():
                    raise PosePairingError('sampling_stopped', _diagnostics(self.rows, rgb_time, depth_time))
                if generation != self.generation:
                    raise PosePairingError('clock_jump', _diagnostics(self.rows, rgb_time, depth_time))
                pairs = [_bracket(self.rows, stamp) for stamp in (rgb_time, depth_time)]
                if all(before is not None and after is not None for before,after in pairs):
                    return associate_exposures(self.rows, rgb_time, depth_time)
                if self.rows and self.rows[0][1] > low:
                    raise PosePairingError('missing_before_pose', _diagnostics(self.rows, rgb_time, depth_time))
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise PosePairingError('missing_bracket_timeout',
                        _diagnostics(self.rows, rgb_time, depth_time, provider_error=self.error or 'none'))
                self.condition.wait(remaining)

    def stop(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None and self.thread is not threading.current_thread():
            # HTTP+TCP fallback can each take up to 3 seconds. Never abandon it
            # and create a second reader after a task/service ends.
            self.thread.join(timeout=6.5)
            if self.thread.is_alive():
                raise RuntimeError('位姿采样线程未停止')
        with self.condition:
            self.rows.clear()

    def snapshot(self):
        """Copy measured history without issuing an additional robot query."""
        with self.condition:
            return [(list(pose), stamp, source) for pose, stamp, source in self.rows]


def validate_timing(row, *, contract_version=None):
    """Recheck v3 or v4 evidence. Old v3 bounds are intentionally unchanged."""
    version = row.get('pose_association_version')
    dual = type(version) is int and version == DUAL_EXPOSURE_VERSION
    if (version is not None and not dual) or (not dual and any(k in row for k in DUAL_EXPOSURE_FIELDS)):
        raise ValueError('invalid/missing dual exposure association version')
    if contract_version == 4 and not dual:
        raise ValueError('contract-v4 requires dual exposure measurements')
    if contract_version == 3 and dual:
        raise ValueError('dual exposure measurements require contract-v4, not v3')
    if row.get('capture_time_source') not in CAPTURE_CLOCK_SOURCES:
        raise ValueError('missing reliable hardware exposure timestamp source')
    names = ('timestamp', 'rgb_timestamp', 'depth_timestamp', 'pose_timestamp',
             'rgb_received_timestamp', 'depth_received_timestamp',
             'rgb_device_timestamp_us', 'depth_device_timestamp_us',
             'pose_before_timestamp', 'pose_after_timestamp', 'pose_bracket_seconds')
    if not all(finite(row.get(name)) for name in names):
        raise ValueError('capture/pose timestamp evidence is incomplete')
    rgb, depth, stamp = row['rgb_timestamp'], row['depth_timestamp'], row['timestamp']
    if abs(rgb-depth) > MAX_SKEW_SECONDS or abs(stamp-(rgb+depth)/2) > 1e-6:
        raise ValueError('RGB-D exposure skew exceeds 100ms or group timestamp mismatch')
    if abs(row['pose_timestamp']-(rgb if dual else stamp)) > 1e-6:
        raise ValueError('pose timestamp does not correspond to exposure interpolation')
    for prefix in ('rgb', 'depth'):
        delay = row[prefix+'_received_timestamp']-row[prefix+'_timestamp']
        if not -.005 <= delay <= .2:
            raise ValueError('capture clock differs from host clock or frame is stale')
    if row['rgb_device_timestamp_us'] <= 0 or row['depth_device_timestamp_us'] <= 0:
        raise ValueError('missing hardware timestamps')
    if row['capture_time_source'] == 'device_timestamp_synced':
        start, end, age = (row.get(k) for k in ('device_clock_sync_started_at',
                          'device_clock_sync_finished_at', 'device_clock_sync_age_seconds'))
        if (not all(finite(v) for v in (start, end, age))
                or not 0 <= end-start <= MAX_SKEW_SECONDS or not 0 <= age <= 30
                or min(rgb, depth) < end
                or any(abs(row[p+'_timestamp']-row[p+'_device_timestamp_us']/1e6) > 1e-6
                       for p in ('rgb', 'depth'))):
            raise ValueError('device-to-host synchronization evidence invalid/expired')
    else:
        for prefix in ('rgb', 'depth'):
            global_us = row.get(prefix+'_global_timestamp_us')
            if not finite(global_us) or global_us <= 0 or abs(global_us/1e6-row[prefix+'_timestamp']) > 1e-6:
                raise ValueError('invalid global exposure timestamp')
    if dual:
        _validate_dual_exposure(row)
        return
    before = (row.get('pose_before_xyz', []), row['pose_before_timestamp'], row.get('pose_time_source'))
    after = (row.get('pose_after_xyz', []), row['pose_after_timestamp'], row.get('pose_time_source'))
    if (not valid_pose(before[0]) or not valid_pose(after[0])
            or not before[1] <= min(rgb, depth) <= max(rgb, depth) <= after[1]):
        raise ValueError('pose measurements do not bracket both exposures')
    expected = interpolate_pose(before, after, stamp)
    if abs(row['pose_bracket_seconds']-(after[1]-before[1])) > 1e-6:
        raise ValueError('pose bracket evidence mismatch')
    if (not valid_pose(row.get('chassis_xyz'))
            or any(abs(a-b) > 1e-6 for a,b in zip(row['chassis_xyz'], expected))):
        raise ValueError('pose does not match measured interpolation')


def _same_evidence(actual, expected):
    if finite(expected):
        return finite(actual) and abs(actual-expected) <= 1e-6
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_same_evidence(a,b) for a,b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(_same_evidence(actual[k], v) for k,v in expected.items()))
    return actual == expected and type(actual) is type(expected)


def _validate_dual_exposure(row):
    measurements = row.get('pose_measurements')
    if (not isinstance(measurements, list) or not 1 <= len(measurements) <= 128
            or any(not isinstance(m, dict) or set(m) != {'xyz', 'timestamp'} for m in measurements)
            or row.get('pose_time_source') != 'robot_status_ts_interpolation'):
        raise ValueError('dual exposure measured pose evidence is incomplete')
    rows = [(m['xyz'], m['timestamp'], row['pose_time_source']) for m in measurements]
    expected = associate_exposures(rows, row['rgb_timestamp'], row['depth_timestamp'])
    for key, value in expected.items():
        if not _same_evidence(row.get(key), value):
            raise ValueError('dual exposure interpolation/evidence mismatch: '+key)

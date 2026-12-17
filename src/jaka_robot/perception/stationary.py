"""Read-only stationary evidence for a fresh post-task RGB-D exposure."""
import math

from jaka_robot.perception.timing import finite, valid_pose, validate_timing

HOLD_SECONDS = .6
MAX_GAP_SECONDS = .2
MAX_LINEAR_SPEED = .03  # m/s; not a navigation arrival tolerance
MAX_ANGULAR_SPEED = math.radians(3)
MAX_POSITION_DRIFT = .01
MAX_YAW_DRIFT = math.radians(1)


def yaw_difference(a, b):
    return abs((a-b+math.pi) % (2*math.pi)-math.pi)


def _compatible(a, b):
    dt = b[1]-a[1]
    return (0 < dt <= MAX_GAP_SECONDS
            and math.hypot(b[0][0]-a[0][0], b[0][1]-a[0][1])/dt <= MAX_LINEAR_SPEED
            and yaw_difference(b[0][2], a[0][2])/dt <= MAX_ANGULAR_SPEED)


def stationary_window(history, *, not_before, now):
    """Return only a contiguous, fresh stable tail of *measured* pose history.

    Old, repeated, out-of-order or moving measurements cannot establish a hold.
    No queries, extrapolation, sleeps, motion commands or host-time pose fallback.
    """
    tail = []
    for row in history:
        pose, stamp, source = row
        if not valid_pose(pose) or not finite(stamp) or source != 'robot_status_ts_interpolation':
            raise ValueError('停稳校验缺少可靠的底盘测量位姿')
        if stamp < not_before:
            continue
        if tail and (not _compatible(tail[-1], row)
                     or math.hypot(pose[0]-tail[0][0][0], pose[1]-tail[0][0][1]) > MAX_POSITION_DRIFT
                     or yaw_difference(pose[2], tail[0][0][2]) > MAX_YAW_DRIFT):
            tail = []
        tail.append((list(pose), stamp, source))
    if (len(tail) < 4 or tail[-1][1]-tail[0][1] < HOLD_SECONDS
            or not -.005 <= now-tail[-1][1] <= MAX_GAP_SECONDS):
        raise ValueError('尚未取得连续0.6秒的新鲜停稳位姿')
    return tail


def arrival_evidence(history, packet, *, requested_at, established_at, now):
    validate_timing(packet)
    if min(packet['rgb_timestamp'], packet['depth_timestamp']) <= established_at:
        raise ValueError('到点补拍必须是确认停稳之后的新曝光，不能使用缓存照片')
    window = stationary_window(history, not_before=requested_at, now=now)
    if (window[0][1] > established_at-HOLD_SECONDS+1e-6
            or window[-1][1] < _last_pose_timestamp(packet)):
        raise ValueError('停稳位姿记录未连续覆盖补拍曝光')
    evidence = {'requested_at': requested_at, 'established_at': established_at,
                'measurements': [{'xyz': pose, 'timestamp': stamp} for pose, stamp, _ in window]}
    validate_arrival_stationary({**packet, 'arrival_stationary_evidence': evidence})
    return evidence


def validate_arrival_stationary(row):
    """Recheck stored proof offline; never trust a phase label by itself."""
    validate_timing(row)
    evidence = row.get('arrival_stationary_evidence')
    if not isinstance(evidence, dict):
        raise ValueError('到点停稳帧缺少测量证据')
    requested, established = evidence.get('requested_at'), evidence.get('established_at')
    if not finite(requested) or not finite(established) or established-requested < HOLD_SECONDS:
        raise ValueError('到点停稳时长不足')
    measurements = evidence.get('measurements')
    if not isinstance(measurements, list) or len(measurements) < 4:
        raise ValueError('到点停稳测量记录不完整')
    rows = [(m.get('xyz'), m.get('timestamp'), 'robot_status_ts_interpolation') for m in measurements]
    window = stationary_window(rows, not_before=requested, now=rows[-1][1])
    if len(window) != len(rows):
        raise ValueError('到点停稳证据中存在移动、转动或时间跳变')
    if (window[0][1] > established-HOLD_SECONDS+1e-6
            or window[-1][1] < _last_pose_timestamp(row)
            or min(row['rgb_timestamp'], row['depth_timestamp']) <= established):
        raise ValueError('到点停稳记录未覆盖确认后的新曝光')
    if row.get('pose_association_version') == 2:
        required = [(m['xyz'], m['timestamp']) for m in row['pose_measurements']]
    else:
        required = [(row['pose_'+prefix+'_xyz'], row['pose_'+prefix+'_timestamp'])
                    for prefix in ('before', 'after')]
    for expected_pose, expected_stamp in required:
        if not any(stamp == expected_stamp and pose == expected_pose for pose, stamp, _ in window):
            raise ValueError('补拍插值位姿不属于停稳测量记录')


def _last_pose_timestamp(row):
    if row.get('pose_association_version') == 2:
        return max(row['rgb_pose']['after_timestamp'], row['depth_pose']['after_timestamp'])
    return row['pose_after_timestamp']

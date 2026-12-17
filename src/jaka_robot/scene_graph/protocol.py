"""Shared, non-hardware validation for immutable task map-update batches."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import uuid
from jaka_robot.perception.timing import validate_timing


PROTECTED_FIELDS = (
    'semantic_name', 'display_name_zh', 'category_zh', 'room_id', 'room_name',
    'room_type', 'navigation_mode', 'navigation_ann_id', 'nav_xy', 'marker',
    'source_portal_id', 'manual_annotations', 'aliases', 'semantic_name_source',
)

INITIAL_K = [[629.6171522295418, 0., 629.5370542167402],
             [0., 631.457463952362, 413.2626513280509], [0., 0., 1.]]
INITIAL_EXTRINSIC = [
    [-.0032137179781592806, -.1204011518717375, .9927201189885877, 0.],
    [-.9999935752824792, .00196328844753335, -.00299914858522554, 0.],
    [-.0015878949969485023, -.9927233794599735, -.12040668778372776, 1.464131],
    [0., 0., 0., 1.]]

# Keep the original map calibration for old batches. New native D2C frames
# have a separate identity: sharing a SLAM frame does not require identical K.
HEAD_RGBD_PROFILE = 'head-dg-native-1280x800-10-d2c-v1'
HEAD_D2C_K = [[607.1414184570312, 0., 638.2969970703125],
             [0., 606.8314208984375, 392.0091552734375], [0., 0., 1.]]
CAPTURE_CALIBRATIONS = {
    'initial-jaka-step-1280x800': {'k': INITIAL_K, 'fps': 30},
    HEAD_RGBD_PROFILE: {'k': HEAD_D2C_K, 'fps': 10},
}


def validate_intrinsics(k):
    if (not isinstance(k, list) or len(k) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in k)
            or any(not finite(v) for row in k for v in row)
            or k[0][0] <= 0 or k[1][1] <= 0
            or k[2] != [0., 0., 1.] or k[0][1] != 0 or k[1][0] != 0
            or not 0 <= k[0][2] < 1280 or not 0 <= k[1][2] < 800):
        raise ValueError('invalid effective camera intrinsics')
    return k


def validate_camera_geometry(data):
    """Validate a known camera/profile, not just self-asserted calibration flags."""
    profile = CAPTURE_CALIBRATIONS.get(data.get('calibration_profile_id'))
    serial = os.getenv("JAKA_HEAD_CAM_SN", "").strip()
    if not serial or profile is None or data.get('camera_serial') != serial:
        raise ValueError('camera identity/calibration profile mismatch')
    k = validate_intrinsics(data.get('effective_intrinsics_k'))
    if any(abs(a-b) > .01 for row, expected in zip(k, profile['k']) for a,b in zip(row,expected)):
        raise ValueError('intrinsics do not match the verified capture profile')
    profiles = data.get('actual_stream_profiles')
    if (not isinstance(profiles, dict) or any(not isinstance(profiles.get(key), dict)
        or [profiles[key].get('width'), profiles[key].get('height'), profiles[key].get('fps')]
            != [1280, 800, profile['fps']]
        or profiles[key].get('format') != ('MJPG' if key == 'color' else 'Y16')
        for key in ('color', 'depth'))):
        raise ValueError('actual native stream profiles differ from capture calibration')
    if data.get('calibration_profile_id') == HEAD_RGBD_PROFILE:
        depth_k = validate_intrinsics(data.get('aligned_depth_intrinsics_k'))
        if data.get('alignment') != 'depth_to_color' or any(
                abs(a-b) > 1e-4 for row,other in zip(k,depth_k) for a,b in zip(row,other)):
            raise ValueError('depth-to-color alignment/intrinsics are inconsistent')
    return profile


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,128}', value):
        raise ValueError('invalid task/conversation identifier')
    return value


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != 'nt':
            descriptor = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def contained(root, name):
    if not isinstance(name, str) or '\\' in name or Path(name).is_absolute():
        raise ValueError('batch paths must be relative POSIX paths')
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()) or path == Path(root).resolve():
        raise ValueError('path escapes batch directory')
    return path


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_pose(pose):
    if (not isinstance(pose, list) or len(pose) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in pose)
            or any(not finite(v) for row in pose for v in row)):
        raise ValueError('pose_4x4 must be a finite 4x4 matrix')
    if any(abs(a-b) > 1e-5 for a, b in zip(pose[3], [0, 0, 0, 1])):
        raise ValueError('invalid homogeneous pose bottom row')
    r = [row[:3] for row in pose[:3]]
    for i in range(3):
        for j in range(3):
            if abs(sum(r[i][k]*r[j][k] for k in range(3)) - (1 if i == j else 0)) > .01:
                raise ValueError('pose rotation is not orthonormal')
    determinant = (r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])
                   - r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])
                   + r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]))
    if abs(determinant-1) > .01:
        raise ValueError('pose rotation must be right handed')


def camera_pose(chassis, extrinsic):
    validate_pose(extrinsic)
    if len(chassis) != 3 or not all(finite(v) for v in chassis):
        raise ValueError('chassis pose must be [x_m,y_m,yaw_rad]')
    x, y, yaw = chassis
    c, s = math.cos(yaw), math.sin(yaw)
    body = [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]
    result = [[sum(body[i][k]*extrinsic[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    # Exactly the float32 wire semantics used by batch_replay.py.
    values = struct.unpack('<16f', struct.pack('<16f', *(v for row in result for v in row)))
    return [list(values[i:i+4]) for i in range(0, 16, 4)]


def is_navigation_waypoint(obj):
    return (isinstance(obj, dict) and not obj.get('geometry')
            and str(obj.get('category', '')).casefold() in ('pickup point', 'dropoff point')
            and obj.get('type') == 'navigation waypoint')


def refresh_stats(graph):
    stats = graph.setdefault('stats', {})
    objects = graph['objects']
    stats['num_objects'] = len(objects)
    for kind in ('functional', 'positional'):
        stats['num_'+kind+'_relationships'] = len(graph.get('relationships', {}).get(kind, []))
    stats['num_doorways'] = len(graph.get('doorways', {}))
    if 'semantic_status' in stats:
        states = ('complete', 'pending', 'retrying', 'failed', 'missing')
        stats['semantic_status'] = {s: sum(o.get('semantic_status', 'missing') == s
                                         for o in objects.values()) for s in states}
        graph['semantic_complete'] = stats['semantic_status']['complete'] == len(objects)


def can_remove_map_object(graph, obj):
    """Only ordinary objects can be removed through the object inspector."""
    if (not isinstance(obj, dict) or obj.get('lifecycle', 'active') != 'active'
            or type(obj.get('ann_id')) is not int or not isinstance(obj.get('geometry'), dict)
            or is_navigation_waypoint(obj) or obj.get('portal_id') or obj.get('door_role')):
        return False
    doorways = graph.get('doorways', {})
    if not isinstance(doorways, dict):
        return False
    aid = obj.get('ann_id')
    return not any(str(aid) in {str(member) for member in [portal.get('anchor_ann_id'),
                   *(portal.get('member_ids') or [])]} for portal in doorways.values() if isinstance(portal, dict))


def edit_map_object(graph, ann_id, action):
    """Apply a confirmed single-object edit and keep its record for restoration."""
    if type(ann_id) is not int or ann_id < 0 or action not in ('remove', 'restore'):
        raise ValueError('物体操作无效')
    result = copy.deepcopy(validate_scene(graph))
    objects = result['objects']
    key = str(ann_id)
    archive = result.setdefault('manual_object_archive', {'objects': {}, 'relationships': {}})
    removed = archive['objects']
    links = result.setdefault('relationships', {})
    detached = archive['relationships']

    def endpoints(relation):
        return {str(obj['ann_id']) for field in ('head_obj', 'tail_obj')
                if (obj := relation.get(field)) and 'ann_id' in obj}

    if action == 'remove':
        if key in removed or not can_remove_map_object(result, objects.get(key)):
            raise ValueError('该物体已移除，或属于导航结构，不能在这里移除')
        result['next_object_id'] = max(int(result.get('next_object_id', 1)), max(map(int, objects)) + 1)
        removed[key] = objects.pop(key)
        for kind, relations in links.items():
            keep = []
            for relation in relations:
                if key in endpoints(relation):
                    detached.setdefault(kind, []).append(relation)
                else:
                    keep.append(relation)
            links[kind] = keep
    else:
        if key not in removed or key in objects:
            raise ValueError('找不到可恢复的物体记录')
        objects[key] = removed.pop(key)
        for kind, relations in detached.items():
            current, still_detached = links.setdefault(kind, []), []
            for relation in relations:
                if endpoints(relation) <= objects.keys():
                    if relation not in current:
                        current.append(relation)
                else:
                    still_detached.append(relation)
            detached[kind] = still_detached
    if not any(not is_navigation_waypoint(obj) for obj in objects.values()):
        raise ValueError('地图需要至少保留一个建图物体')
    if type(result.get('scene_graph_version')) is int:
        result['scene_graph_version'] += 1
    refresh_stats(result)
    return validate_scene(result)


def physical_baseline(raw):
    """Keep virtual waypoints outside BoxFusion; reserve their integer IDs."""
    validate_scene(raw)
    result = copy.deepcopy(raw)
    removed = {aid for aid, obj in result['objects'].items() if is_navigation_waypoint(obj)}
    for aid in removed:
        del result['objects'][aid]
    for kind, relations in result.get('relationships', {}).items():
        result['relationships'][kind] = [r for r in relations
            if not any(str((r.get(k) or {}).get('ann_id')) in removed for k in ('head_obj', 'tail_obj'))]
    # incremental_map.merge_incremental honors next_object_id; no fake boxes needed.
    result['next_object_id'] = max(int(result.get('next_object_id', 1)),
                                  max(map(int, raw['objects']))+1)
    refresh_stats(result)
    return result


def delivery_map(physical, original):
    result = copy.deepcopy(physical)
    for aid, obj in original['objects'].items():
        if is_navigation_waypoint(obj):
            if aid in result['objects']:
                raise ValueError('new physical object collided with a reserved waypoint ID')
            result['objects'][aid] = copy.deepcopy(obj)
    virtual_ids = {aid for aid, obj in original['objects'].items() if is_navigation_waypoint(obj)}
    for kind, relations in original.get('relationships', {}).items():
        for relation in relations:
            if any(str((relation.get(k) or {}).get('ann_id')) in virtual_ids for k in ('head_obj', 'tail_obj')):
                result.setdefault('relationships', {}).setdefault(kind, []).append(copy.deepcopy(relation))
    refresh_stats(result)
    return validate_scene(result)


def validate_scene(value):
    objects = value.get('objects') if isinstance(value, dict) else None
    if not isinstance(objects, dict) or not objects:
        raise ValueError('map must have a nonempty object dictionary')
    seen = set()
    for key, obj in objects.items():
        aid = obj.get('ann_id') if isinstance(obj, dict) else None
        if type(aid) is not int or aid < 0 or str(aid) != key or aid in seen:
            raise ValueError('invalid/duplicate map object ID')
        seen.add(aid)
        if is_navigation_waypoint(obj):
            xy = obj.get('floor_xy')
            if not isinstance(xy, list) or len(xy) != 2 or not all(finite(v) for v in xy):
                raise ValueError('invalid manual waypoint coordinates: '+key)
            continue
        geometry = obj.get('geometry') or {}
        center, half = geometry.get('center_world'), geometry.get('aabb_half_sizes_world')
        if (not isinstance(center, list) or len(center) != 3 or not all(finite(v) for v in center)
                or not isinstance(half, list) or len(half) != 3
                or not all(finite(v) and v > 0 for v in half)):
            raise ValueError('invalid object geometry: ' + key)
    # Reject NaN anywhere, including sensor evidence not used by the navigator.
    digest_json(value)
    return value


def preserve_annotations(base, updated, *, verified_archived=()):
    """Geometry may change; explicit names and navigation affordances must not."""
    result = copy.deepcopy(updated)
    olds, news = base.get('objects', {}), result.get('objects', {})
    retired = {str(aid) for aid in verified_archived}
    if not retired <= set(olds) or retired & set(news):
        raise ValueError('invalid verified archival identities')
    for aid, old in olds.items():
        if aid in retired:
            # Only the evidence-checked server publication adapter may supply
            # this exception. Absence from a partial graph alone is not enough.
            continue
        if aid not in news:
            # Partial captures are never authority to remove an old object.
            news[aid] = copy.deepcopy(old)
        for key in PROTECTED_FIELDS:
            if key in old:
                news[aid][key] = copy.deepcopy(old[key])
    # These are manually configured approach targets, not newly verified passages.
    for key in ('doorways', 'waypoints', 'manual_annotations'):
        if key in base:
            if isinstance(base[key], dict):
                result.setdefault(key, {}).update(copy.deepcopy(base[key]))
            else:
                result[key] = copy.deepcopy(base[key])
    refresh_stats(result)
    return result


def validate_capture(root, *, check_images=True):
    root = Path(root)
    if (root/'validation_manifest.json').exists():
        raise ValueError('validation-only captures cannot be submitted for map updates')
    manifest = json.loads((root/'capture_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('capture_mode') == 'validation_only':
        raise ValueError('validation-only captures cannot be submitted for map updates')
    return _validate_capture_files(root, manifest, check_images=check_images)


def validate_validation_capture(root, *, check_images=True):
    """Validate sensor evidence, NOT camera installation or map-frame agreement."""
    root = Path(root)
    if any((root/name).exists() for name in ('capture_manifest.json', 'CAPTURE_COMPLETE.json', 'READY')):
        raise ValueError('validation-only data must not carry map submission markers')
    manifest = json.loads((root/'validation_manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('capture_mode') != 'validation_only'
            or manifest.get('contract_version') not in (3, 4)
            or manifest.get('calibration_profile_id') != HEAD_RGBD_PROFILE
            or manifest.get('assessment_status') != 'needs_review'):
        raise ValueError('invalid validation-only capture manifest')
    context = json.loads((root/'capture_context.json').read_text(encoding='utf-8'))
    if (context.get('capture_mode') != 'validation_only' or context.get('assessment_status') != 'needs_review'
            or context.get('declared_coordinate_frame_id') != manifest.get('coordinate_frame_id')):
        raise ValueError('invalid validation capture context')
    return _validate_capture_files(root, manifest, check_images=check_images, validation_only=True)


def _validate_capture_files(root, manifest, *, check_images, validation_only=False):
    if manifest.get('contract_version') not in (1, 2, 3, 4) or (not validation_only and manifest.get('task_status') != 'succeeded'):
        raise ValueError('only successful contract-v1/v2/v3/v4 captures may be submitted')
    if manifest.get('contract_version') == 1 and manifest.get('calibration_profile_id') != 'initial-jaka-step-1280x800':
        raise ValueError('native D2C captures require contract-v2 alignment metadata')
    if manifest.get('contract_version') == 4 and manifest.get('calibration_profile_id') != HEAD_RGBD_PROFILE:
        raise ValueError('contract-v4 requires the native head D2C calibration profile')
    for name in ('task_id', 'conversation_id', 'turn_id'):
        identifier(manifest.get(name))
    frame = manifest.get('coordinate_frame_id')
    if not validation_only and (not isinstance(frame, str) or not frame.strip()):
        raise ValueError('shared SLAM coordinate frame is missing')
    if not validation_only and (manifest.get('calibration_verified') is not True or manifest.get('coordinate_frame_verified') is not True):
        raise ValueError('camera calibration and shared SLAM frame have not been verified')
    if manifest.get('depth_unit') != 'millimeter' or manifest.get('dimensions_wh') != [1280, 800]:
        raise ValueError('expected 1280x800 RGB-D with millimeter depth')
    validate_pose(manifest.get('t_camera_to_body'))
    if any(abs(a-b) > 1e-6 for row, expected in zip(manifest['t_camera_to_body'], INITIAL_EXTRINSIC)
           for a, b in zip(row, expected)):
        raise ValueError('camera extrinsics do not match the initial map calibration')
    validate_camera_geometry(manifest)
    if not validation_only and not re.fullmatch(r'[0-9a-f]{64}', str(manifest.get('lineage_id', ''))):
        raise ValueError('invalid verified baseline hash')
    if manifest.get('update_generation') is not None and not re.fullmatch(r'[0-9a-f]{32}', str(manifest['update_generation'])):
        raise ValueError('invalid map update generation')
    hashes = manifest.get('file_sha256')
    if not isinstance(hashes, dict):
        raise ValueError('capture hash inventory is missing')
    rows = []
    with (root/'metadata.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    if not rows or manifest.get('frame_count') != len(rows):
        raise ValueError('empty capture or frame count mismatch')
    required_paths = {'metadata.jsonl', 'base_map.json'}
    if validation_only:
        required_paths.add('capture_context.json')
    previous_id, previous_time = -1, -math.inf
    for row in rows:
        aid, timestamp = row.get('frame_id'), row.get('timestamp')
        if type(aid) is not int or aid <= previous_id or not finite(timestamp) or timestamp <= previous_time:
            raise ValueError('frame IDs and acquisition timestamps must strictly increase')
        previous_id, previous_time = aid, timestamp
        if row.get('coordinate_frame_id') != frame:
            raise ValueError('frame coordinate mismatch')
        validate_pose(row.get('pose_4x4'))
        expected_pose = camera_pose(row.get('chassis_xyz', []), manifest['t_camera_to_body'])
        if any(abs(a-b) > .0001 for r, e in zip(row['pose_4x4'], expected_pose) for a, b in zip(r, e)):
            raise ValueError('camera pose does not correspond to chassis pose/extrinsics')
        timestamps = [row.get(k) for k in ('rgb_timestamp', 'depth_timestamp', 'pose_timestamp')]
        if not all(finite(t) for t in timestamps) or max(abs(t-timestamp) for t in timestamps) > .1:
            raise ValueError('RGB/depth/pose acquisition skew exceeds 100ms')
        if 'pose_association_version' in row and manifest['contract_version'] != 4:
            raise ValueError('dual exposure measurements require contract-v4')
        if manifest.get('contract_version') in (3, 4):
            validate_timing(row, contract_version=manifest['contract_version'])
        if row.get('capture_phase') == 'arrival_stationary':
            from jaka_robot.perception.stationary import validate_arrival_stationary
            validate_arrival_stationary(row)
        for field, suffix in (('rgb_path', '.jpg'), ('depth_path', '.png')):
            name = row.get(field)
            path = contained(root, name)
            if path.suffix != suffix or name in required_paths:
                raise ValueError('invalid/duplicate image path')
            required_paths.add(name)
            if check_images:
                from PIL import Image
                with Image.open(path) as image:
                    image.load()
                    if image.size != (1280, 800):
                        raise ValueError('image dimensions differ from calibration')
                    if field == 'rgb_path' and (image.format != 'JPEG' or image.mode != 'RGB'):
                        raise ValueError('RGB must be a three-channel JPEG')
                    if field == 'depth_path':
                        with path.open('rb') as depth_stream:
                            header = depth_stream.read(26)
                        if (image.format != 'PNG' or len(header) != 26 or header[24:26] != bytes([16, 0])
                                or image.getextrema() == (0, 0) or image.getextrema() == (65535, 65535)):
                            raise ValueError('depth must be a valid single-channel 16-bit PNG')
    arrival = manifest.get('arrival_capture')
    stopped = [row for row in rows if row.get('capture_phase') == 'arrival_stationary']
    if arrival and arrival.get('status') == 'saved':
        if (len(stopped) != 1 or arrival.get('frame_id') != stopped[0]['frame_id']
                or arrival.get('timestamp') != stopped[0]['timestamp']):
            raise ValueError('arrival capture summary does not match measured stationary frame')
    elif stopped or (arrival and arrival.get('status') not in ('skipped',)):
        raise ValueError('sealed arrival capture must be saved with evidence or explicitly skipped')
    if set(hashes) != required_paths:
        raise ValueError('unexpected/missing capture files')
    for name, expected in hashes.items():
        if digest_file(contained(root, name)) != expected:
            raise ValueError('capture checksum mismatch: ' + name)
    base = validate_scene(json.loads((root/'base_map.json').read_text(encoding='utf-8')))
    if base.get('coordinate_frame_id') != frame or digest_json(base) != manifest.get('base_map_sha256'):
        raise ValueError('base map coordinate/hash mismatch')
    return manifest, rows

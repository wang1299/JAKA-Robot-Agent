"""Import original observations for read-only image edges, outside upload queues.

Missing exposure/calibration records remain missing. A historical association
requires exact source timestamp, RGB pixel hash, camera pose, image dimensions,
and a sensor binding to the original map's global object ID.
"""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil

from jaka_robot.scene_graph.evidence import (
    ID, _decode_images, _finite, _json_bytes, _matrix, _sensor_key, _sensor_records,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def binding(object_id, sensor):
    value = {'object_id': int(object_id), 'sensor': _sensor_key(sensor),
             'intrinsic': sensor.get('intrinsic'), 'depth_units': sensor.get('depth_units')}
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def objects(raw):
    values = raw.get('objects') or {}
    values = values.values() if isinstance(values, dict) else values
    found = {}
    for obj in values:
        if not isinstance(obj, dict) or obj.get('lifecycle', 'active') != 'active':
            continue
        aid = obj.get('ann_id')
        if isinstance(aid, bool) or not re.fullmatch(r'\d{1,12}', str(aid)):
            continue
        if int(aid) in found:
            raise ValueError('地图存在重复对象编号')
        found[int(aid)] = obj
    return found


def registered_jobs(media_root):
    root = Path(media_root).resolve()/'historical_observations'
    return [{'task_id': p.name, 'directory': str(p.resolve()), 'capture_mode': 'historical_import'}
            for p in sorted(root.glob('*')) if p.is_dir() and not p.is_symlink()
            and ID.fullmatch(p.name) and (p/'HISTORICAL_IMPORT_COMPLETE.json').is_file()]


def validate_manifest(manifest, marker, source_map, source_metadata, manifest_raw):
    if (manifest.get('capture_mode') != 'historical_import'
            or marker.get('manifest_sha256') != digest(manifest_raw)
            or manifest.get('source_map_sha256') != digest(source_map)
            or manifest.get('source_metadata_sha256') != digest(source_metadata)
            or manifest.get('rgb_pixel_decoder') != 'opencv'
            or manifest.get('calibration_verified') is not False
            or manifest.get('coordinate_frame_verified') is not False
            or manifest.get('synchronization_status') != 'not_recorded'):
        raise ValueError('历史导入来源或声明校验未通过')
    original = objects(json.loads(source_map))
    available = {binding(aid, sensor) for aid, obj in original.items() for sensor in _sensor_records(obj)}
    recorded = manifest.get('object_observation_bindings')
    if not isinstance(recorded, list) or not recorded or not set(recorded).issubset(available):
        raise ValueError('历史观测没有对应到源地图的全局物体编号')


def _source_image(root, value, kind):
    if not isinstance(value, str) or '\\' in value:
        raise ValueError('历史图像路径非法')
    parts = PurePosixPath(value)
    if parts.is_absolute() or '..' in parts.parts:
        raise ValueError('历史图像路径越界')
    components = parts.parts
    if len(components) == 3 and components[0] == root.name:
        components = components[1:]
    if len(components) != 2 or components[0] != kind:
        raise ValueError('历史图像必须位于对应RGB/深度目录')
    if Path(components[1]).suffix.lower() not in (('.jpg','.jpeg','.png') if kind=='rgb' else ('.png',)):
        raise ValueError('历史图像文件类型非法')
    path = root.joinpath(*components)
    if any(p.is_symlink() for p in (path, path.parent, root)) or not path.resolve().is_relative_to(root):
        raise ValueError('历史数据不能通过链接越界')
    return path


def import_batch(source, graph_path, media_root):
    """Verify first, then copy originals unchanged and publish a completion marker."""
    source, graph_path, media_root = Path(source).resolve(), Path(graph_path).resolve(), Path(media_root).resolve()
    original_meta = _json_bytes(source/'metadata.jsonl')
    original_map = _json_bytes(graph_path)
    graph = json.loads(original_map)
    rows = [json.loads(line) for line in original_meta.decode('utf-8-sig').splitlines() if line.strip()]
    indexed = {}
    normalized = []
    paths = {}
    hashes = {}
    dimensions = None
    for row in rows:
        if type(row.get('frame_id')) is not int or not _finite(row.get('timestamp')) or not _matrix(row.get('pose_4x4')):
            raise ValueError('历史帧号、采集时间或相机位姿不完整')
        source_id = 'source:'+float(row['timestamp']).hex()
        if source_id in indexed:
            raise ValueError('历史包存在重复来源时间')
        pair = [_source_image(source, row.get(key), kind) for key, kind in (('rgb_path','rgb'),('depth_path','depth'))]
        payloads = [p.read_bytes() for p in pair]
        decoded = _decode_images(*payloads, rgb_decoder='opencv')
        if dimensions is not None and decoded['size'] != dimensions:
            raise ValueError('历史包图像尺寸不统一')
        dimensions = decoded['size']
        record = copy.deepcopy(row)
        for key, path, payload in zip(('rgb_path','depth_path'), pair, payloads):
            relative = path.relative_to(source).as_posix()
            record[key] = relative
            paths[relative] = path
            hashes[relative] = digest(payload)
        # timestamp is an acquisition timestamp; do not synthesize exposures.
        for key in ('rgb_timestamp','depth_timestamp','pose_timestamp'):
            if key not in row:
                record.pop(key, None)
        indexed[source_id] = (record, {key:decoded[key] for key in ('size','pixel_sha256')})
        normalized.append(record)
    verified, unmatched = [], 0
    object_ids = set()
    joint = {}
    for aid, obj in objects(graph).items():
        for sensor in _sensor_records(obj):
            entry = indexed.get(sensor.get('source_id'))
            if entry is None:
                unmatched += 1
                continue
            row, decoded = entry
            if sensor.get('provenance') != 'detection':
                continue
            if decoded['pixel_sha256'] != sensor.get('rgb_sha256'):
                raise ValueError(f'对象 #{aid} 帧 {row["frame_id"]} 原始RGB像素校验失败')
            if sensor.get('image_size') != dimensions[::-1]:
                raise ValueError(f'对象 #{aid} 图像尺寸不一致')
            pose = _matrix(sensor.get('camera_pose'))
            if pose is None or any(abs(a-b)>1e-4 for x,y in zip(pose,row['pose_4x4']) for a,b in zip(x,y)):
                raise ValueError(f'对象 #{aid} 相机位姿不一致')
            box = sensor.get('bbox_xyxy')
            if (not isinstance(box,list) or len(box)!=4 or not all(_finite(v) for v in box)
                    or not 0 <= box[0] < box[2] <= dimensions[0] or not 0 <= box[1] < box[3] <= dimensions[1]):
                raise ValueError(f'对象 #{aid} 检测框非法')
            verified.append(binding(aid,sensor));object_ids.add(aid)
            joint.setdefault(row['frame_id'],set()).add(aid)
    if not verified:
        raise ValueError('这批历史图片没有与地图匹配的真实检测观测')
    metadata = ('\n'.join(json.dumps(row,ensure_ascii=False,allow_nan=False) for row in normalized)+'\n').encode()
    batch_id = digest(original_meta+b''.join(x.encode() for x in sorted(verified)))[:32]
    directory = media_root/'historical_observations'/batch_id
    assert directory.resolve().is_relative_to(media_root)
    manifest = {'schema_version':1,'task_id':batch_id,'capture_mode':'historical_import','frame_count':len(rows),
        'dimensions_wh':dimensions,'depth_unit':'millimeter','depth_unit_basis':'legacy_RGBD_acquisition_contract',
        'rgb_pixel_decoder':'opencv','calibration_verified':False,'coordinate_frame_verified':False,
        'coordinate_frame_id':None,'source_map_coordinate_frame_id':graph.get('coordinate_frame_id'),
        'synchronization_status':'not_recorded',
        'source_map_sha256':digest(original_map),'source_metadata_sha256':digest(original_meta),
        'object_observation_bindings':sorted(set(verified)),
        'file_sha256':{**hashes,'metadata.jsonl':digest(metadata)}}
    manifest_raw=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    marker={'metadata_sha256':digest(metadata),'manifest_sha256':digest(manifest_raw)}
    if (directory/'HISTORICAL_IMPORT_COMPLETE.json').exists():
        existing=_json_bytes(directory/'historical_manifest.json')
        stored_marker=json.loads(_json_bytes(directory/'HISTORICAL_IMPORT_COMPLETE.json'))
        validate_manifest(json.loads(existing),stored_marker,_json_bytes(directory/'source_map.json'),
                          _json_bytes(directory/'source_metadata.jsonl'),existing)
        stored_meta=_json_bytes(directory/'metadata.jsonl')
        if stored_marker.get('metadata_sha256')!=digest(stored_meta):
            raise ValueError('已导入元数据发生变化，未自动覆盖')
        if json.loads(existing).get('file_sha256')!=manifest['file_sha256']:
            raise ValueError('已存在的历史批次与源文件不一致，未覆盖')
        for relative,expected in hashes.items():
            if digest((directory/relative).read_bytes())!=expected:
                raise ValueError('已导入原图发生变化，未自动覆盖')
    else:
        directory.mkdir(parents=True,exist_ok=True)
        for relative, path in paths.items():
            target=directory/relative
            if not target.resolve().is_relative_to(directory.resolve()) or target.is_symlink():
                raise ValueError('导入目标路径越界')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and digest(target.read_bytes())!=hashes[relative]:
                raise ValueError('导入目标已有不同文件，未覆盖')
            if not target.exists():shutil.copyfile(path,target)
        for name,data in (('source_map.json',original_map),('source_metadata.jsonl',original_meta),
                          ('metadata.jsonl',metadata),('historical_manifest.json',manifest_raw)):
            (directory/name).write_bytes(data)
        (directory/'HISTORICAL_IMPORT_COMPLETE.json').write_text(json.dumps(marker),encoding='utf-8')
    return {'batch_id':batch_id,'directory':str(directory),'frame_count':len(rows),
            'matched_observations':len(verified),'matched_objects':len(object_ids),
            'joint_observation_frames':sum(len(ids)>1 for ids in joint.values()),
            'unmatched_map_observations':unmatched,'synchronization_status':'not_recorded',
            'read_only_historical':True,'map_was_modified':False}

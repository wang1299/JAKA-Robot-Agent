"""Read-only object/RGB-D provenance lookup. No robot, camera, inference or writes.

Object identity is scoped to the selected map snapshot. Frame identity is scoped
to a sealed task capture; a local frame number alone must never identify media.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import threading
from urllib.parse import urlencode

from jaka_robot.scene_graph.names import category_display_label, object_display_name

MAX_JSON = 8 * 1024 * 1024
MAX_IMAGE = 32 * 1024 * 1024
MAX_OBSERVATIONS = 24
ID = re.compile(r'[0-9a-f]{32}')
SHA = re.compile(r'[0-9a-f]{64}')


class EvidenceChanged(ValueError):
    """The selected map changed; the caller must select again, not reuse IDs."""


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size):
    return isinstance(value, list) and len(value) == size and all(_finite(v) for v in value)


def _matrix(value):
    if (isinstance(value, list) and len(value) == 4 and all(_vector(row, 4) for row in value)
            and all(abs(a-b) < 1e-6 for a, b in zip(value[3], [0, 0, 0, 1]))):
        return copy.deepcopy(value)
    return None


def _sensor_records(obj):
    records = (obj.get('geometry') or {}).get('sensor_observations') or []
    records = records if isinstance(records, list) else []
    result, seen = [], set()
    for sensor in records:
        if not isinstance(sensor, dict):
            continue
        key = _sensor_key(sensor)
        if key not in seen:
            seen.add(key)
            result.append(sensor)
    return result


def _sensor_key(sensor):
    # Server-local evidence_ref paths are neither identity nor public output.
    fields = {key:sensor.get(key) for key in
              ('source_id','provenance','rgb_sha256','bbox_xyxy','image_size','camera_pose')}
    return json.dumps(fields, sort_keys=True, ensure_ascii=True, separators=(',', ':'))


def _observation_id(task_id, sensor):
    return hashlib.sha256((task_id+'|'+_sensor_key(sensor)).encode()).hexdigest()[:32]


def _json_bytes(path):
    if not path.is_file() or path.stat().st_size > MAX_JSON:
        raise ValueError('记录缺失或过大')
    return path.read_bytes()


def _image_path(folder, relative, kind):
    """Only the corresponding RGB/depth subtree, with no links or traversal."""
    if not isinstance(relative, str) or '\\' in relative:
        raise ValueError('图像记录路径无效')
    parts = PurePosixPath(relative)
    suffixes = ('.jpg', '.jpeg', '.png') if kind == 'rgb' else ('.png',)
    if (parts.is_absolute() or len(parts.parts) != 2 or parts.parts[0] != kind
            or any(part in ('.', '..') for part in parts.parts)
            or parts.suffix.lower() not in suffixes):
        raise ValueError('图像记录路径超出对应数据目录')
    path = folder.joinpath(*parts.parts)
    if any(part.is_symlink() for part in (path, path.parent, folder)):
        raise ValueError('图像记录不能通过符号链接读取')
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError('图像记录路径越界')
    if not path.is_file() or path.stat().st_size > MAX_IMAGE:
        raise ValueError('原始图像缺失或过大')
    return path


def _decode_images(rgb_bytes, depth_bytes, *, rgb_decoder=None):
    """Prefer installed Pillow, otherwise existing OpenCV/numpy; never load SDK."""
    # Older Pillow decodes true 16-bit grayscale PNGs as mode I (int32).
    # Validate the source format, not a version-dependent decoded mode; never
    # promote an 8-bit image to uint16 and pretend it is original depth.
    if (len(depth_bytes) < 33 or depth_bytes[:8] != b'\x89PNG\r\n\x1a\n'
            or depth_bytes[8:16] != b'\x00\x00\x00\x0dIHDR'
            or depth_bytes[24:26] != b'\x10\x00'):
        raise ValueError('原始深度必须为 16 位单通道 PNG')
    try:
        from PIL import Image
    except ImportError:
        import cv2
        import numpy as np
        bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        depth = cv2.imdecode(np.frombuffer(depth_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
            raise ValueError('无法解码原始 RGB 与 uint16 深度')
        size = [int(bgr.shape[1]), int(bgr.shape[0])]
        if list(depth.shape[::-1]) != size or size[0]*size[1] > 16_777_216:
            raise ValueError('RGB 与深度尺寸不一致或过大')
        pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
        return {'size': size, 'pixel_sha256': hashlib.sha256(pixels).hexdigest(),
                'depth_range': [int(depth.min()), int(depth.max())], 'depth': depth, 'decoder': 'cv2'}
    rgb = Image.open(io.BytesIO(rgb_bytes))
    depth = Image.open(io.BytesIO(depth_bytes))
    if (rgb.size != depth.size or rgb.width*rgb.height > 16_777_216
            or depth.mode not in ('I', 'I;16', 'I;16B', 'I;16L')):
        raise ValueError('RGB 与原始 uint16 深度的尺寸或类型不合格')
    depth_range = list(depth.getextrema())
    if not (0 <= depth_range[0] <= depth_range[1] <= 65535):
        raise ValueError('原始深度像素超出 uint16 范围')
    pixels = rgb.convert('RGB').tobytes()
    if rgb_decoder == 'opencv':
        import cv2
        import numpy as np
        bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or list(bgr.shape[1::-1]) != list(rgb.size):
            raise ValueError('原建图RGB解码尺寸不一致')
        pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
    return {'size': list(rgb.size), 'pixel_sha256': hashlib.sha256(pixels).hexdigest(),
            'depth_range': depth_range, 'depth': depth.copy(), 'decoder': 'pillow'}


def _depth_preview(decoded):
    """Display-only 0.3-4 m pseudocolour; originals and zero-invalid stay intact."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = None
    if cv2 is not None:
        depth = (decoded['depth'] if decoded['decoder'] == 'cv2'
                 else np.asarray(decoded['depth'], dtype=np.uint16))
        values = np.clip((depth.astype(np.float32)-300)/3700, 0, 1)
        preview = cv2.applyColorMap((values*255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        preview[depth == 0] = [38, 29, 24]
        ok, payload = cv2.imencode('.png', preview)
        if not ok:
            raise ValueError('深度预览编码失败')
        return payload.tobytes()
    from PIL import Image
    depth = decoded['depth']
    colors = bytearray()
    values = depth.get_flattened_data() if hasattr(depth, 'get_flattened_data') else depth.getdata()
    for z in values:
        if not z:
            colors.extend((24, 29, 38))
            continue
        value = min(1, max(0, (z-300)/3700))
        if value < .5:
            t = value*2
            color = (int(40+25*t), int(55+155*t), int(155-65*t))
        else:
            t = (value-.5)*2
            color = (int(65+185*t), int(210+15*t), int(90-55*t))
        colors.extend(color)
    image = Image.frombytes('RGB', depth.size, bytes(colors))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


class ObjectEvidenceReader:
    """Caches immutable metadata; media is rechecked on every controlled read."""
    def __init__(self, media_root):
        self.media_root = Path(media_root).resolve()
        self.lock = threading.RLock()
        self.metadata_cache = {}
        self.decoded_cache = OrderedDict()
        self.decoded_metadata_cache = OrderedDict()

    def _folder(self, job):
        path = Path(job['directory'])
        if (not path.is_absolute() or path.resolve() == self.media_root
                or not path.resolve().is_relative_to(self.media_root)):
            raise ValueError('采集归档目录不在媒体归档中')
        for ancestor in (path, *path.parents):
            if ancestor == self.media_root:
                break
            if ancestor.is_symlink():
                raise ValueError('采集归档目录不能为符号链接')
        return path.resolve()

    def _batch(self, job):
        folder = self._folder(job)
        candidates = [('capture_manifest.json', 'CAPTURE_COMPLETE.json', 'formal_capture'),
                      ('validation_manifest.json', 'VALIDATION_CAPTURE_COMPLETE.json', 'validation_only'),
                      ('historical_manifest.json', 'HISTORICAL_IMPORT_COMPLETE.json', 'historical_import')]
        if job.get('capture_mode') == 'historical_import':
            candidates = candidates[-1:]
        for name, marker_name, mode in candidates:
            manifest_path, marker_path = folder/name, folder/marker_name
            if not manifest_path.is_file() or not marker_path.is_file():
                continue
            metadata_path = folder/'metadata.jsonl'
            if any(path.is_symlink() for path in (manifest_path, marker_path, metadata_path)):
                raise ValueError('封存文件不允许为符号链接')
            manifest_raw, marker_raw, raw = [_json_bytes(path) for path in
                                            (manifest_path, marker_path, metadata_path)]
            original_files = []
            if mode == 'historical_import':
                for filename in ('source_map.json','source_metadata.jsonl'):
                    path = folder/filename
                    if path.is_symlink():
                        raise ValueError('历史来源文件不允许为符号链接')
                    original_files.append(_json_bytes(path))
            # The Pi filesystem can give rapid same-size rewrites identical
            # timestamps. Content identity must invalidate sealed-record caches.
            signature = tuple(hashlib.sha256(data).digest() for data in
                              (manifest_raw, marker_raw, raw, *original_files))
            key = str(folder)
            cached = self.metadata_cache.get(key)
            if cached and cached[0] == signature:
                return cached[1]
            manifest = json.loads(manifest_raw)
            marker = json.loads(marker_raw)
            if (manifest.get('task_id') != job.get('task_id')
                    or not ID.fullmatch(str(manifest.get('task_id', '')))
                    or hashlib.sha256(raw).hexdigest() != manifest.get('file_sha256', {}).get('metadata.jsonl')
                    or marker.get('metadata_sha256') != hashlib.sha256(raw).hexdigest()):
                raise ValueError('任务身份或封存元数据校验未通过')
            if mode == 'validation_only' and manifest.get('capture_mode') != 'validation_only':
                raise ValueError('验证批次类型不一致')
            if mode == 'historical_import':
                from jaka_robot.scene_graph.history import validate_manifest
                validate_manifest(manifest, marker, *original_files, manifest_raw)
            rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
            if manifest.get('frame_count') != len(rows):
                raise ValueError('封存帧数与元数据不一致')
            indexed = {}
            for row in rows:
                if not _finite(row.get('timestamp')) or type(row.get('frame_id')) is not int:
                    raise ValueError('观测时间或帧编号非法')
                source = 'source:'+float(row['timestamp']).hex()
                if source in indexed:
                    raise ValueError('同一批次含重复观测时间')
                indexed[source] = row
            batch = {'folder': folder, 'manifest': manifest, 'mode': mode, 'rows': indexed}
            if len(self.metadata_cache) >= 32:
                self.metadata_cache.clear()
            self.metadata_cache[key] = (signature, batch)
            return batch
        return None

    def _verify(self, batch, row, sensor, *, image_kind=None, frame_cache=None, object_id=None):
        manifest, folder = batch['manifest'], batch['folder']
        if manifest.get('depth_unit') != 'millimeter':
            raise ValueError('原始深度单位不是毫米，不能作为配对证据展示')
        if sensor.get('provenance') != 'detection' or not SHA.fullmatch(str(sensor.get('rgb_sha256', ''))):
            raise ValueError('缺少实际检测或源图像像素校验值')
        historical = batch['mode'] == 'historical_import'
        if historical:
            from jaka_robot.scene_graph.history import binding
            if object_id is None or binding(object_id,sensor) not in manifest['object_observation_bindings']:
                raise ValueError('当前物体编号或观测与历史源地图不一致')
        decoder = manifest.get('rgb_pixel_decoder') if historical else None
        paths = [_image_path(folder, row.get(key), kind) for key, kind in
                 (('rgb_path', 'rgb'), ('depth_path', 'depth'))]
        hashes = manifest.get('file_sha256', {})
        expected = [hashes.get(row.get(key)) for key in ('rgb_path', 'depth_path')]
        if not all(SHA.fullmatch(str(value or '')) for value in expected):
            raise ValueError('RGB-D 源文件校验值未记录')
        # Bulk graph reads share only verified metadata within one request.
        # No file-stat cache survives a request; serving media rehashes bytes.
        request_key = (tuple(map(str, paths)), tuple(expected), decoder)
        decoded = frame_cache.get(request_key) if frame_cache is not None and image_kind is None else None
        if decoded is None:
            payloads = [path.read_bytes() for path in paths]
            if [hashlib.sha256(data).hexdigest() for data in payloads] != expected:
                raise ValueError('原始 RGB 或深度文件已变化，校验失败')
            try:
                frame_key = (*expected, decoder)
                decoded = self.decoded_metadata_cache.get(frame_key) if image_kind != 'depth' else None
                if decoded is None:
                    decoded = self.decoded_cache.get(frame_key)
                    if decoded is None:
                        decoded = _decode_images(*payloads, rgb_decoder=decoder)
                        self.decoded_cache[frame_key] = decoded
                        if len(self.decoded_cache) > 4:
                            self.decoded_cache.popitem(last=False)
                    self.decoded_cache.move_to_end(frame_key)
                    # Small metadata survives full depth eviction. Files are
                    # always rehashed before this content-addressed lookup.
                    self.decoded_metadata_cache[frame_key] = {key:decoded[key]
                        for key in ('size','pixel_sha256','depth_range')}
                self.decoded_metadata_cache.move_to_end(frame_key)
                if len(self.decoded_metadata_cache) > 512:
                    self.decoded_metadata_cache.popitem(last=False)
            except ImportError:
                raise
            except Exception as exc:
                raise ValueError('原始图像不能解码为配对 RGB 与 uint16 深度') from exc
            if frame_cache is not None and image_kind is None:
                frame_cache[request_key] = {key: decoded[key] for key in ('size', 'pixel_sha256', 'depth_range')}
        if decoded['pixel_sha256'] != sensor['rgb_sha256']:
            raise ValueError('观测来源对应的 RGB 像素不一致')
        width, height = decoded['size']
        if (manifest.get('dimensions_wh') != [width, height]
                or sensor.get('image_size') != [height, width]):
            raise ValueError('原始图像尺寸与观测记录不一致')
        bbox = sensor.get('bbox_xyxy')
        if (not _vector(bbox, 4) or not (0 <= bbox[0] < bbox[2] <= width
                                       and 0 <= bbox[1] < bbox[3] <= height)):
            raise ValueError('目标检测框缺失或越界')
        if row.get('coordinate_frame_id') != manifest.get('coordinate_frame_id'):
            raise ValueError('观测坐标系与封存记录不一致')
        sensor_pose, frame_pose = _matrix(sensor.get('camera_pose')), _matrix(row.get('pose_4x4'))
        if (not sensor_pose or not frame_pose or any(abs(a-b) > 1e-4
                for s, r in zip(sensor_pose, frame_pose) for a, b in zip(s, r))):
            raise ValueError('观测相机位姿与原始帧位姿不一致')
        times = [row.get(key) for key in ('rgb_timestamp', 'depth_timestamp', 'pose_timestamp')]
        if not historical and not all(_finite(value) for value in times):
            raise ValueError('缺少配对曝光时间和位姿时间')
        if not historical and abs(times[0]-times[1]) > .100001:
            raise ValueError('RGB 与深度曝光时间不满足同步约束')
        if not historical and abs(times[2]-(times[0]+times[1])/2) > .050001:
            raise ValueError('位姿时间与 RGB-D 曝光时间不能可靠对应')
        info = {'image_wh': decoded['size'], 'bbox_xyxy': copy.deepcopy(bbox),
                'rgb_sha256': expected[0], 'depth_sha256': expected[1],
                'rgb_pixel_sha256': sensor['rgb_sha256'], 'depth_unit': 'millimeter',
                'depth_range_mm': decoded['depth_range'], 'camera_pose': frame_pose,
                'rgb_depth_delta_ms': abs(times[0]-times[1])*1000 if all(_finite(v) for v in times[:2]) else None,
                'rgb_timestamp': times[0], 'depth_timestamp': times[1], 'pose_timestamp': times[2]}
        if historical:
            info.update(historical_identity_verified=True,
                historical_map_scope='source-map:'+manifest['source_map_sha256'],
                synchronization_status='not_recorded', rgb_pixel_decoder=decoder,
                timestamp_kind='acquisition_timestamp')
        if image_kind == 'rgb':
            return payloads[0], 'image/png' if paths[0].suffix.lower() == '.png' else 'image/jpeg'
        if image_kind == 'depth_raw':
            return payloads[1], 'image/png'
        if image_kind == 'depth':
            return _depth_preview(decoded), 'image/png'
        return info

    def with_historical_jobs(self, jobs):
        from jaka_robot.scene_graph.history import registered_jobs
        found = {str(job.get('directory')) for job in jobs}
        return list(jobs)+[job for job in registered_jobs(self.media_root) if job['directory'] not in found]

    def batches_for_sources(self, jobs, wanted):
        batches, warnings = {}, []
        with self.lock:
            for job in jobs:
                try:
                    batch = self._batch(job)
                    if batch:
                        for source in wanted.intersection(batch['rows']):
                            batches.setdefault(source, []).append(batch)
                except (OSError, ValueError, KeyError, TypeError):
                    warnings.append('部分已登记采集记录缺失或封存校验失败，未使用这些记录')
        return batches, sorted(set(warnings))

    def observations(self, obj, jobs, map_identity, *, limit=MAX_OBSERVATIONS, batches=None, frame_cache=None):
        sensors = _sensor_records(obj)
        wanted = {s.get('source_id') for s in sensors if isinstance(s.get('source_id'), str)}
        warnings = []
        if batches is None:
            batches, warnings = self.batches_for_sources(jobs, wanted)
        chosen = sensors if limit is None else sensors[-limit:]
        with self.lock:
            results = []
            for sensor in chosen:
                if not isinstance(sensor, dict):
                    continue
                source = sensor.get('source_id')
                matches = []
                last_reason = '找不到对应的已封存 RGB-D 原始记录'
                for batch in batches.get(source, []):
                    row = batch['rows'][source]
                    try:
                        verified = self._verify(batch, row, sensor, frame_cache=frame_cache,
                                                object_id=map_identity.get('ann_id'))
                        matches.append((batch, row, verified))
                    except ImportError:
                        last_reason = '图像解码依赖不可用，未使用替代图像'
                    except OSError:
                        last_reason = '原始 RGB-D 文件缺失或无法读取'
                    except ValueError as exc:
                        last_reason = str(exc)
                    except (KeyError, TypeError):
                        last_reason = '源图像、深度、位姿或身份记录不完整，不能确认配对证据'
                entry = {'source_id': source if isinstance(source, str) else None,
                         'status': 'unavailable', 'reason': last_reason}
                if len(matches) > 1:
                    entry['reason'] = '来源同时匹配多个批次，身份不唯一，已禁止关联'
                elif len(matches) == 1:
                    batch, row, verified = matches[0]
                    token = _observation_id(batch['manifest']['task_id'], sensor)
                    manifest = batch['manifest']
                    entry.update(verified, observation_id=token, status='available', reason=None,
                        timestamp=row['timestamp'], frame_id=row['frame_id'], task_id=manifest['task_id'],
                        capture_mode=batch['mode'], coordinate_frame_id=manifest.get('coordinate_frame_id'),
                        declared_calibration_verified=manifest.get('calibration_verified') is True,
                        declared_coordinate_frame_verified=manifest.get('coordinate_frame_verified') is True,
                        camera_intrinsic=copy.deepcopy(sensor.get('intrinsic')) if
                            isinstance(sensor.get('intrinsic'), list) and len(sensor['intrinsic']) == 3
                            and all(_vector(r, 3) for r in sensor['intrinsic']) else None,
                        chassis_xyz=copy.deepcopy(row['chassis_xyz']) if _vector(row.get('chassis_xyz'), 3) else None,
                        capture_phase=row.get('capture_phase') if isinstance(row.get('capture_phase'), str) else None)
                    for kind in ('rgb', 'depth', 'depth_raw'):
                        query = urlencode({**map_identity, 'observation_id': token, 'kind': kind})
                        entry[kind+'_url'] = '/api/object-evidence/media?'+query
                results.append(entry)
        results.sort(key=lambda record: record.get('timestamp') or 0, reverse=True)
        if limit is not None and len(sensors) > limit:
            warnings.append(f'只展示最近 {limit} 条观测，未删除历史记录')
        return results, sorted(set(warnings))

    def media(self, obj, jobs, token, kind):
        if not ID.fullmatch(str(token or '')) or kind not in ('rgb', 'depth', 'depth_raw'):
            raise ValueError('观测身份或资源类型非法')
        with self.lock:
            matches = []
            for job in jobs:
                try:
                    batch = self._batch(job)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if not batch:
                    continue
                for sensor in _sensor_records(obj):
                    if not isinstance(sensor, dict) or not isinstance(sensor.get('source_id'), str):
                        continue
                    source = sensor['source_id']
                    candidate = _observation_id(batch['manifest']['task_id'], sensor)
                    if candidate == token and source in batch['rows']:
                        matches.append((batch, batch['rows'][source], sensor))
            if len(matches) != 1:
                raise FileNotFoundError('观测文件不存在或来源身份不唯一')
            return self._verify(*matches[0], image_kind=kind, object_id=obj.get('ann_id'))


def _selected(web, ann_id, expected_snapshot=None):
    if isinstance(ann_id, bool) or not re.fullmatch(r'\d{1,12}', str(ann_id if ann_id is not None else '')):
        raise ValueError('对象编号非法')
    aid = int(ann_id)
    with web.graph_lock:
        graph = web.graph_snapshot()
        raw = web.raw_graph_snapshot()
    if expected_snapshot and expected_snapshot != graph['snapshot']:
        raise EvidenceChanged('地图已更新或切换，请从当前地图重新选择物体')
    records = raw.get('objects') or {}
    records = records.values() if isinstance(records, dict) else records
    matches = [obj for obj in records if isinstance(obj, dict) and str(obj.get('ann_id')) == str(aid)]
    if len(matches) != 1 or matches[0].get('lifecycle', 'active') != 'active':
        raise FileNotFoundError('当前地图中找不到唯一的活动对象')
    with web.map_updates.lock:
        jobs = [copy.deepcopy(job) for job in web.map_updates.jobs.values()]
    reader = getattr(web, 'object_evidence_reader', None)
    if reader is None:
        # Normal production initialization creates it once; this supports isolated test states.
        reader = ObjectEvidenceReader(web.media_archive.root)
        web.object_evidence_reader = reader
    return aid, copy.deepcopy(matches[0]), graph, reader.with_historical_jobs(jobs), reader


def snapshot(web, ann_id, expected_snapshot=None):
    aid, obj, graph, jobs, reader = _selected(web, ann_id, expected_snapshot)
    identity = {'ann_id': aid, 'snapshot': graph['snapshot']}
    observations, warnings = reader.observations(obj, jobs, identity)
    geometry = obj.get('geometry') or {}
    corners = geometry.get('corners_world')
    if not isinstance(corners, list) or len(corners) != 8 or not all(_vector(c, 3) for c in corners):
        corners = None
    center = geometry.get('center_world')
    center = center if _vector(center, 3) else None
    half = geometry.get('aabb_half_sizes_world')
    size = [2*v for v in half] if _vector(half, 3) and all(v >= 0 for v in half) else None
    if corners and size is None:
        size = [max(c[i] for c in corners)-min(c[i] for c in corners) for i in range(3)]
    semantic = {}
    for key in ('color', 'material', 'size', 'state', 'position', 'direction', 'style', 'func_desc', 'parts'):
        value = obj.get(key)
        if isinstance(value, str):
            semantic[key] = value[:4000]
        elif key == 'parts' and isinstance(value, list):
            semantic[key] = [part[:500] for part in value[:30] if isinstance(part, str)]
    available = [entry for entry in observations if entry['status'] == 'available']
    return {'schema_version': 1, 'read_only': True, 'mode': 'mock' if web.mock else 'hardware',
            'object_id': aid, 'id_scope': 'current_map', 'name': object_display_name(obj),
            'category': obj.get('category'), 'category_label_zh': category_display_label(obj.get('category')),
            'map': {key:graph.get(key) for key in
                ('name', 'snapshot', 'map_revision', 'coordinate_frame_id')},
            'geometry': {'center_world': center, 'aabb_size_world': size, 'corners_world': corners,
                         'origin': 'saved_raw_map', 'fallback_geometry_used': False},
            'semantic': semantic, 'semantic_status': obj.get('semantic_status'),
            'semantic_provenance': 'stored_map_attributes_not_independently_verified',
            'observation_count': len(observations), 'available_observation_count': len(available),
            'observations': observations, 'warnings': warnings,
            'evidence_note': '展示已保存的多模态关联，不执行采集、推理、移动或地图修改；验证数据和缺失字段不视为验收通过。'}


def media(web, ann_id, expected_snapshot, observation_id, kind):
    if not expected_snapshot:
        raise EvidenceChanged('媒体请求必须携带地图快照标识')
    _, obj, _, jobs, reader = _selected(web, ann_id, expected_snapshot)
    return reader.media(obj, jobs, observation_id, kind)

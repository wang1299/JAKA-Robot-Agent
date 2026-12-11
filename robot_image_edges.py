"""Image-edge scene graph derived from current objects and sealed observations.

Adapted from the M3DSG organization described in MSGNav, arXiv:2511.10376,
section 3.2 and algorithm 1. Object pairs index shared observations and a
reverse index supports greedy image coverage. Original media stays archived
once. IDs and map revisions come from the existing reviewed map.
"""
from collections import defaultdict
import copy
import hashlib
from itertools import combinations
import json
import math
import re

from robot_object_evidence import (
    EvidenceChanged, ObjectEvidenceReader, _sensor_records, _vector,
)
from robot_object_names import object_display_name


EDGE_DISTANCE_M = 3.5
MAX_IMAGES = 8
MAX_EDGES = 200


def object_ids(value):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 20:
        raise ValueError('请选择最多20个地图对象')
    result = []
    for item in value:
        if isinstance(item, bool) or not re.fullmatch(r'\d{1,12}', str(item)):
            raise ValueError('地图对象编号无效')
        result.append(int(item))
    return sorted(set(result))


def _identity(value):
    content = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(content).hexdigest()[:32]


def _context(web, expected_snapshot):
    with web.graph_lock:
        graph = web.graph_snapshot()
        raw = web.raw_graph_snapshot()
    if expected_snapshot and graph['snapshot'] != expected_snapshot:
        raise EvidenceChanged('地图已更新，请重新读取场景图')
    records = raw.get('objects') or {}
    records = records.values() if isinstance(records, dict) else records
    objects = {}
    for obj in records:
        if not isinstance(obj, dict) or obj.get('lifecycle', 'active') != 'active':
            continue
        aid = obj.get('ann_id')
        if isinstance(aid, bool) or not re.fullmatch(r'\d{1,12}', str(aid)):
            continue
        aid = int(aid)
        if aid in objects:
            raise ValueError('当前地图存在重复对象编号，无法建立图像边')
        objects[aid] = obj
    with web.map_updates.lock:
        jobs = copy.deepcopy(list(web.map_updates.jobs.values()))
    reader = getattr(web, 'object_evidence_reader', None)
    if reader is None:
        reader = ObjectEvidenceReader(web.media_archive.root)
        web.object_evidence_reader = reader
    return graph, objects, reader.with_historical_jobs(jobs), reader


def _node(aid, obj):
    center = (obj.get('geometry') or {}).get('center_world')
    return {'object_id': aid, 'name': object_display_name(obj),
            'category': obj.get('category'),
            'center_world': copy.deepcopy(center) if _vector(center, 3) else None}


def _area(observation):
    x1, y1, x2, y2 = observation['bbox_xyxy']
    return (x2-x1)*(y2-y1)


def _frames(objects, jobs, reader, graph):
    wanted = {sensor.get('source_id') for obj in objects.values()
              for sensor in _sensor_records(obj) if isinstance(sensor.get('source_id'), str)}
    batches, warnings = reader.batches_for_sources(jobs, wanted)
    frames = {}
    frame_cache = {}
    excluded = 0
    for aid, obj in objects.items():
        observations, issues = reader.observations(
            obj, jobs, {'ann_id': aid, 'snapshot': graph['snapshot']},
            limit=None, batches=batches, frame_cache=frame_cache)
        warnings.extend(issues)
        for observation in observations:
            historical = (observation.get('capture_mode') == 'historical_import'
                          and observation.get('historical_identity_verified') is True)
            formal = (observation.get('capture_mode') == 'formal_capture'
                      and observation.get('declared_calibration_verified')
                      and observation.get('declared_coordinate_frame_verified')
                      and observation.get('coordinate_frame_id')
                      and (not graph.get('coordinate_frame_id') or
                           graph['coordinate_frame_id'] == observation['coordinate_frame_id']))
            if (observation['status'] != 'available'
                    or not (historical or formal)):
                excluded += 1
                continue
            key = (observation['task_id'], observation['frame_id'], observation['timestamp'],
                   observation['rgb_sha256'], observation['depth_sha256'],
                   observation['coordinate_frame_id'], observation.get('historical_map_scope'))
            fid = _identity(key)
            frame = frames.setdefault(fid, {
                'observation_id': fid, 'task_id': observation['task_id'],
                'frame_id': observation['frame_id'], 'timestamp': observation['timestamp'],
                'coordinate_frame_id': observation['coordinate_frame_id'],
                'capture_mode': observation['capture_mode'],
                'synchronization_status': observation.get('synchronization_status'),
                'image_wh': observation['image_wh'], 'rgb_sha256': observation['rgb_sha256'],
                'camera_pose': observation['camera_pose'], 'objects': {}, 'edges': set()})
            existing = frame['objects'].get(aid)
            if existing is None or _area(observation) > _area(existing):
                frame['objects'][aid] = observation
    return frames, excluded, sorted(set(warnings))


def _edges(nodes, frames):
    edges = {}
    for fid, frame in frames.items():
        for left, right in combinations(sorted(frame['objects']), 2):
            centers = nodes[left]['center_world'], nodes[right]['center_world']
            if any(center is None for center in centers):
                continue
            distance = math.dist(*centers)
            if distance > EDGE_DISTANCE_M:
                continue
            eid = f'{left}-{right}'
            edge = edges.setdefault(eid, {
                'edge_id': eid, 'object_ids': [left, right], 'relation_type': 'co_observed',
                'center_distance_m': distance, 'observation_ids': [],
                'coordinate_frame_ids': set()})
            edge['observation_ids'].append(fid)
            if frame['coordinate_frame_id']:
                edge['coordinate_frame_ids'].add(frame['coordinate_frame_id'])
            frame['edges'].add(eid)
    # A legacy map without a frame identity must not combine conflicting frames.
    for eid in list(edges):
        edge = edges[eid]
        if len(edge['coordinate_frame_ids']) > 1:
            del edges[eid]
            for frame in frames.values():
                frame['edges'].discard(eid)
            continue
        times = [frames[fid]['timestamp'] for fid in edge['observation_ids']]
        edge.update(observation_count=len(times), first_seen=min(times), last_seen=max(times),
                    coordinate_frame_id=next(iter(edge.pop('coordinate_frame_ids')),None))
    return edges


def _representatives(edges, frames, budget):
    uncovered = set(edges)
    chosen = []
    while uncovered and len(chosen) < budget:
        available = [frame for frame in frames.values() if frame['edges'] & uncovered]
        if not available:
            break
        frame = max(available, key=lambda item: (
            len(item['edges'] & uncovered), item['timestamp'], item['observation_id']))
        chosen.append(frame['observation_id'])
        uncovered -= frame['edges']
    return chosen, uncovered


def _public_frame(frame, nodes, selected_edges):
    ids = sorted(frame['objects'])
    anchor = frame['objects'][ids[0]]
    return {key: frame[key] for key in (
        'observation_id', 'task_id', 'frame_id', 'timestamp', 'coordinate_frame_id',
        'image_wh', 'rgb_sha256', 'camera_pose','capture_mode','synchronization_status')} | {
        'source_type': 'historical_co_observation',
        'rgb_url': anchor['rgb_url'], 'depth_url': anchor['depth_url'],
        'object_ids': ids, 'edge_ids': sorted(frame['edges'] & selected_edges),
        'objects': [{'object_id': aid, 'name': nodes[aid]['name'],
                     'bbox_xyxy': frame['objects'][aid]['bbox_xyxy']} for aid in ids]}


def _build(web, roots, expected_snapshot, max_images, max_edges, edge_id=None):
    roots = object_ids(roots)
    if type(max_images) is not int or not 1 <= max_images <= MAX_IMAGES:
        raise ValueError('代表图数量应为1至8')
    if type(max_edges) is not int or not 1 <= max_edges <= MAX_EDGES:
        raise ValueError('图像边数量应为1至200')
    graph, objects, jobs, reader = _context(web, expected_snapshot)
    if any(aid not in objects for aid in roots):
        raise FileNotFoundError('所选对象已不在当前地图中')
    nodes = {aid: _node(aid, obj) for aid, obj in objects.items()}
    frames, excluded, warnings = _frames(objects, jobs, reader, graph)
    edges = _edges(nodes, frames)
    if edge_id is not None and edge_id not in edges:
        raise FileNotFoundError('这条图像边已无可核验的共同观测')
    matching = [edge for edge in edges.values()
                if (not roots or set(edge['object_ids']) & set(roots))
                and (edge_id is None or edge['edge_id'] == edge_id)]
    if edge_id and not matching:
        raise FileNotFoundError('这条图像边不在所选物体子图中')
    matching.sort(key=lambda edge: (-edge['observation_count'], -edge['last_seen'], edge['object_ids']))
    chosen_edges = matching[:max_edges]
    chosen_ids = {edge['edge_id'] for edge in chosen_edges}
    selected, uncovered = _representatives(chosen_ids, frames, max_images)
    if edge_id and chosen_edges:
        selected = sorted(chosen_edges[0]['observation_ids'],
                          key=lambda fid: (frames[fid]['timestamp'], fid), reverse=True)[:max_images]
    result = {
        'schema_version': 1, 'read_only': True, 'mode': 'mock' if web.mock else 'hardware',
        'source_type': 'historical_co_observation',
        'map': {key: graph.get(key) for key in ('name', 'snapshot', 'map_revision', 'coordinate_frame_id')},
        'adjacency_distance_m': EDGE_DISTANCE_M, 'selected_object_ids': roots,
        'selected_edge_id': edge_id,
        'image_selection': 'edge_history' if edge_id else 'greedy_edge_coverage',
        'nodes': list(nodes.values()), 'edge_count': len(matching),
        'total_edge_count': len(edges), 'returned_edge_count': len(chosen_edges),
        'edges_truncated': len(matching) > len(chosen_edges), 'edges': chosen_edges,
        'observation_count': len([frame for frame in frames.values() if frame['edges']]),
        'selected_images': [_public_frame(frames[fid], nodes, chosen_ids) for fid in selected],
        'image_to_edges': {fid: sorted(frame['edges'] & chosen_ids)
                           for fid, frame in frames.items() if frame['edges'] & chosen_ids},
        'covered_edge_count': len(chosen_edges)-len(uncovered),
        'uncovered_edge_count': len(uncovered), 'image_budget': max_images,
        'excluded_observation_count': excluded, 'warnings': warnings,
        'historical_import_frame_count': sum(frame['capture_mode']=='historical_import' for frame in frames.values()),
        'evidence_note': '图像边记录拍摄时共同可见的物体；空间语义由照片核对，当前状态需新的现场观测。'}
    if web.graph_snapshot()['snapshot'] != graph['snapshot']:
        raise EvidenceChanged('读取期间地图已变化，请重新读取场景图')
    return result, frames, objects, jobs, reader


def snapshot(web, roots=None, expected_snapshot=None, max_images=4, max_edges=80, edge_id=None):
    return _build(web, roots, expected_snapshot, max_images, max_edges, edge_id)[0]


def evidence_images(web, roots, expected_snapshot, max_images=4):
    """Return verified bytes for exactly the representative frames in the result."""
    if not object_ids(roots):
        raise ValueError('分析图像边前请先选择地图中的相关对象')
    result, frames, objects, jobs, reader = _build(web, roots, expected_snapshot, max_images, 20)
    images = []
    for selected in result['selected_images']:
        frame = frames[selected['observation_id']]
        aid = min(frame['objects'])
        anchor = frame['objects'][aid]
        payload, mime = reader.media(objects[aid], jobs, anchor['observation_id'], 'rgb')
        images.append((payload, mime))
    if web.graph_snapshot()['snapshot'] != result['map']['snapshot']:
        raise EvidenceChanged('分析前地图已变化，请重新选择相关对象')
    return result, images


def agent_summary(result):
    """Bound model context independently from the complete browser response."""
    names = {node['object_id']: node['name'] for node in result['nodes']}
    return {'ok': True, 'source_type': result['source_type'],
            'snapshot': result['map']['snapshot'], 'map_name': result['map']['name'],
            'edge_count': result['edge_count'],
            'edges_truncated': result['edges_truncated'] or len(result['edges']) > 20,
            'covered_edge_count': result['covered_edge_count'],
            'uncovered_edge_count': result['uncovered_edge_count'],
            'edges': [{'object_ids': edge['object_ids'],
                       'names': [names[aid] for aid in edge['object_ids']],
                       'observation_count': edge['observation_count'],
                       'last_seen': edge['last_seen']} for edge in result['edges'][:20]],
            'images': [{'observation_id': frame['observation_id'],
                        'timestamp': frame['timestamp'], 'rgb_url': frame['rgb_url'],
                        'object_ids': frame['object_ids'][:40],
                        'objects_truncated': len(frame['object_ids']) > 40}
                       for frame in result['selected_images']],
            'scene_graph_url': '/scene-graph?snapshot='+result['map']['snapshot']
                               +'&object_ids='+','.join(map(str, result['selected_object_ids'])),
            'evidence_note': result['evidence_note']}

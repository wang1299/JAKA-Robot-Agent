"""Read saved map versions and their update receipts without changing map state."""

import json
from pathlib import Path
import re

from jaka_robot.scene_graph.protocol import digest_json, finite
from jaka_robot.scene_graph.names import object_display_name


REVISION = re.compile(r'[0-9a-f]{32}|baseline')
CHANGE_TYPES = ('added', 'updated', 'restored', 'archived', 'deferred', 'suspected_missing')


def _read(path):
    if path.is_symlink():
        raise ValueError('地图记录路径无效')
    with path.open('rb') as source:
        body = source.read(32 * 1024 * 1024 + 1)
    if len(body) > 32 * 1024 * 1024:
        raise ValueError('地图记录过大')
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError('地图记录格式无效')
    return value


def _object(aid, obj):
    geometry = obj.get('geometry') or obj
    center = geometry.get('center_world')
    center = center if isinstance(center, list) and len(center) == 3 and all(finite(v) for v in center) else None
    fields = {**obj, 'semantic_name': obj.get('semantic_name') or obj.get('name')}
    views = geometry.get('sensor_observations') or []
    return {'id': str(aid), 'name': object_display_name(fields), 'center': center,
            'state': obj.get('state') if isinstance(obj.get('state'), str) else None,
            'observations': len(views) if isinstance(views, list) else 0}


def snapshot(web, revision=None, query=''):
    if revision is not None and not REVISION.fullmatch(revision):
        raise ValueError('地图版本无效')
    if not isinstance(query, str) or len(query) > 100:
        raise ValueError('查询词过长')
    root = Path(web.map_updates.root)
    versions = root / 'versions'
    if versions.is_symlink():
        raise ValueError('地图版本目录无效')
    with web.map_updates.lock:
        jobs = [dict(job) for job in web.map_updates.jobs.values() if job.get('revision')]
    registered = {job['revision']: job for job in jobs}
    active = _read(root / 'ACTIVE.json') if (root / 'ACTIVE.json').exists() else {}
    current = active.get('revision')
    catalog = []
    available = {}
    for path in versions.glob('*.json'):
        if not REVISION.fullmatch(path.stem) or path.is_symlink():
            continue
        try:
            graph = _read(path)
            if not isinstance(graph.get('objects'), dict):
                continue
            if path.stem != 'baseline' and graph.get('map_revision') != path.stem:
                continue
            job = registered.get(path.stem, {})
            stamp = job.get('updated_at') or graph.get('saved_at') or graph.get('timestamp')
            catalog.append({'revision': path.stem, 'parent_revision': job.get('parent_revision'),
                            'current': path.stem == current, 'timestamp': stamp if finite(stamp) else None,
                            'status': job.get('status'), 'object_count': len(graph['objects']),
                            'frame_count': job.get('frame_count'), 'has_changes': bool(job.get('comparison'))})
            available[path.stem] = path
        except (OSError, ValueError, TypeError):
            continue
    catalog.sort(key=lambda row: (row['timestamp'] or 0, row['current']), reverse=True)
    selected_revision = revision or current or (catalog[0]['revision'] if catalog else None)
    if selected_revision is None:
        return {'current_revision': current, 'versions': catalog, 'selected': None}
    if selected_revision not in available:
        raise FileNotFoundError('该地图版本尚未保存或已不可读取')
    graph = _read(available[selected_revision])
    entry = next(row for row in catalog if row['revision'] == selected_revision)
    job = registered.get(selected_revision, {})
    comparison = job.get('comparison') or {}
    changes = []
    for kind in CHANGE_TYPES:
        for row in (comparison.get('details') or {}).get(kind, []):
            if not isinstance(row, dict):
                continue
            obj = row.get('observation') or row
            if not isinstance(obj, dict):
                continue
            aid = obj.get('ann_id', row.get('local_id', ''))
            changes.append({'kind': kind, **_object(aid, obj)})
    needle = query.strip().casefold()
    objects = [_object(aid, obj) for aid, obj in graph['objects'].items() if isinstance(obj, dict)]
    matches = [obj for obj in objects if not needle or needle in obj['name'].casefold() or needle == obj['id']]
    return {'current_revision': current, 'versions': catalog,
            'selected': {**entry, 'sha256': digest_json(graph),
                         'changes_available': bool(comparison), 'summary': comparison.get('summary'),
                         'changes': changes, 'query': query, 'match_count': len(matches),
                         'objects': matches[:100], 'results_partial': len(matches) > 100}}

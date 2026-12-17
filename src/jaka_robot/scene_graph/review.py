"""Human review of immutable local maps. No I/O, inference or robot commands."""
from __future__ import annotations

import copy
import math

from jaka_robot.scene_graph.protocol import digest_json, finite, refresh_stats, PROTECTED_FIELDS
from jaka_robot.scene_graph.names import object_display_name


def object_summary(obj):
    geometry = obj.get('geometry') or {}
    return {'ann_id': obj['ann_id'], 'name': object_display_name(obj, default='未命名物体'),
            'category': obj.get('category'), 'center_world': copy.deepcopy(geometry['center_world']),
            'dimensions_m': [2*v for v in geometry['aabb_half_sizes_world']]}


def _evidence(obj, rows):
    sources = {'source:'+float(row['timestamp']).hex(): row for row in rows}
    result, seen = [], set()
    for sensor in obj.get('geometry', {}).get('sensor_observations', []):
        row = sources.get(sensor.get('source_id'))
        box = sensor.get('bbox_xyxy')
        if (not row or sensor.get('provenance') != 'detection' or row['frame_id'] in seen
                or not isinstance(box, list) or len(box) != 4
                or not all(finite(v) for v in box) or sensor.get('image_size') != [800, 1280]
                or not (0 <= box[0] < box[2] <= 1280 and 0 <= box[1] < box[3] <= 800)):
            continue
        seen.add(row['frame_id'])
        result.append({'frame_id': row['frame_id'], 'rgb_path': row['rgb_path'],
                       'bbox_xyxy': box, 'image_wh': [1280, 800]})
    # Show the newest views first, including stopped arrival frames when available.
    return result[-3:][::-1]


def build_review(base, observed, rows, manifest, *, base_revision=None, missing_assessment=None):
    from incremental_map import _candidate, _overlap, MatchPolicy, validate_incremental_graph
    validate_incremental_graph(base)
    validate_incremental_graph(observed)
    if not rows or len(observed['objects']) > 1000:
        raise ValueError('局部建图候选或采集帧数量不合格')
    policy = MatchPolicy()
    batch_sources = {'source:'+float(row['timestamp']).hex() for row in rows}
    overlap = set()
    ids = sorted(observed['objects'], key=int)
    for pos, aid in enumerate(ids):
        for bid in ids[pos+1:]:
            iou, containment = _overlap(observed['objects'][aid], observed['objects'][bid])
            if iou >= .5 or containment >= .85:
                overlap.update((aid, bid))
    objects = []
    for aid in ids:
        obj = observed['objects'][aid]
        quality = obj['geometry'].get('quality') or {}
        count = int(quality.get('observation_count', 0))
        proven_sources = {s.get('source_id') for s in obj['geometry'].get('sensor_observations', [])
                          if s.get('provenance') == 'detection'} & batch_sources
        if quality.get('observation_ids') is not None:
            proven_sources &= set(quality['observation_ids'])
        count = min(count, len(proven_sources))
        # BoxFusion re-encodes its sensor JPEGs; their byte hashes are not the
        # original capture JPEG hashes. Bind the detection's exact source
        # timestamp to the already checksum-validated whole-route capture.
        evidence = _evidence(obj, rows)
        candidates = []
        for prior in base['objects'].values():
            score, plausible = _candidate(prior, obj, policy)
            distance = math.dist(prior['geometry']['center_world'], obj['geometry']['center_world'])
            # A similarly named distant sign is not a suggested identity.
            if (score is not None or plausible) and distance <= policy.max_local_distance:
                candidates.append({**object_summary(prior), 'distance_m': distance,
                                   'score': score})
        candidates.sort(key=lambda c: (c['score'] is None, -(c['score'] or 0), c['distance_m']))
        warnings = []
        if count < policy.min_observations:
            warnings.append('有效独立观测不足，不能合并')
        if not evidence:
            warnings.append('缺少可核对的现场检测框，不能合并')
        if aid in overlap:
            warnings.append('与其他局部候选包围盒重叠，需核对部件或重复检测')
        objects.append({**object_summary(obj), 'local_id': int(aid), 'observation_count': count,
                        'evidence': evidence, 'candidates': candidates[:5], 'warnings': warnings,
                        'review_group': 'existing' if candidates else 'new', 'default_action': 'hold',
                        'merge_allowed': count >= policy.min_observations and bool(evidence)})
    # Stable within each group. Suggestions are identities to review, never
    # automatic additions or updates, including when a review is regenerated.
    objects.sort(key=lambda obj: (obj['review_group'] == 'existing', obj['local_id']))
    missing = missing_assessment or {'status': 'unavailable', 'objects': [],
                                    'reason': '尚未启用有深度证据的缺失校验'}
    review = {'schema_version': 1, 'task_id': manifest['task_id'],
              'conversation_id': manifest['conversation_id'], 'turn_id': manifest['turn_id'],
              'lineage_id': manifest['lineage_id'], 'coordinate_frame_id': manifest['coordinate_frame_id'],
              'frame_count': len(rows), 'base_revision': base_revision,
              'capture_sha256': digest_json(manifest),
              'base_sha256': digest_json(base), 'local_sha256': digest_json(observed),
              'automatic_removal': False, 'objects': objects,
              'missing_objects': copy.deepcopy(missing['objects']),
              'missing_assessment': {k: copy.deepcopy(v) for k, v in missing.items() if k != 'objects'},
              'existing_objects': [object_summary(base['objects'][aid]) for aid in sorted(base['objects'], key=int)]}
    if manifest.get('update_generation') is not None:
        review['update_generation'] = manifest['update_generation']
    review['review_id'] = digest_json(review)
    return review


def validate_review(review):
    if (not isinstance(review, dict) or review.get('schema_version') != 1
            or review.get('automatic_removal') is not False
            or not isinstance(review.get('objects'), list) or len(review['objects']) > 1000
            or not isinstance(review.get('existing_objects'), list)):
        raise ValueError('人工审核数据格式不合格')
    body = {k: v for k, v in review.items() if k != 'review_id'}
    if review.get('review_id') != digest_json(body):
        raise ValueError('人工审核快照校验失败')
    for collection, field in ((review['objects'], 'local_id'), (review['existing_objects'], 'ann_id')):
        ids = [obj.get(field) for obj in collection]
        if any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
            raise ValueError('审核物体编号无效或重复')
    missing = review.get('missing_objects', [])
    if not isinstance(missing, list) or len(missing) > 1000:
        raise ValueError('缺失审核数据格式不合格')
    ids = [obj.get('ann_id') for obj in missing]
    old_ids = {obj['ann_id'] for obj in review['existing_objects']}
    if (any(type(aid) is not int or aid not in old_ids for aid in ids) or len(ids) != len(set(ids))
            or any(obj.get('merge_allowed') is not False or obj.get('review_group') != 'missing'
                   or not obj.get('evidence') or obj.get('default_action') != 'hold' for obj in missing)):
        raise ValueError('缺失候选必须绑定有证据的旧物体，并保持只读保留')
    return review


def validate_decisions(review, payload):
    validate_review(review)
    if (not isinstance(payload, dict) or set(payload) != {'review_id', 'decisions'}
            or payload.get('review_id') != review['review_id']):
        raise ValueError('局部地图或共享地图版本已变化，请重新打开审核')
    values = payload.get('decisions')
    if not isinstance(values, list) or len(values) != len(review['objects']):
        raise ValueError('必须逐项审核所有候选，未处理项请选择暂不处理')
    local = {obj['local_id']: obj for obj in review['objects']}
    old = {obj['ann_id'] for obj in review['existing_objects']}
    seen, targets, canonical = set(), set(), []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError('无效审核决定')
        aid, action = value.get('local_id'), value.get('action')
        if type(aid) is not int or aid not in local or aid in seen:
            raise ValueError('无效或重复的局部物体编号')
        seen.add(aid)
        if action not in ('new', 'update', 'exclude', 'hold'):
            raise ValueError('只允许新增、更新、排除或暂不处理；不能删除旧物体')
        fields = {'local_id', 'action', 'global_id'} if action == 'update' else {'local_id', 'action'}
        if set(value) != fields:
            raise ValueError('审核决定字段无效')
        if action in ('new', 'update') and local[aid].get('merge_allowed') is not True:
            raise ValueError('证据不足的物体不能通过人工审核绕过校验')
        if action == 'update':
            target = value['global_id']
            if type(target) is not int or target not in old or target in targets:
                raise ValueError('旧物体编号不存在或被多个候选重复匹配')
            targets.add(target)
        canonical.append(copy.deepcopy(value))
    return {'review_id': review['review_id'], 'decisions': sorted(canonical, key=lambda v: v['local_id'])}


def merge_reviewed(base, observed, review, payload, *, base_revision=None, base_archive=None):
    """Only the explicit whitelist enters the merger; rejected parts cannot leak in."""
    from incremental_map import merge_incremental, empty_scene
    from jaka_robot.scene_graph.changes import protect_publication
    selection = validate_decisions(review, payload)
    if (review['base_sha256'] != digest_json(base) or review['base_revision'] != base_revision
            or review['local_sha256'] != digest_json(observed)
            or base.get('coordinate_frame_id') != review['coordinate_frame_id']
            or observed.get('coordinate_frame_id') != review['coordinate_frame_id']):
        raise ValueError('人工审核绑定的地图快照已变化，禁止沿用旧确认')
    chosen = {str(v['local_id']): v for v in selection['decisions'] if v['action'] in ('new', 'update')}
    if not chosen:
        return None  # All excluded/held: retain evidence without publishing an empty version.
    scoped = copy.deepcopy(observed)
    scoped['objects'] = {aid: scoped['objects'][aid] for aid in chosen}
    scoped['doorways'] = {}  # Portal edits require their own review, not implicit side effects.
    for obj in scoped['objects'].values():
        obj.pop('portal_id', None)
        obj.pop('door_role', None)
    scoped['relationships'] = {kind: [r for r in relations
        if all(str((r.get(k) or {}).get('ann_id')) in chosen for k in ('head_obj', 'tail_obj'))]
        for kind, relations in scoped.get('relationships', {}).items()}
    refresh_stats(scoped)
    confirmations = {'matches': {aid: v['global_id'] for aid, v in chosen.items() if v['action'] == 'update'},
                     'new': [int(aid) for aid, v in chosen.items() if v['action'] == 'new']}
    approval_hash = digest_json(selection)
    public, archive, changes = merge_incremental(base, scoped, batch_key='human-review:'+approval_hash,
        coordinate_frame_id=review['coordinate_frame_id'], base_archive=base_archive,
        confirmations=confirmations, restore_archived=False)
    if changes.get('deferred') or changes.get('removed') or changes.get('archived') or changes.get('restored'):
        raise ValueError('所选物体未全部通过合并校验；保留待审核，不发布部分结果')
    expected_updates = set(confirmations['matches'].values())
    if (set(changes['updated']) != expected_updates or len(changes['added']) != len(confirmations['new'])
            or set(changes.get('local_to_global', {})) != set(chosen)):
        raise ValueError('合并结果与人工白名单不一致')
    public, archive = protect_publication(base, public, archive, changes)
    # Unselected old records are preserved in their entirety, not just their names.
    for aid, prior in base['objects'].items():
        if int(aid) not in expected_updates:
            public['objects'][aid] = copy.deepcopy(prior)
        else:
            for key in PROTECTED_FIELDS:
                if key in prior:
                    public['objects'][aid][key] = copy.deepcopy(prior[key])
    public['doorways'] = copy.deepcopy(base.get('doorways', {}))
    if 'manual_object_archive' in base:
        public['manual_object_archive'] = copy.deepcopy(base['manual_object_archive'])
    if not set(base['objects']) <= set(public['objects']) or archive != (base_archive or empty_scene(review['coordinate_frame_id'])):
        raise ValueError('人工审核合并不得删除或归档旧物体')
    public.update(automatic_archival=False, absence_mode='disabled',
                  task_map_review={'review_id': review['review_id'], 'approval_sha256': approval_hash,
                                   'task_id': review['task_id'], 'decisions': selection['decisions']})
    changes.update(automatic_removal=False, absence_mode='disabled', excluded=[v['local_id']
        for v in selection['decisions'] if v['action'] == 'exclude'], held=[v['local_id']
        for v in selection['decisions'] if v['action'] == 'hold'])
    refresh_stats(public)
    return public, archive, changes

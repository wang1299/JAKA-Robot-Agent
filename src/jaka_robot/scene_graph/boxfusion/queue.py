"""SSH intake and serialized adapter for the existing BoxFusion map pipeline.

No GPU work occurs in inventory/receive/status/result or without --execute.
Run with the external BoxFusion repository on PYTHONPATH.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from jaka_robot.scene_graph.protocol import (atomic_json, contained, digest_file, digest_json, identifier,
                               delivery_map, edit_map_object, physical_baseline,
                               validate_capture, validate_scene, validate_camera_geometry, finite)
from jaka_robot.scene_graph.changes import comparison_report, public_comparison
from jaka_robot.scene_graph.review import build_review, validate_review, validate_decisions, merge_reviewed, object_summary
from jaka_robot.scene_graph.boxfusion.build import build_local_map


@contextmanager
def file_lock(path, *, blocking=True):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def locations(root, task_id):
    root = Path(root).resolve()
    aid = identifier(task_id)
    return root/'incoming'/aid, root/'captures'/aid, root/'jobs'/(aid+'.json')


def update_state(root):
    path = Path(root)/'UPDATE_STATE.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'update_generation': None, 'status': 'ready'}


def generation_matches(root, value):
    state = update_state(root)
    return state.get('status') == 'ready' and value.get('update_generation') == state.get('update_generation')


def delivery_original(root):
    state = update_state(root)
    return contained(root, state['original_path']) if state.get('original_path') else Path(root)/'baseline/original.json'


def rollback_result_path(root, request_id):
    folder = Path(root).resolve()/'rollbacks'/identifier(request_id)
    receipt = json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
    path = folder/'result.json'
    if digest_file(path) != receipt['sha256']:
        raise ValueError('回退地图校验失败')
    return path


def manual_object_edit(root, profile_path, payload):
    """Commit one manual edit against the exact delivered map version."""
    from incremental_map import empty_scene
    from map_pipeline import load_profile
    from map_version_store import publish_version, read_current

    required = {'operation', 'request_id', 'ann_id', 'action', 'current_revision', 'current_hash',
                'coordinate_frame_id', 'lineage_id', 'update_generation'}
    if not isinstance(payload, dict) or set(payload) != required or payload['operation'] != 'edit_object':
        raise ValueError('物体编辑请求字段无效')
    rid = identifier(payload['request_id'])
    previous = payload['current_revision']
    for revision in (rid, previous):
        if revision is not None and (not isinstance(revision, str) or len(revision) != 32
                                     or any(c not in '0123456789abcdef' for c in revision)):
            raise ValueError('地图版本标识无效')
    root = Path(root).resolve()
    profile = load_profile(profile_path)
    store = profile['results_dir']
    if not store.resolve().is_relative_to(root):
        raise ValueError('物体编辑必须使用当前专用地图队列')
    frame, lineage = profile['coordinate_frame_id'], profile['verified_base_map_sha256']
    if payload['coordinate_frame_id'] != frame or payload['lineage_id'] != lineage:
        raise ValueError('物体编辑不属于当前地图基线或坐标系')
    folder = root/'rollbacks'/rid  # Shared version-transition transport and receipt storage.
    request_path, receipt_path = folder/'request.json', folder/'receipt.json'
    request_hash = digest_json(payload)
    try:
        with file_lock(root/'worker.lock', blocking=False):
            state = update_state(root)
            if state.get('update_generation') != payload['update_generation']:
                raise ValueError('当前地图分支已变化，请刷新后再操作')
            if request_path.is_file() and digest_json(json.loads(request_path.read_bytes())) != request_hash:
                raise ValueError('同一请求不能修改其他物体')
            if state.get('status') != 'ready' and state.get('manual_edit_request') != rid:
                return {'status': 'busy', 'request_id': rid}
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_bytes())
                if state.get('manual_edit_request') == rid:
                    atomic_json(root/'UPDATE_STATE.json', {**state, 'status': 'ready', 'manual_edit_request': None,
                                'revision': receipt['revision'], 'original_path': str((folder/'result.json').relative_to(root))})
                return receipt

            current = read_current(store)
            committed = bool(current and current['manifest'].get('manual_edit_request_sha256') == request_hash)
            if not committed and (current['revision'] if current else None) != previous:
                raise ValueError('服务器已生成更新的地图版本，请等网页同步后重新选择物体')
            prior_path = root/'deliveries'/(previous+'.json') if previous else root/'baseline/original.json'
            prior = validate_scene(json.loads(prior_path.read_bytes()))
            without_frame = {k:v for k,v in prior.items() if k != 'coordinate_frame_id'}
            if payload['current_hash'] not in (digest_json(prior), digest_json(without_frame)):
                raise ValueError('树莓派与服务器地图内容不一致，请刷新后再操作')
            edited = edit_map_object(prior, payload['ann_id'], payload['action'])
            edited['coordinate_frame_id'] = frame
            for field in ('task_map_review', 'task_map_update_report'):
                edited.pop(field, None)
            public = physical_baseline(edited)
            edited['next_object_id'] = public['next_object_id']
            atomic_json(request_path, payload)
            atomic_json(root/'UPDATE_STATE.json', {**state, 'status': 'syncing', 'manual_edit_request': rid})
            if not committed:
                changes = {'operation': 'edit_object', 'action': payload['action'], 'ann_id': payload['ann_id'],
                           'removed': [payload['ann_id']] if payload['action'] == 'remove' else [],
                           'restored': [payload['ann_id']] if payload['action'] == 'restore' else []}
                archive = current['archive'] if current else empty_scene(frame)
                publish_version(store, public, archive, changes,
                                {'manual_edit_request_sha256': request_hash, 'coordinate_frame_id': frame,
                                 'finished_at': time.time()}, expected_revision=previous)
                current = read_current(store)
            revision = current['revision']
            edited['map_revision'] = revision
            if physical_baseline(edited) != current['public']:
                raise RuntimeError('物体编辑结果与服务器已提交的地图不一致')
            atomic_json(folder/'result.json', edited)
            atomic_json(root/'deliveries'/(revision+'.json'), edited)
            receipt = {'status': 'done', 'operation': 'edit_object', 'request_id': rid,
                       'revision': revision, 'sha256': digest_file(folder/'result.json'),
                       'coordinate_frame_id': frame, 'lineage_id': lineage, 'update_generation': payload['update_generation']}
            atomic_json(receipt_path, receipt)
            atomic_json(root/'UPDATE_STATE.json', {**state, 'status': 'ready', 'manual_edit_request': None,
                        'revision': revision, 'original_path': str((folder/'result.json').relative_to(root))})
            return receipt
    except BlockingIOError:
        return {'status': 'busy', 'request_id': rid}


def rollback(root, profile_path, payload):
    """Append a rollback version, not a destructive reset of the version store.

    The new generation fences every old upload/approval, including late arrivals.
    An immutable request plus publisher proof makes a lost SSH response safe to retry.
    No camera, robot, inference, or GPU operation is used here.
    """
    import map_pipeline
    from map_version_store import publish_version, read_current
    root = Path(root).resolve()
    profile = map_pipeline.load_profile(profile_path)
    for key in ('results_dir', 'base_map'):
        if not profile[key].resolve().is_relative_to(root):
            raise ValueError('回退必须使用当前专用地图队列')
    required = {'request_id', 'target_revision', 'target_hash', 'current_revision',
                'current_hash', 'coordinate_frame_id', 'lineage_id', 'update_generation'}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError('回退请求字段不合格')
    rid = identifier(payload['request_id'])
    if len(rid) != 32 or any(c not in '0123456789abcdef' for c in rid):
        raise ValueError('回退请求标识无效')
    target_revision = payload['target_revision'] or 'baseline'
    for revision in (target_revision, payload['current_revision']):
        if revision not in (None, 'baseline') and (not isinstance(revision, str) or len(revision) != 32
                or any(c not in '0123456789abcdef' for c in revision)):
            raise ValueError('地图版本标识无效')
    if (payload['coordinate_frame_id'] != profile['coordinate_frame_id']
            or payload['lineage_id'] != profile['verified_base_map_sha256']):
        raise ValueError('回退请求不属于已确认的地图基线或坐标系')
    try:
        with file_lock(root/'worker.lock', blocking=False):
            state = update_state(root)
            folder = root/'rollbacks'/rid
            request_path = folder/'request.json'
            request_hash = digest_json(payload)
            if request_path.exists() and digest_json(json.loads(request_path.read_text())) != request_hash:
                raise ValueError('同一回退请求不能更换目标地图')
            if (folder/'receipt.json').exists():
                if state.get('update_generation') != rid:
                    raise ValueError('该回退已被后续回退取代，不能重新启用旧分支')
                if state.get('status') == 'syncing':
                    atomic_json(root/'UPDATE_STATE.json', {**state, 'status': 'ready'})
                return json.loads((folder/'receipt.json').read_text())
            if state.get('update_generation') not in (payload['update_generation'], rid):
                raise ValueError('共享地图已回退到另一分支，请刷新后再操作')
            current = read_current(profile['results_dir'])
            # Only maps already received by this Pi can be rollback targets.
            target_path = root/'baseline/original.json' if target_revision == 'baseline' else root/'deliveries'/(target_revision+'.json')
            target = validate_scene(json.loads(target_path.read_text(encoding='utf-8')))
            without_frame = {k:v for k,v in target.items() if k != 'coordinate_frame_id'}
            if payload['target_hash'] not in (digest_json(target), digest_json(without_frame)):
                raise ValueError('树莓派与服务器的回退目标内容不一致')
            current_path = root/'baseline/original.json' if payload['current_revision'] in (None, 'baseline') else root/'deliveries'/(payload['current_revision']+'.json')
            expected = validate_scene(json.loads(current_path.read_text(encoding='utf-8')))
            if payload['current_hash'] not in (digest_json(expected), digest_json({k:v for k,v in expected.items() if k != 'coordinate_frame_id'})):
                raise ValueError('当前树莓派地图不是服务器已交付的版本')
            proof = (current['manifest'].get('rollback_request') or {}) if current else {}
            committed = proof.get('request_sha256') == request_hash
            if not committed:
                # A server head may be ahead of the idle Pi; it must still be a
                # descendant, never an unrelated externally switched map.
                ancestor = current['revision'] if current else None
                expected_revision = None if payload['current_revision'] == 'baseline' else payload['current_revision']
                seen = set()
                while ancestor != expected_revision:
                    if ancestor is None or ancestor in seen:
                        raise ValueError('服务器地图与树莓派版本链不连续')
                    seen.add(ancestor)
                    manifest_path = profile['results_dir']/'map_versions'/ancestor/'manifest.json'
                    ancestor = json.loads(manifest_path.read_text())['base_revision']
            atomic_json(request_path, payload)
            atomic_json(folder/'original.json', target)
            atomic_json(root/'UPDATE_STATE.json', {'update_generation': rid, 'status': 'syncing',
                        'original_path': (folder/'original.json').relative_to(root).as_posix()})
            if not committed:
                public = physical_baseline(target)
                public.pop('task_map_review', None)
                public.pop('task_map_update_report', None)
                public['task_map_branch'] = {'update_generation': rid, 'rollback_to': target_revision}
                # Deleted-on-rollback IDs stay reserved across the entire history.
                if current:
                    public['next_object_id'] = max(public['next_object_id'],
                        int(current['public'].get('next_object_id', 1)),
                        max((int(a) for g in (current['public'], current['archive']) for a in g['objects']), default=0)+1)
                from incremental_map import empty_scene
                archive = empty_scene(profile['coordinate_frame_id'])
                if target_revision != 'baseline':
                    archive = json.loads((profile['results_dir']/'map_versions'/target_revision/'zmq_scene_graph.archive.json').read_text())
                publish_version(profile['results_dir'], public, archive,
                    {'operation': 'rollback', 'rollback_to': target_revision},
                    {'rollback_request': {'request_sha256': request_hash, **payload},
                     'coordinate_frame_id': profile['coordinate_frame_id'], 'finished_at': time.time()},
                    expected_revision=current['revision'] if current else None)
                current = read_current(profile['results_dir'])
            result = delivery_map(current['public'], target)
            atomic_json(folder/'result.json', result)
            atomic_json(root/'deliveries'/(current['revision']+'.json'), result)
            # The state is the admission fence; old jobs are retained, not erased.
            for path in (root/'jobs').glob('*.json'):
                job = json.loads(path.read_text())
                if job.get('status') in ('queued', 'building', 'awaiting_review', 'merging') and job.get('update_generation') != rid:
                    job.update(status='retained', error='地图已回退；旧分支数据保留，不自动合入')
                    atomic_json(path, job)
            receipt = {'status': 'done', 'request_id': rid, 'update_generation': rid,
                       'revision': current['revision'], 'rollback_to': target_revision,
                       'sha256': digest_file(folder/'result.json'),
                       'coordinate_frame_id': payload['coordinate_frame_id'], 'lineage_id': payload['lineage_id']}
            atomic_json(folder/'receipt.json', receipt)
            atomic_json(root/'UPDATE_STATE.json', {'update_generation': rid, 'status': 'ready',
                        'revision': current['revision'], 'original_path': (folder/'original.json').relative_to(root).as_posix()})
            return receipt
    except BlockingIOError:
        return {'status': 'busy', 'request_id': rid}


def inventory(root, task_id):
    staging, complete, _ = locations(root, task_id)
    folder = complete if complete.exists() else staging
    manifest_path = folder/'capture_manifest.json'
    hashes = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for name in manifest.get('file_sha256', {}):
            path = contained(folder, name)
            if path.is_file():
                hashes[name] = digest_file(path)
    return {'file_sha256': hashes}


def receive(root, task_id, stream):
    staging, complete, receipt_path = locations(root, task_id)
    with file_lock(Path(root)/'locks'/(identifier(task_id)+'.lock')):
        folder = complete if complete.exists() else staging
        folder.mkdir(parents=True, exist_ok=True)
        seen = set()
        manifest = None
        total = 0
        with tarfile.open(fileobj=stream, mode='r|') as archive:
            for item in archive:
                if not item.isfile() or item.name in seen:
                    raise ValueError('only distinct regular files are accepted')
                seen.add(item.name)
                if manifest is None and item.name != 'capture_manifest.json':
                    raise ValueError('manifest must be the first upload entry')
                allowed = {'capture_manifest.json'} | set(manifest.get('file_sha256', {})) if manifest else {'capture_manifest.json'}
                if item.name not in allowed or item.size > 64*1024**2:
                    raise ValueError('unexpected/oversized upload file')
                total += item.size
                if total > 2*1024**3 or shutil.disk_usage(folder).free < item.size+100*1024**2:
                    raise ValueError('upload size/disk reserve limit reached')
                destination = contained(folder, item.name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix+'.part')
                extracted = archive.extractfile(item)
                try:
                    with temporary.open('wb') as output:
                        shutil.copyfileobj(extracted, output, 1024*1024)
                        output.flush()
                        os.fsync(output.fileno())
                    if item.name == 'capture_manifest.json':
                        manifest = json.loads(temporary.read_text(encoding='utf-8'))
                        if manifest.get('task_id') != task_id or manifest.get('task_status') != 'succeeded':
                            raise ValueError('task identity/status mismatch')
                        if destination.exists() and digest_json(json.loads(destination.read_text(encoding='utf-8'))) != digest_json(manifest):
                            raise ValueError('task ID was reused with different capture data')
                    elif digest_file(temporary) != manifest['file_sha256'][item.name]:
                        raise ValueError('uploaded file checksum mismatch')
                    if complete.exists() and destination.exists():
                        if digest_file(destination) != digest_file(temporary):
                            raise ValueError('completed captures are immutable')
                    else:
                        os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
        manifest, rows = validate_capture(folder)
        # A reviewed upload must not be auto-ingested by map_pipeline.run's
        # legacy CAPTURE_COMPLETE watcher. Only this worker may process it.
        atomic_json(folder/'HUMAN_REVIEW_CAPTURE_COMPLETE.json', {
            'schema_version': 1, 'metadata_sha256': manifest['file_sha256']['metadata.jsonl'],
            'frame_ids': None, 'coordinate_frame_id': manifest['coordinate_frame_id']})
        if not complete.exists():
            complete.parent.mkdir(parents=True, exist_ok=True)
            os.rename(staging, complete)
        with file_lock(Path(root)/'worker.lock'):
            if not receipt_path.exists():
                eligible = generation_matches(root, manifest)
                atomic_json(receipt_path, {'task_id': task_id, 'status': 'queued' if eligible else 'retained',
                        'created_at': time.time(), 'received_at': time.time(),
                        'captured_at': rows[0]['timestamp'], 'capture': str(complete),
                        'update_generation': manifest.get('update_generation'),
                        'error': None if eligible else '地图已回退；旧分支数据保留，不自动合入',
                        'lineage_id': manifest['lineage_id'], 'coordinate_frame_id': manifest['coordinate_frame_id']})
        return status(root, task_id)


def status(root, task_id):
    _, _, receipt = locations(root, task_id)
    return json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else {'status': 'missing'}


def result_path(root, task_id):
    receipt = status(root, task_id)
    if receipt.get('status') != 'done':
        raise ValueError('map result is not complete')
    path = Path(receipt['result_path']).resolve()
    if not path.is_relative_to(Path(root).resolve()) or digest_file(path) != receipt['sha256']:
        raise ValueError('result path/checksum validation failed')
    return path


def review_path(root, task_id, review_id=None):
    job = status(root, task_id)
    if job.get('status') != 'awaiting_review' and review_id is None:
        raise ValueError('本任务尚无等待确认的局部地图')
    selected = identifier(review_id or job['review_id'])
    path = Path(root).resolve()/'reviews'/identifier(task_id)/(selected+'.json')
    if review_id is None and digest_file(path) != job.get('review_sha256'):
        raise ValueError('局部地图审核文件校验失败')
    review = validate_review(json.loads(path.read_text(encoding='utf-8')))
    if review['review_id'] != selected or review['task_id'] != task_id:
        raise ValueError('审核快照不属于本任务')
    return path


def _latest_base(root, profile):
    from map_version_store import read_current
    current = read_current(profile['results_dir'])
    base = current['public'] if current else json.loads(profile['base_map'].read_text(encoding='utf-8'))
    return base, current


def _stage_review(root, profile, job, observed, manifest, rows):
    base, current = _latest_base(root, profile)
    review = build_review(base, observed, rows, manifest,
                          base_revision=current['revision'] if current else None,
                          missing_assessment=review_missing_objects(root, profile, job, base, observed, manifest, rows))
    path = root/'reviews'/job['task_id']/(review['review_id']+'.json')
    if path.exists() and digest_json(json.loads(path.read_text(encoding='utf-8'))) != digest_json(review):
        raise ValueError('不可变审核快照发生变化')
    if not path.exists():
        atomic_json(path, review)
    atomic_json(path.parent/'review.json', review)  # convenient current diagnostic copy, not an authority
    job.update(status='awaiting_review', review_id=review['review_id'], review_sha256=digest_file(path),
               base_revision=review['base_revision'], review_base_sha256=review['base_sha256'],
               review_layout_version=2, approval_sha256=None, error=None)
    atomic_json(root/'jobs'/(job['task_id']+'.json'), job)
    return review


def approve(root, task_id, payload):
    """Persist explicit decisions; the worker merges later, without repeating GPU work."""
    root = Path(root).resolve()
    with file_lock(root/'worker.lock'):
        job = status(root, task_id)
        if not generation_matches(root, job):
            raise ValueError('地图已回退，旧分支审核不能合入当前地图')
        path = root/'reviews'/identifier(task_id)/(identifier(job.get('review_id'))+'.json')
        if not path.is_file():
            raise ValueError('本任务没有可审核的局部地图')
        review = validate_review(json.loads(path.read_text(encoding='utf-8')))
        selection = validate_decisions(review, payload)
        identity = digest_json(selection)
        if job.get('status') in ('merging', 'done', 'no_change'):
            if job.get('approval_sha256') == identity:
                return job  # A lost SSH response/double click must not publish twice.
            raise ValueError('本任务已经确认，不能改用另一组审核决定')
        if (job.get('status') != 'awaiting_review' or digest_file(path) != job.get('review_sha256')
                or job.get('review_id') != review['review_id']):
            raise ValueError('本任务不处于待审核状态')
        if (job.get('coordinate_frame_id') != review['coordinate_frame_id']
                or job.get('lineage_id') != review['lineage_id']):
            raise ValueError('审核地图不属于当前任务坐标系或基线')
        atomic_json(path.parent/('approval-'+identity+'.json'), selection)
        job.update(status='merging', approval_sha256=identity, approved_at=time.time(), error=None)
        atomic_json(root/'jobs'/(job['task_id']+'.json'), job)
        return job


def _deliver_reviewed(root, profile, job, current):
    graph = current['public']
    approval = graph.get('task_map_review') or {}
    if (approval.get('task_id') != job['task_id'] or approval.get('review_id') != job.get('review_id')
            or approval.get('approval_sha256') != job.get('approval_sha256') or not job.get('approval_sha256')):
        return False
    original = json.loads(delivery_original(root).read_text(encoding='utf-8'))
    graph = validate_scene(delivery_map(graph, original))
    path = root/'deliveries'/(current['revision']+'.json')
    if path.exists() and digest_json(json.loads(path.read_text(encoding='utf-8'))) != digest_json(graph):
        raise ValueError('已发布的审核地图不可修改')
    if not path.exists():
        atomic_json(path, graph)
    job.update(status='done', revision=current['revision'], parent_revision=current['manifest'].get('base_revision'),
               result_path=str(path), sha256=digest_file(path), error=None,
               comparison=public_comparison(graph['task_map_update_report']))
    atomic_json(root/'jobs'/(job['task_id']+'.json'), job)
    return True


def _recover_receipt(root, job, batch, profile):
    from map_version_store import read_current
    import update_map
    done_path = batch/'DONE.json'
    if not done_path.exists() and (batch/'RUNNING').exists():
        current = read_current(profile['results_dir'])
        if current and current['manifest'].get('batch_id') == batch.name:
            update_map._recover_committed(profile['results_dir'], batch)
        else:
            raise ValueError('建图进程曾中断且无已提交版本；保留批次等待人工检查，不重复启动GPU推理')
    if not done_path.exists():
        return False
    done = json.loads(done_path.read_text(encoding='utf-8'))
    if done.get('status') != 'DONE':
        raise ValueError('invalid pipeline completion receipt')
    published = Path(done['published_json']).resolve()
    if not published.is_relative_to(Path(root).resolve()):
        raise ValueError('pipeline result escaped dedicated map store')
    graph = validate_scene(json.loads(published.read_text(encoding='utf-8')))
    if graph.get('coordinate_frame_id') != job['coordinate_frame_id']:
        raise ValueError('result SLAM frame mismatch')
    # The canonical BoxFusion map contains only real boxes. Restore virtual
    # navigation points in an immutable delivery, never in the merger's input.
    original = json.loads((Path(root)/'baseline'/'original.json').read_text(encoding='utf-8'))
    graph = delivery_map(graph, original)
    delivery = Path(root)/'deliveries'/(done['map_revision']+'.json')
    if delivery.exists() and digest_json(json.loads(delivery.read_text(encoding='utf-8'))) != digest_json(graph):
        raise ValueError('immutable delivery map changed')
    if not delivery.exists():
        atomic_json(delivery, graph)
    job.update(status='done', result_path=str(delivery), sha256=digest_file(delivery),
               revision=done['map_revision'], parent_revision=done.get('base_revision'), error=None,
               comparison=public_comparison(graph.get('task_map_update_report')))
    atomic_json(Path(root)/'jobs'/(job['task_id']+'.json'), job)
    return True


def visibility_template(profile):
    """Absence needs an explicit verified camera contract, not just missing detections."""
    mode = profile.get('absence_mode', 'disabled')
    if mode == 'disabled':
        return None
    if mode not in ('audit', 'archive') or not profile.get('visibility_config'):
        raise ValueError('verified visibility_config required for whole-route absence checks')
    from map_visibility import CameraContract
    data = json.loads(profile['visibility_config'].read_text(encoding='utf-8'))
    contract = CameraContract.from_dict(data)
    if (contract.coordinate_frame_id != profile.get('coordinate_frame_id')
            or (contract.width, contract.height, contract.depth_scale) != (1280, 800, 1000.)
            or not os.getenv("JAKA_HEAD_CAM_SN", "").strip()
            or data.get('camera_serial') != os.environ["JAKA_HEAD_CAM_SN"].strip()
            or not data.get('calibration_profile_id')):
        raise ValueError('visibility contract differs from the verified task camera/frame')
    return data


def capture_profile(root, profile, manifest):
    """Immutable per-batch intrinsics; never rewrite the old-map YAML template."""
    import yaml
    validate_camera_geometry(manifest)
    config = yaml.safe_load(profile['config'].read_text(encoding='utf-8'))
    if not isinstance(config, dict) or not isinstance(config.get('cam'), dict):
        raise ValueError('BoxFusion template has no camera configuration')
    k = manifest['effective_intrinsics_k']
    config['cam'].update(H=800, W=1280, png_depth_scale=1000,
                         fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2])
    identity = digest_json({'config': config, 'profile': manifest['calibration_profile_id']})
    path = Path(root)/'configs'/(identity+'.yaml')
    if path.exists():
        if yaml.safe_load(path.read_text(encoding='utf-8')) != config:
            raise ValueError('immutable batch camera config was modified')
    else:
        # JSON is a valid YAML document and supports our existing atomic writer.
        atomic_json(path, config)
    result = dict(profile)
    result['config'] = path
    visibility = visibility_template(profile)
    if visibility is not None:
        if (manifest.get('calibration_verified') is not True
                or manifest.get('coordinate_frame_verified') is not True
                or manifest['coordinate_frame_id'] != visibility['coordinate_frame_id']
                or manifest['calibration_profile_id'] != visibility['calibration_profile_id']
                or manifest['camera_serial'] != visibility['camera_serial']):
            raise ValueError('capture does not match the verified absence camera contract')
        # Measured batch K is authoritative for both inference and projection.
        # Verification of rectification/registration/range is NEVER inferred here.
        visibility = dict(visibility, intrinsic=k)
        from map_visibility import CameraContract, validate_boxfusion_camera
        contract = CameraContract.from_dict(visibility)
        validate_boxfusion_camera(contract, path)
        visibility_path = Path(root)/'configs'/(digest_json(visibility)+'.visibility.json')
        if visibility_path.exists():
            if digest_json(json.loads(visibility_path.read_text(encoding='utf-8'))) != digest_json(visibility):
                raise ValueError('immutable batch visibility config was modified')
        else:
            atomic_json(visibility_path, visibility)
        result['visibility_config'] = visibility_path
    return result


def review_missing_objects(root, profile, job, base, observed, manifest, rows):
    """Read-only absence evidence; never change the public map or enable archival.

    Only independently verified camera contracts can produce missing cards.
    An unseen/occluded object or a model miss is not negative evidence.
    """
    if not profile.get('visibility_config'):
        return {'status': 'unavailable', 'objects': [], 'reason': '尚未配置缺失观测校验'}
    try:
        audit_profile = capture_profile(root, dict(profile, absence_mode='audit'), manifest)
    except (OSError, ValueError, TypeError):
        return {'status': 'unavailable', 'objects': [],
                'reason': '缺失判断所需的深度配准、去畸变及坐标校验尚未确认'}
    from types import SimpleNamespace
    import itertools
    import numpy as np
    from map_visibility import CameraContract, load_depth_frames, apply_visibility
    from incremental_map import empty_scene
    data = json.loads(audit_profile['visibility_config'].read_text(encoding='utf-8'))
    contract = CameraContract.from_dict(data)
    batch = SimpleNamespace(frames=[SimpleNamespace(
        depth_path=contained(job['capture'], row['depth_path']),
        pose_4x4=row['pose_4x4'], timestamp=row['timestamp']) for row in rows])
    public = copy.deepcopy(base)
    # Do not recycle historical votes into this task's evidence cards.
    public.pop('absence_evidence', None)
    key = 'review-absence:'+digest_json(manifest)
    public['applied_batches'] = {key: {}}
    audited, _, changes = apply_visibility(public, empty_scene(contract.coordinate_frame_id),
        {'batch_key': key, 'matched': {}, 'restored': [], 'unchanged': []}, base=base,
        observations=observed, frames=load_depth_frames(batch, contract), contract=contract, mode='audit')
    by_time = {row['timestamp']: row for row in rows}
    missing = []
    for aid in changes['archive_candidates']:
        obj = base['objects'][str(aid)]
        state = audited['absence_evidence'][str(aid)]
        evidence = []
        for vote in state['votes'][-3:]:
            row = by_time[vote['timestamp']]
            center = np.asarray(obj['geometry']['center_world'])
            half = np.asarray(obj['geometry']['aabb_half_sizes_world'])
            corners = center+np.asarray(list(itertools.product((-1, 1), repeat=3)))*half
            pose = np.asarray(row['pose_4x4'])
            camera = (corners-pose[:3, 3])@pose[:3, :3]
            uv = (camera@np.asarray(contract.intrinsic).T)[:, :2]/camera[:, 2:3]
            box = [*uv.min(axis=0).tolist(), *uv.max(axis=0).tolist()]
            evidence.append({'frame_id': row['frame_id'], 'rgb_path': row['rgb_path'],
                             'bbox_xyxy': box, 'image_wh': [1280, 800],
                             'evidence_kind': 'old_projection'})
        missing.append({**object_summary(obj), 'review_group': 'missing',
                        'default_action': 'hold', 'merge_allowed': False, 'evidence': evidence,
                        'observation_count': len(state['votes']),
                        'reason': '多视点深度显示旧位置为空，需人工核实；本版仍保留旧记录'})
    return {'status': 'checked', 'objects': missing}


def select_worker_job(jobs, base, current):
    """Reviews are parked, not a FIFO barrier. Only approved merges publish."""
    approved = [j for j in jobs if j['status'] == 'merging']
    if approved:
        return min(approved, key=lambda j: (j.get('approved_at', j['created_at']), j['task_id']))
    builds = [j for j in jobs if j['status'] in ('queued', 'building')]
    if builds:
        return min(builds, key=lambda j: (j.get('received_at', j['created_at']), j['task_id']))
    # Refresh stale reviews against the latest map without GPU replay or reuse
    # of old approvals. Fresh waiting reviews consume no worker slot.
    revision = current['revision'] if current else None
    base_hash = digest_json(base) if base is not None else None
    stale = [j for j in jobs if j['status'] == 'awaiting_review'
             and (j.get('base_revision') != revision or j.get('review_base_sha256') != base_hash
                  or j.get('review_layout_version') != 2)]
    return min(stale, key=lambda j: (j['created_at'], j['task_id'])) if stale else None


def process_one(root, profile_path, *, execute=False):
    import map_pipeline
    import update_map
    from map_version_store import read_current
    root = Path(root).resolve()
    # This reviewed workflow is strictly additive: no automatic absence archival.
    profile = dict(map_pipeline.load_profile(profile_path), absence_mode='disabled')
    # Prevent this adapter from accidentally using the old July experiment queue.
    for key in ('captures', 'batches', 'results_dir', 'output_root', 'base_map'):
        if not profile[key] or not profile[key].is_relative_to(root):
            raise ValueError('task updater requires dedicated paths under its queue root: '+key)
    # The template's legacy K is not used for inference. Check the explicit
    # visibility attestation here, then run the full doctor on the immutable
    # per-batch RGB-D/visibility configs before submitting a READY batch.
    template_profile = dict(profile, absence_mode='disabled')
    problems = map_pipeline.doctor(template_profile)
    try:
        visibility_template(profile)
    except (OSError, ValueError, TypeError) as exc:
        problems.append('whole-route absence configuration: '+str(exc))
    if profile['config'].is_file():
        import yaml
        camera = (yaml.safe_load(profile['config'].read_text(encoding='utf-8')) or {}).get('cam', {})
        # Intrinsics are supplied by the verified capture, not this legacy template.
        expected = {'H':800, 'W':1280, 'png_depth_scale':1000}
        if any(not finite(camera.get(k)) or abs(camera[k]-v) > .01 for k,v in expected.items()):
            problems.append('BoxFusion dimensions/depth settings differ from the RGB-D contract')
    if not profile.get('verified_base_map_sha256'):
        problems.append('verify the Raspberry Pi base map hash before enabling the worker')
    # A base map is supplied by the first fully verified Pi capture, not an experiment file.
    missing_base = 'select an existing base map; worker never initializes an empty map implicitly'
    problems = [p for p in problems if p != missing_base]
    if not execute or problems:
        return {'status': 'blocked' if problems else 'check', 'problems': problems}
    jobs = [json.loads(p.read_text(encoding='utf-8')) for p in (root/'jobs').glob('*.json')]
    jobs = [j for j in jobs if j['status'] in ('queued', 'building', 'awaiting_review', 'merging')
            and generation_matches(root, j)]
    base, current = _latest_base(root, profile) if profile['base_map'].exists() else (None, None)
    job = select_worker_job(jobs, base, current)
    if job is None:
        return {'status': 'idle', 'awaiting_review_count': sum(j['status'] == 'awaiting_review' for j in jobs)}
    min_free = profile.get('minimum_free_gpu_mib')
    if min_free and job['status'] in ('queued', 'building'):
        # A shared GPU can lack room even when its compute utilization is zero.
        try:
            free = int(subprocess.check_output(
                ['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                 '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                text=True, timeout=4).strip())
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return {'status': 'waiting_gpu', 'reason': str(exc), 'task_id': job['task_id']}
        if free < min_free:
            return {'status': 'waiting_gpu', 'task_id': job['task_id'],
                    'free_mib': free, 'required_mib': min_free}
    receipt = root/'jobs'/(job['task_id']+'.json')
    try:
        manifest, rows = validate_capture(job['capture'])
        if (manifest['coordinate_frame_id'] != profile['coordinate_frame_id']
                or manifest['lineage_id'] != profile['verified_base_map_sha256']):
            raise ValueError('capture does not belong to the verified map lineage/frame')
        with file_lock(root/'worker.lock'):
            # A second worker or an approval request may have changed the job
            # while we waited for the lock. Never overwrite a newer approval.
            job = json.loads(receipt.read_text(encoding='utf-8'))
            if job['status'] not in ('queued', 'building', 'awaiting_review', 'merging'):
                return {'status': job['status'], 'task_id': job['task_id']}
            if not generation_matches(root, job) or not generation_matches(root, manifest):
                job.update(status='retained', error='地图已回退；旧分支数据保留，不自动合入')
                atomic_json(receipt, job)
                return {'status': 'retained', 'task_id': job['task_id']}
            current = read_current(profile['results_dir'])
            baseline_path = profile['base_map']
            identity_path = root/'baseline'/'identity.json'
            if current is None and not baseline_path.exists():
                base = validate_scene(json.loads((Path(job['capture'])/'base_map.json').read_text(encoding='utf-8')))
                original = copy.deepcopy(base)
                original.pop('coordinate_frame_id', None)
                # Older maps omit this field; a verified base may also already contain it.
                if profile['verified_base_map_sha256'] not in (digest_json(base), digest_json(original)):
                    raise ValueError('first capture is not the verified Raspberry Pi baseline')
                atomic_json(root/'baseline'/'original.json', base)
                atomic_json(baseline_path, physical_baseline(base))
                atomic_json(identity_path, {'lineage_id': manifest['lineage_id'], 'base_hash': digest_json(base)})
            if not identity_path.exists() or json.loads(identity_path.read_text(encoding='utf-8'))['lineage_id'] != manifest['lineage_id']:
                raise ValueError('server map lineage changed')
            batch_profile = capture_profile(root, profile, manifest)
            batch_problems = [p for p in map_pipeline.doctor(batch_profile) if p != missing_base]
            if batch_problems:
                raise ValueError('batch map-update checks: '+'; '.join(batch_problems))
            if current and _deliver_reviewed(root, profile, job, current):
                return {'status': 'done', 'task_id': job['task_id']}
            # Do NOT submit a READY batch to the general auto-merging pipeline.
            # Only its existing inference adapter/argument builder is reused.
            output = root/'local_maps'/job['task_id']
            if job['status'] in ('queued', 'building'):
                job.update(status='building', local_map=str(output), error=None)
                atomic_json(receipt, job)
                with map_pipeline._publisher_lock(profile['results_dir']/'.pipeline-worker'):
                    observed = build_local_map(map_pipeline._batch_args(batch_profile, Path(job['capture'])),
                                               job['capture'], output, manifest)
                validate_capture(job['capture'])  # Detect source changes during inference.
                _stage_review(root, profile, job, observed, manifest, rows)
                return {'status': 'awaiting_review', 'task_id': job['task_id']}
            observed = build_local_map(map_pipeline._batch_args(batch_profile, Path(job['capture'])),
                                       job['capture'], output, manifest)  # sealed result, no GPU replay
            review = validate_review(json.loads((root/'reviews'/job['task_id']/(job['review_id']+'.json')).read_text(encoding='utf-8')))
            if review.get('capture_sha256') != digest_json(manifest):
                raise ValueError('采集数据与人工审核快照不一致')
            base, current = _latest_base(root, profile)
            legacy_hashes = {}
            if current is None:
                legacy_hashes[str(baseline_path)] = digest_file(baseline_path)
                if digest_json(json.loads(baseline_path.read_text(encoding='utf-8'))) != digest_json(base):
                    raise ValueError('共享基线文件在读取时发生变化')
            if (review['base_sha256'] != digest_json(base)
                    or review['base_revision'] != (current['revision'] if current else None)
                    or (job['status'] == 'awaiting_review'
                        and (job.get('review_layout_version') != 2
                             or job.get('review_base_sha256') != review['base_sha256']))):
                _stage_review(root, profile, job, observed, manifest, rows)
                job['error'] = '共享地图已变化，请重新审核；旧确认未执行'
                atomic_json(receipt, job)
                return {'status': 'awaiting_review', 'task_id': job['task_id']}
            if job['status'] == 'awaiting_review':
                return {'status': 'awaiting_review', 'task_id': job['task_id']}
            selection = json.loads((root/'reviews'/job['task_id']/('approval-'+job['approval_sha256']+'.json')).read_text(encoding='utf-8'))
            if digest_json(selection) != job['approval_sha256']:
                raise ValueError('人工确认决定的校验值不一致')
            result = merge_reviewed(base, observed, review, selection,
                base_revision=current['revision'] if current else None,
                base_archive=current['archive'] if current else None)
            if result is None:
                job.update(status='no_change', error=None)
                atomic_json(receipt, job)
                return {'status': 'no_change', 'task_id': job['task_id']}
            public, archive, changes = result
            initial = json.loads((root/'baseline'/'original.json').read_text(encoding='utf-8'))
            report = comparison_report(base, public, archive, changes, frame_count=len(rows), initial=initial)
            report.update(local_object_count=len(observed['objects']),
                          excluded_local_ids=changes['excluded'], held_local_ids=changes['held'])
            public['task_map_update_report'] = report
            run_manifest = {'status': 'DONE', 'run_id': job['task_id'], 'batch_id': job['task_id'],
                'batch_root': str(Path(job['capture']).resolve()), 'frame_count': len(rows), 'every_nth_frame': 1,
                'base_revision': review['base_revision'], 'coordinate_frame_id': manifest['coordinate_frame_id'],
                'review_id': review['review_id'], 'approval_sha256': job['approval_sha256'],
                'finished_at': time.time(), 'task_map_update_summary': public_comparison(report)}
            # Publisher's compare-and-swap also checks the base did not change
            # after review and before committing this exact selected version.
            with map_pipeline._publisher_lock(profile['results_dir']/'.pipeline-worker'):
                update_map.publish_version(profile['results_dir'], validate_scene(public), archive, changes,
                    run_manifest, expected_revision=review['base_revision'],
                    legacy_hashes=legacy_hashes)
            current = read_current(profile['results_dir'])
            if not current or not _deliver_reviewed(root, profile, job, current):
                raise ValueError('已确认地图发布回执不一致')
        return {'status': 'done', 'task_id': job['task_id']}
    except Exception as exc:
        # A commit is authoritative even if delivery/status writing was interrupted.
        committed = False
        try:
            current = read_current(profile['results_dir'])
            proof = (current['public'].get('task_map_review') or {}) if current else {}
            committed = bool(job.get('approval_sha256') and proof.get('task_id') == job['task_id']
                and proof.get('review_id') == job.get('review_id')
                and proof.get('approval_sha256') == job['approval_sha256'])
            if current and _deliver_reviewed(root, profile, job, current):
                return {'status': 'done', 'task_id': job['task_id']}
        except Exception:
            pass
        if committed:
            job.update(status='merging', error='审核地图已发布，等待修复下载回执：'+str(exc))
        elif job.get('status') == 'merging':
            job.update(status='awaiting_review', approval_sha256=None, error='合并未发布，请复核后重新确认：'+str(exc))
        else:
            job.update(status='failed', error=str(exc))
        atomic_json(receipt, job)
        return {'status': job['status'], 'task_id': job['task_id'], 'error': str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['inventory', 'receive', 'status', 'review', 'approve', 'result', 'worker', 'rollback', 'rollback-result'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--task-id')
    parser.add_argument('--review-id')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.operation == 'worker':
        if args.profile is None:
            parser.error('--profile is required for worker')
        while True:
            report = process_one(args.root, args.profile, execute=args.execute)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if not args.watch:
                return
            time.sleep(2 if report['status'] in ('done', 'idle') else 15)
    else:
        if args.operation == 'rollback':
            if args.profile is None:
                parser.error('--profile is required for rollback')
            try:
                data = sys.stdin.buffer.read(1024*1024+1)
                if len(data) > 1024*1024:
                    raise ValueError('回退请求过大')
                payload = json.loads(data)
                if isinstance(payload, dict) and payload.get('operation') == 'edit_object':
                    try:
                        value = manual_object_edit(args.root, args.profile, payload)
                    except ValueError as exc:
                        if update_state(args.root).get('manual_edit_request') == payload.get('request_id'):
                            raise RuntimeError('物体编辑已开始，需要继续同步') from exc
                        value = {'status': 'rejected', 'request_id': payload.get('request_id'), 'error': str(exc)}
                else:
                    value = rollback(args.root, args.profile, payload)
            except (ValueError, OSError) as exc:
                value = {'status': 'failed', 'error': str(exc)}
            print(json.dumps(value, ensure_ascii=False))
            return
        identifier(args.task_id)
        if args.operation in ('result', 'review', 'rollback-result'):
            path = (rollback_result_path(args.root, args.task_id) if args.operation == 'rollback-result' else
                    result_path(args.root, args.task_id) if args.operation == 'result' else review_path(args.root, args.task_id, args.review_id))
            with path.open('rb') as stream:
                shutil.copyfileobj(stream, sys.stdout.buffer)
            return
        try:
            data = sys.stdin.buffer.read(1024*1024+1) if args.operation == 'approve' else None
            if data is not None and len(data) > 1024*1024:
                raise ValueError('审核确认请求过大')
            value = (approve(args.root, args.task_id, json.loads(data)) if args.operation == 'approve'
                     else receive(args.root, args.task_id, sys.stdin.buffer) if args.operation == 'receive'
                     else inventory(args.root, args.task_id) if args.operation == 'inventory'
                     else status(args.root, args.task_id))
        except ValueError as exc:
            value = {'status': 'failed', 'error': str(exc)}
        print(json.dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()

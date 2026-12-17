"""Whole-route change receipts and reversible-archival publication safeguards.

No camera, robot, network or inference work occurs in this module.
"""
from __future__ import annotations

import copy
import math

from jaka_robot.scene_graph.protocol import (PROTECTED_FIELDS, digest_json, finite,
                               is_navigation_waypoint, preserve_annotations, validate_pose)
from jaka_robot.scene_graph.names import object_display_name


def checked_archivals(base, public, archive, changes):
    """Never let preservation silently resurrect a proven, reversible archival."""
    ids = changes.get('archived', [])
    if not isinstance(ids, list) or any(type(i) is not int for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('invalid archival change set')
    if not ids:
        return set()
    if changes.get('absence_mode') != 'archive' or public.get('automatic_archival') is not True:
        raise ValueError('archival requires depth-evidence archive mode')
    portal_members = {str(i) for portal in base.get('doorways', {}).values()
                      for field in ('member_ids', 'leaf_ids', 'frame_ids', 'opening_evidence_ids')
                      for i in portal.get(field, [])}
    result = set()
    for aid in ids:
        gid = str(aid)
        old = base['objects'].get(gid)
        obj = archive.get('objects', {}).get(gid, {})
        record = obj.get('archive_record', {})
        state = public.get('absence_evidence', {}).get(gid, {})
        audit = changes.get('visibility', {}).get(gid, {})
        non_solid = any(word in str({k: old.get(k) for k in
                       ('category', 'material', 'description', 'function', 'func_desc')}).lower()
                        for word in ('glass', 'mirror', 'transparent', 'reflective', 'window', 'door',
                                     'opening', '玻璃', '镜', '透明', '反光', '窗', '门')) if old else True
        if (old is None or gid in public['objects'] or gid in portal_members
                or non_solid or is_navigation_waypoint(old) or old.get('portal_id') or old.get('door_role')
                or record.get('reason') != 'verified_absence' or state.get('status') != 'archived'
                or state.get('last_classification') != 'free'
                or record.get('batch_key') != changes.get('batch_key')
                or not audit.get('frames') or audit['frames'][-1].get('status') != 'free'):
            raise ValueError('archival lacks a valid reversible depth-evidence record: '+gid)
        votes = record.get('votes', [])
        if len(votes) < 3 or votes != state.get('votes'):
            raise ValueError('archival needs three independent views: '+gid)
        sources = set()
        for i, vote in enumerate(votes):
            if (vote.get('status') != 'free' or vote.get('valid_fraction') != 1.
                    or vote.get('free_fraction') != 1. or not finite(vote.get('timestamp'))
                    or not vote.get('source_id') or vote['source_id'] in sources
                    or vote.get('contract_signature') != state.get('contract_signature')):
                raise ValueError('invalid independent absence vote: '+gid)
            validate_pose(vote.get('pose'))
            sources.add(vote['source_id'])
            for prior in votes[:i]:
                distance = math.dist([r[3] for r in vote['pose'][:3]],
                                     [r[3] for r in prior['pose'][:3]])
                if distance < .15 or vote['timestamp']-prior['timestamp'] < 1.:
                    raise ValueError('absence votes are not independent: '+gid)
        if (votes[-1]['timestamp']-votes[0]['timestamp'] < 2.
                or record.get('last_evidence_timestamp') != votes[-1]['timestamp']
                or digest_json(record.get('original_object')) != digest_json(old)):
            raise ValueError('archival original object/evidence was changed: '+gid)
        result.add(gid)
    return result


def protect_publication(base, public, archive, changes, *, historical_archive=None):
    retired = checked_archivals(base, public, archive, changes)
    public = preserve_annotations(base, public, verified_archived=retired)
    archive = copy.deepcopy(archive)
    for aid in changes.get('restored', []):
        gid = str(aid)
        old = (historical_archive or {}).get('objects', {}).get(gid, {})
        for key in PROTECTED_FIELDS:
            if key in old and gid in public['objects']:
                public['objects'][gid][key] = copy.deepcopy(old[key])
    # Manual labels remain recoverable on archived objects too.
    for aid, obj in archive.get('objects', {}).items():
        old = base.get('objects', {}).get(aid)
        if old:
            for key in PROTECTED_FIELDS:
                if key in old:
                    obj[key] = copy.deepcopy(old[key])
    return public, archive


def _record(aid, obj):
    geometry = obj.get('geometry') or {}
    return {'ann_id': int(aid), 'name': object_display_name(obj), 'category': obj.get('category'),
            'center_world': copy.deepcopy(geometry.get('center_world')),
            'aabb_half_sizes_world': copy.deepcopy(geometry.get('aabb_half_sizes_world'))}


def comparison_report(base, public, archive, changes, *, frame_count, initial=None):
    """Capture scope is the entire batch, never the navigation target ann_id."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError('whole-route comparison requires the capture frame count')
    details = {}
    for kind in ('added', 'updated', 'restored', 'archived'):
        details[kind] = []
        for aid in changes.get(kind, []):
            gid = str(aid)
            obj = (archive if kind == 'archived' else public)['objects'][gid]
            row = _record(aid, obj)
            old = base['objects'].get(gid)
            if old and old.get('geometry') and obj.get('geometry'):
                row['previous_center_world'] = copy.deepcopy(old['geometry']['center_world'])
                row['center_change_m'] = math.dist(old['geometry']['center_world'], obj['geometry']['center_world'])
            details[kind].append(row)
    details['deferred'] = [{'local_id': d['local_id'], 'reason': d['reason'],
                            'candidate_ids': d.get('candidate_ids', []),
                            'observation': _record(d['local_id'], d['observation'])}
                           for d in changes.get('deferred', [])]
    details['suspected_missing'] = [
        _record(aid, public['objects'][aid]) for aid, state in public.get('absence_evidence', {}).items()
        if state.get('status') == 'suspected_missing' and aid in public['objects']]
    # Retained uncertainty is not reported as deletion or as proof of presence.
    details['retained'] = [{'ann_id': int(aid), 'reason': audit.get('reason', 'not_observed')}
                           for aid, audit in changes.get('visibility', {}).items()
                           if aid in public['objects'] and int(aid) not in changes.get('matched', {}).values()
                           and audit.get('reason') != 'positive_observation']
    counts = {kind: len(details[kind]) for kind in
              ('added', 'updated', 'restored', 'archived', 'deferred', 'suspected_missing')}
    report = {'schema_version': 1, 'scope': 'whole_task_route', 'frame_count': frame_count,
              'comparison_base': 'latest_shared_map', 'base_object_count': len(base['objects']),
              'local_object_count': len(changes.get('local_to_global', {}))+len(changes.get('deferred', [])),
              'result_object_count': len(public['objects']), 'absence_mode': changes.get('absence_mode', 'disabled'),
              'observation_digest': changes.get('observation_digest'), 'batch_key': changes['batch_key'],
              'summary': counts, 'details': details}
    if initial is not None:
        first, now = initial['objects'], public['objects']
        report['initial_baseline_delta'] = {
            'added_ids': sorted(int(aid) for aid in set(now)-set(first) if not is_navigation_waypoint(now[aid])),
            'archived_ids': sorted(int(aid) for aid in set(first)-set(now)
                                   if archive.get('objects', {}).get(aid, {}).get('archive_record', {}).get('reason') == 'verified_absence'),
            'geometry_changed_ids': sorted(int(aid) for aid in set(first)&set(now)
                                           if first[aid].get('geometry') != now[aid].get('geometry'))}
    return report


def public_comparison(report):
    if report is None:
        return None  # Compatibility with versions committed before this feature.
    if (not isinstance(report, dict) or report.get('schema_version') != 1
            or report.get('scope') != 'whole_task_route'
            or type(report.get('frame_count')) is not int or report['frame_count'] < 1):
        raise ValueError('invalid whole-route map comparison')
    summary = report.get('summary')
    keys = ('added', 'updated', 'restored', 'archived', 'deferred', 'suspected_missing')
    if not isinstance(summary, dict) or any(type(summary.get(k)) is not int or summary[k] < 0 for k in keys):
        raise ValueError('invalid map comparison counts')
    result = {k: copy.deepcopy(report[k]) for k in ('schema_version', 'scope', 'frame_count', 'summary', 'absence_mode')}
    details = report.get('details', {})
    if not isinstance(details, dict):
        raise ValueError('invalid map comparison details')
    result['details'] = {}
    for key in ('excluded_local_ids', 'held_local_ids'):
        if key in report:
            ids = report[key]
            if (not isinstance(ids, list) or len(ids) > 1000
                    or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)):
                raise ValueError('invalid reviewed local IDs')
            result[key] = copy.deepcopy(ids)
    for kind in keys:
        rows = details.get(kind, [])
        if not isinstance(rows, list):
            raise ValueError('invalid map comparison detail rows')
        result['details'][kind] = copy.deepcopy(rows[:100])
    return result

"""Read-only whole-route diagnostic against a saved local inference graph.

This never publishes a map, invents a SLAM-frame attestation, or upgrades a
validation capture. Run alongside the server's existing incremental_map.py.
"""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path

from jaka_robot.scene_graph.protocol import (atomic_json, digest_file, validate_capture,
                               validate_validation_capture)


def projected_coverage(obj, row, k):
    center, half = obj['geometry']['center_world'], obj['geometry']['aabb_half_sizes_world']
    pose = row['pose_4x4']
    pixels = []
    for sign in itertools.product((-1, 1), repeat=3):
        delta = [center[i]+sign[i]*half[i]-pose[i][3] for i in range(3)]
        camera = [sum(pose[i][j]*delta[i] for i in range(3)) for j in range(3)]
        if camera[2] <= 0:
            return 'behind_or_crossing_camera'
        pixels.append([k[0][0]*camera[0]/camera[2]+k[0][2],
                       k[1][1]*camera[1]/camera[2]+k[1][2]])
    low = [min(p[i] for p in pixels) for i in range(2)]
    high = [max(p[i] for p in pixels) for i in range(2)]
    if high[0] < 0 or low[0] >= 1280 or high[1] < 0 or low[1] >= 800:
        return 'outside_view'
    if low[0] >= 0 and high[0] < 1280 and low[1] >= 0 and high[1] < 800:
        return 'fully_projected'
    return 'partially_projected'


def compare(batch, scene):
    from incremental_map import (_candidate, _overlap, _size_similarity, MatchPolicy,
                                 validate_incremental_graph, observation_times)
    batch, scene = Path(batch), Path(scene)
    validate = validate_validation_capture if (batch/'validation_manifest.json').exists() else validate_capture
    manifest, rows = validate(batch)
    replay = json.loads((scene.parent/'offline-replay-report.json').read_text(encoding='utf-8'))
    if (replay.get('task_id') != manifest['task_id'] or replay.get('frames') != len(rows)
            or replay.get('inference_sha256') != digest_file(scene)
            or replay.get('original_capture_unchanged') is not True or replay.get('stage') != 'done'):
        raise ValueError('local inference was not verified against this exact whole-route capture')
    base = json.loads((batch/'base_map.json').read_text(encoding='utf-8'))
    observed = json.loads(scene.read_text(encoding='utf-8'))
    from jaka_robot.scene_graph.protocol import physical_baseline
    base = physical_baseline(base)
    validate_incremental_graph(base)
    validate_incremental_graph(observed)
    policy = MatchPolicy()
    new, old = observed['objects'], base['objects']
    overlap_ids = set()
    for a, b in itertools.combinations(new, 2):
        iou, containment = _overlap(new[a], new[b])
        if iou >= .5 or containment >= .85:
            overlap_ids.update((a, b))
    results = []
    for aid, obj in new.items():
        candidates, plausible, nearest = [], [], []
        for gid, prior in old.items():
            score, possible = _candidate(prior, obj, policy)
            if score is not None:
                candidates.append((score, int(gid)))
            if possible:
                plausible.append(int(gid))
            if prior.get('category') == obj.get('category'):
                nearest.append({'ann_id': int(gid), 'category': prior.get('category'),
                    'center_distance_m': math.dist(prior['geometry']['center_world'], obj['geometry']['center_world']),
                    'aabb_iou': _overlap(prior, obj)[0], 'size_similarity': _size_similarity(prior, obj)})
        candidates.sort(reverse=True)
        quality = obj['geometry'].get('quality') or {}
        count = quality.get('observation_count', 0)
        if quality.get('observation_ids') is not None:
            count = min(count, len(set(quality['observation_ids'])))
        reason, target = None, None
        if count < policy.min_observations:
            reason = 'insufficient_observations'
        elif aid in overlap_ids:
            reason = 'overlapping_batch_observations'
        elif candidates and (len(candidates) == 1 or candidates[0][0]-candidates[1][0] >= policy.ambiguity_margin):
            target = candidates[0][1]
        elif candidates:
            reason = 'ambiguous_identity'
        elif plausible:
            reason = 'identity_evidence_required'
        results.append({'local_id': int(aid), 'category': obj.get('category'),
            'center_world': obj['geometry']['center_world'], 'observation_count': count,
            'conditional_global_id': target, 'reason': reason, 'candidate_ids': plausible,
            'nearest_same_category': sorted(nearest, key=lambda r: r['center_distance_m'])[:3]})
    targets = Counter(r['conditional_global_id'] for r in results if r['conditional_global_id'] is not None)
    for row in results:
        gid = row['conditional_global_id']
        if gid is not None and targets[gid] != 1:
            row.update(conditional_global_id=None, reason='multiple_observations_claim_one_object')
        elif gid is not None:
            old_times, new_times = observation_times(old[str(gid)]), observation_times(new[str(row['local_id'])])
            if old_times and (not new_times or max(new_times) <= max(old_times)):
                row.update(conditional_global_id=None, reason='stale_or_missing_observation_time')
    coverage = {aid: dict(Counter(projected_coverage(obj, row, manifest['effective_intrinsics_k'])
                                 for row in rows)) for aid, obj in old.items()}
    return {'schema_version': 1, 'scope': 'whole_task_route', 'assessment_status': 'needs_review',
            'task_id': manifest['task_id'], 'frame_count': len(rows), 'local_object_count': len(new),
            'base_object_count': len(old), 'calibration_verified': manifest.get('calibration_verified'),
            'coordinate_frame_verified': manifest.get('coordinate_frame_verified'),
            'published': False, 'map_applied': False, 'confirmed_missing': [],
            'absence_assessment': 'not_authorized_without_verified_visibility_contract',
            'geometry_associations_are_conditional': True, 'local_records': results,
            'conditional_matching_count': sum(r['conditional_global_id'] is not None for r in results),
            'identity_review_count': sum(r['reason'] is not None for r in results),
            'old_projection_coverage_diagnostic_only': coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--local-scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Do not let a diagnostic output overwrite source capture or inference.
    output = args.output.resolve()
    if (output.exists() or output.is_relative_to(args.batch.resolve())
            or output == args.local_scene.resolve()):
        raise ValueError('diagnostic output must be a new file outside the source capture')
    report = compare(args.batch, args.local_scene)
    atomic_json(output, report)
    print(json.dumps({k: report[k] for k in ('task_id', 'frame_count', 'local_object_count',
        'conditional_matching_count', 'identity_review_count', 'published', 'map_applied')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

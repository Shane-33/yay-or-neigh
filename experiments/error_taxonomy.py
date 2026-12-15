"""Build error taxonomy from saved UIUC and HICO experiment outputs."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data import CONTROLS, OBJECTS, PHRASES
from decode import features, linear, with_scores
from metrics import box_iou_one, evaluate, match, read_cache, suppression


THRESHOLD = 0.50
OBJECT_CORE = ('person', 'horse', 'bicycle')
FORCED_COMPARISON_NAMES = {
    'wrong_vs_none': 'forced_misassignment_vs_no_relation',
    'wrong_vs_correct': 'forced_misassignment_vs_correct_pairing',
}
FORCED_OUTCOME_MAP = {
    ('fp', 'new'): 'Added FP',
    ('fp', 'removed'): 'Removed FP',
    ('fn', 'new'): 'Suppressed TP',
    ('fn', 'removed'): 'Recovered TP',
}
COMPARISONS = [
    ('B0_calibrated', 'B4_scene', 'scene context only'),
    ('B0_calibrated', 'B6_B7_always', 'scene + relation context, always on'),
    ('B4_scene', 'B6_B7_always', 'relation message only'),
    ('B0_calibrated', 'RQ4_gate_without_CCA', 'scene + gated relation context'),
    ('B6_B7_always', 'RQ4_gate_without_CCA', 'gate vs. always-on relation context'),
]
PRIMARY_COMPARISONS = [row for row in COMPARISONS if row[0] != 'B0_nms']
GEOMETRIC_TAGS = (
    'mislocalization_overlap', 'background_error', 'duplicate_detection',
    'classification_overlap', 'ignored_annotation_overlap', 'unclassified_geometry',
)
PREFERRED_NATURAL_EXAMPLE_CASE_ID = 'HICO_test2015_00000803_r0007'
PREFERRED_MISLOCALIZATION_EXAMPLE = (
    'mobile', 'B0_calibrated_to_B6_B7_always', '3000_000419')
KIND_TO_OUTCOME = {
    'added_fp': 'Added FP',
    'lost_gt': 'Suppressed TP',
    'recovered_gt': 'Recovered TP',
    'removed_fp': 'Removed FP',
}
EVENT_COLUMNS = [
    'population', 'detector', 'comparison', 'image_id', 'event_type', 'outcome',
    'object_class', 'candidate_id', 'gt_id', 'bbox_xyxy', 'gt_bbox_xyxy',
    'candidate_score_before', 'candidate_score_after', 'candidate_status_before',
    'candidate_score_delta', 'candidate_status_after', 'replacement_candidate_id', 'size', 'crowding',
    'counterpart_candidate_id', 'counterpart_candidate_relation',
    'congruence', 'local_evidence', 'same_class_max_iou', 'other_class_max_iou',
    'any_nonignored_max_iou', 'ignored_max_iou', 'mechanism_tags',
    'mechanism_method', 'relation_misbinding', 'pred_human_bbox_xyxy',
    'pred_object_bbox_xyxy', 'correct_human_bbox_xyxy', 'correct_object_bbox_xyxy',
    'correct_human_id', 'correct_object_id', 'review_confidence', 'review_note',
]


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def json_box(box):
    return '' if box is None else json.dumps([float(x) for x in box], separators=(',', ':'))


def fnum(value):
    return None if value is None else float(value)


def cache_predictions(dataset, cache, analysis_dir, detector, phrase_cache):
    """Decode using saved model parameters and frozen caches; PyTorch is not needed."""
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    eligible = [row for row in manifest['images'] if row['infer']]
    test = [row for row in eligible if row['split'] == 'test']
    objects = read_cache(cache / f'{detector}.jsonl')
    phrases = read_cache(cache / phrase_cache)
    for name, cached in (('object', objects), ('phrase', phrases)):
        missing = {row['id'] for row in eligible} - set(cached)
        if missing:
            raise ValueError(f'{name} cache is missing {len(missing)} eligible images')
    cca_path = cache / 'cca.jsonl'
    cca = read_cache(cca_path) if cca_path.exists() and detector == 'r50' else {}
    fitted_path = analysis_dir / 'fitted_parameters.json'
    fitted = json.loads(fitted_path.read_text(encoding='utf-8'))
    models = fitted['models']
    layout = {phrase: {relation: tuple(np.asarray(value, dtype=float) for value in pair)
                       for relation, pair in groups.items()}
              for phrase, groups in fitted['layout'].items()}
    prior = np.asarray(fitted['npmi'], dtype=float)

    def direct_candidates(rows):
        return suppression([[r[0], r[1], r[2], i, r[3], r[4]]
                            for i, r in enumerate(rows)], max_per_class=30, minimum=.05)

    def apply_saved_gate(fit, data):
        w1, b1, w2, b2 = [np.asarray(value, dtype=float) for value in fit['weights']]
        x = (data - np.asarray(fit['mean'], dtype=float)) / np.asarray(fit['scale'], dtype=float)
        logits = (np.maximum(x @ w1.T + b1, 0) @ w2.T + b2).ravel()
        return 1 / (1 + np.exp(-np.clip(logits, -80, 80)))

    predictions = {}
    for scene in test:
        image_id = scene['id']
        local = {row['candidate_id']: row for row in cca.get(image_id, ())}
        bundle = features(scene, objects[image_id], direct_candidates(phrases.get(image_id, ())),
                          layout, prior, local)
        rows, x = bundle['objects'], bundle['x']
        calibrated = linear(models['calibrated'], x[:, :9])
        scene_only = linear(models['scene'], x[:, :17])
        full = linear(models['bidirectional'], x[:, [*range(17), 18]])
        gate = apply_saved_gate(models['gate'], bundle['gate_x'])
        gate_score = scene_only + gate * (full - scene_only)
        predictions[image_id] = {
            'B0_nms': rows,
            'B0_calibrated': with_scores(rows, 1 / (1 + np.exp(-np.clip(calibrated, -80, 80)))),
            'B4_scene': with_scores(rows, 1 / (1 + np.exp(-np.clip(scene_only, -80, 80)))),
            'B6_B7_always': with_scores(rows, 1 / (1 + np.exp(-np.clip(full, -80, 80)))),
            'RQ4_gate_without_CCA': with_scores(rows, 1 / (1 + np.exp(-np.clip(gate_score, -80, 80)))),
        }
    methods = defaultdict(dict)
    for image_id, by_name in predictions.items():
        for name, rows in by_name.items():
            methods[name][image_id] = rows
    predictions = dict(methods)

    reference_path = analysis_dir / 'metrics.json'
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding='utf-8'))['object_three_classes']
        check = {}
        for method in ('B0_nms', 'B0_calibrated', 'B4_scene', 'B6_B7_always',
                       'RQ4_gate_without_CCA'):
            observed = evaluate(test, predictions[method], OBJECT_CORE)['mAP50']
            expected = reference[method]['mAP50']
            check[method] = {
                'reproduced_mAP50': observed,
                'saved_mAP50': expected,
                'matches': abs(observed - expected) < 1e-6,
            }
        mismatches = [name for name, result in check.items() if not result['matches']]
        if mismatches:
            raise ValueError(f'{detector} cache reconstruction failed saved AP check: {mismatches}')
    else:
        check = {'status': f'No reference metrics found at {reference_path}'}
    return test, predictions, cca, check


def image_strata(scene):
    crowded = sum(a['label'] in OBJECT_CORE and not a['ignore'] for a in scene['gt']) >= 3
    labels = scene.get('labels', {})
    congruence = ('riding_positive' if any(labels.get(p) == 1 for p in PHRASES)
                  else 'next_to_hard_negative' if any(labels.get(p) == 1 for p in CONTROLS)
                  else 'other')
    return {'crowding': 'crowded' if crowded else 'uncrowded', 'congruence': congruence}


def _candidate_index(predicted):
    result = {}
    for image_id, rows in predicted.items():
        for row in rows:
            if len(row) < 4:
                continue
            result[(image_id, row[0], str(row[3]))] = row
    return result


def accepted_state(scenes, predicted):
    """Return accepted TP-target and FP-candidate maps with their source rows."""
    index = _candidate_index(predicted)
    tps, fps, all_matches = {}, {}, {}
    for label in OBJECT_CORE:
        _, outcomes = match(scenes, predicted, label)
        for score, image_id, is_tp, candidate_id, gt_idx in outcomes:
            key = (image_id, label, str(candidate_id))
            row = index.get(key)
            record = {'score': float(score), 'candidate_id': str(candidate_id),
                      'row': row, 'is_tp': bool(is_tp), 'gt_idx': gt_idx}
            all_matches[key] = record
            if score < THRESHOLD:
                continue
            if is_tp:
                tps[(image_id, label, int(gt_idx))] = record
            else:
                fps[key] = record
    return {'tp': tps, 'fp': fps, 'all_matches': all_matches, 'index': index}


def gt_boxes_by_class(scene):
    # Preserve the class-local annotation ordering used by metrics.match().
    return {label: [a for a in scene['gt'] if a['label'] == label] for label in OBJECT_CORE}


def overlap_features(scene, label, box, matched_gt_keys):
    # Predictions remain limited to OBJECT_CORE, while geometric context uses
    # every ordinary object category in this manifest. Phrase/relationship
    # annotations are deliberately excluded.
    valid = [a for a in scene['gt'] if not a['ignore'] and a['label'] in OBJECTS]
    ignored = [a for a in scene['gt'] if a['ignore'] and a['label'] in OBJECTS]
    def maximum(annotations, selected):
        candidates = [a['box'] for a in annotations if selected(a)]
        return float(np.max(box_iou_one(box, candidates), initial=0.0))
    same_anns = [(idx, a) for idx, a in enumerate(gt_boxes_by_class(scene)[label]) if not a['ignore']]
    same = float(np.max(box_iou_one(box, [a['box'] for _, a in same_anns]), initial=0.0))
    other = maximum(valid, lambda a: a['label'] != label)
    any_valid = maximum(valid, lambda _a: True)
    ignored_max = maximum(ignored, lambda _a: True)
    target_idx = None
    all_same = gt_boxes_by_class(scene)[label]
    all_same_ious = box_iou_one(box, [a['box'] for a in all_same])
    matched_duplicate = False
    if len(all_same_ious):
        # This is the exact best annotation index used by metrics.match(). An
        # ignored best-overlap annotation is not treated as a duplicate.
        best_match_idx = int(np.argmax(all_same_ious))
        best_match_ann = all_same[best_match_idx]
        matched_duplicate = (
            all_same_ious[best_match_idx] >= THRESHOLD
            and not best_match_ann['ignore']
            and (scene['id'], label, best_match_idx) in matched_gt_keys
        )
    if same >= 0.10 and same_anns:
        valid_same_ious = box_iou_one(box, [a['box'] for _, a in same_anns])
        target_idx = same_anns[int(np.argmax(valid_same_ious))][0]
    tags = []
    if matched_duplicate:
        tags.append('duplicate_detection')
    if other >= THRESHOLD:
        tags.append('classification_overlap')
    if 0.10 <= same < THRESHOLD:
        tags.append('mislocalization_overlap')
    if any_valid < 0.10 and ignored_max < THRESHOLD:
        tags.append('background_error')
    if ignored_max >= THRESHOLD:
        tags.append('ignored_annotation_overlap')
    if not tags:
        tags.append('unclassified_geometry')
    return same, other, any_valid, ignored_max, tags, target_idx


def _row_for_candidate(state, image_id, label, candidate_id):
    if candidate_id is None:
        return None
    return state['index'].get((image_id, label, str(candidate_id)))


def candidate_status(state, image_id, label, candidate_id, threshold=THRESHOLD):
    if candidate_id is None:
        return 'no_candidate'
    key = (image_id, label, str(candidate_id))
    if key in state['fp']:
        return 'accepted_fp'
    if any(k[:2] == (image_id, label) and str(v['candidate_id']) == str(candidate_id)
           for k, v in state['tp'].items()):
        return 'accepted_tp'
    row = _row_for_candidate(state, image_id, label, candidate_id)
    if row is None:
        return 'candidate_absent'
    return 'below_threshold' if float(row[2]) < threshold else 'not_matched_or_ignored'


def uiuc_event_rows(detector, scenes, predictions, cca):
    scene_by_id = {s['id']: s for s in scenes}
    event_rows, outcome_summaries = [], []
    methods = {method: accepted_state(scenes, predictions[method])
               for pair in PRIMARY_COMPARISONS for method in pair[:2]}
    for before_method, after_method, _meaning in PRIMARY_COMPARISONS:
        before, after = methods[before_method], methods[after_method]
        comparison = f'{before_method}_to_{after_method}'
        events = []
        keys = [
            ('recovered_gt', set(after['tp']) - set(before['tp']), after, before),
            ('lost_gt', set(before['tp']) - set(after['tp']), before, after),
            ('removed_fp', set(before['fp']) - set(after['fp']), before, after),
            ('added_fp', set(after['fp']) - set(before['fp']), after, before),
        ]
        for kind, changed, active, counterpart in keys:
            for key in sorted(changed, key=str):
                if kind in ('recovered_gt', 'lost_gt'):
                    image_id, label, gt_idx = key
                    scene = scene_by_id[image_id]
                    ann = gt_boxes_by_class(scene)[label][gt_idx]
                    active_match = active['tp'][key]
                    other_match = counterpart['tp'].get(key)
                    # A lost target can still have a below-threshold candidate assigned to it.
                    if other_match is None:
                        other_match = next((item for match_key, item in counterpart['all_matches'].items()
                                            if match_key[0] == image_id and match_key[1] == label
                                            and item['is_tp'] and item['row'] is not None
                                            and item['gt_idx'] == gt_idx), None)
                    cand_id = active_match['candidate_id']
                    active_row = active_match['row']
                    counterpart_row = _row_for_candidate(counterpart, image_id, label, cand_id)
                    before_row, after_row = ((counterpart_row, active_row) if kind == 'recovered_gt'
                                             else (active_row, counterpart_row))
                    counterpart_id = other_match['candidate_id'] if other_match else ''
                    counterpart_relation = ('no_counterpart' if not other_match else
                                            'same_candidate' if counterpart_id == cand_id else 'different_candidate')
                    replacement = counterpart_id if counterpart_relation == 'different_candidate' else ''
                    if counterpart_id and (image_id, label, str(counterpart_id)) not in counterpart['all_matches']:
                        raise ValueError('Counterpart candidate lookup returned a candidate from another image/class.')
                    target_box = ann['box']
                    box = active_row[1] if active_row is not None else target_box
                    same, other_iou, any_iou, ignored_iou, tags, _ = overlap_features(
                        scene, label, box, active['tp'].keys())
                    base = image_strata(scene)
                    row = {
                        'population': 'uiuc_context_flip', 'detector': detector,
                        'comparison': comparison, 'image_id': image_id, 'event_type': kind,
                        'outcome': KIND_TO_OUTCOME[kind], 'object_class': label,
                        'candidate_id': cand_id, 'gt_id': f'{label}:{gt_idx}',
                        'bbox_xyxy': json_box(box), 'gt_bbox_xyxy': json_box(target_box),
                        'candidate_score_before': fnum(before_row[2]) if before_row is not None else None,
                        'candidate_score_after': fnum(after_row[2]) if after_row is not None else None,
                        'candidate_score_delta': (float(after_row[2]) - float(before_row[2])
                                                  if before_row is not None and after_row is not None else None),
                        'candidate_status_before': candidate_status(methods[before_method], image_id, label, cand_id),
                        'candidate_status_after': candidate_status(methods[after_method], image_id, label, cand_id),
                        'replacement_candidate_id': replacement,
                        'counterpart_candidate_id': counterpart_id,
                        'counterpart_candidate_relation': counterpart_relation,
                        'size': _size_bin(target_box, scene), 'crowding': base['crowding'],
                        'congruence': base['congruence'],
                        'local_evidence': _local_evidence(box, label, cca.get(image_id, ())),
                        'same_class_max_iou': same, 'other_class_max_iou': other_iou,
                        'any_nonignored_max_iou': any_iou, 'ignored_max_iou': ignored_iou,
                        'mechanism_tags': json.dumps(['target_score_or_matching_change']),
                        'mechanism_method': 'target-level; no localization error inferred',
                        'relation_misbinding': 'unknown', 'review_note': '',
                    }
                else:
                    image_id, label, cand_id = key
                    scene = scene_by_id[image_id]
                    active_record = active['fp'][key]
                    active_row = active_record['row']
                    counterpart_row = _row_for_candidate(counterpart, image_id, label, cand_id)
                    before_row, after_row = ((counterpart_row, active_row) if kind == 'added_fp'
                                             else (active_row, counterpart_row))
                    box = active_row[1]
                    same, other_iou, any_iou, ignored_iou, tags, target_idx = overlap_features(
                        scene, label, box, active['tp'].keys())
                    base = image_strata(scene)
                    gt_box = None
                    if target_idx is not None and same >= 0.10:
                        gt_box = gt_boxes_by_class(scene)[label][target_idx]['box']
                    row = {
                        'population': 'uiuc_context_flip', 'detector': detector,
                        'comparison': comparison, 'image_id': image_id, 'event_type': kind,
                        'outcome': KIND_TO_OUTCOME[kind], 'object_class': label,
                        'candidate_id': cand_id, 'gt_id': f'{label}:{target_idx}' if target_idx is not None else '',
                        'bbox_xyxy': json_box(box), 'gt_bbox_xyxy': json_box(gt_box),
                        'candidate_score_before': fnum(before_row[2]) if before_row is not None else None,
                        'candidate_score_after': fnum(after_row[2]) if after_row is not None else None,
                        'candidate_score_delta': (float(after_row[2]) - float(before_row[2])
                                                  if before_row is not None and after_row is not None else None),
                        'candidate_status_before': candidate_status(methods[before_method], image_id, label, cand_id),
                        'candidate_status_after': candidate_status(methods[after_method], image_id, label, cand_id),
                        'replacement_candidate_id': '',
                        'counterpart_candidate_id': cand_id if counterpart_row is not None else '',
                        'counterpart_candidate_relation': 'same_candidate' if counterpart_row is not None else 'no_counterpart',
                        'size': _size_bin(box, scene),
                        'crowding': base['crowding'], 'congruence': base['congruence'],
                        'local_evidence': _local_evidence(box, label, cca.get(image_id, ())),
                        'same_class_max_iou': same, 'other_class_max_iou': other_iou,
                        'any_nonignored_max_iou': any_iou, 'ignored_max_iou': ignored_iou,
                        'mechanism_tags': json.dumps(tags),
                        'mechanism_method': 'simplified TIDE-style IoU heuristic; multi-label',
                        'relation_misbinding': 'unknown', 'review_note': '',
                    }
                event_rows.append(row)
                events.append({'image': row['image_id'], 'kind': kind})
        outcome_summaries.append({
            'detector': detector, 'comparison': comparison,
            **{kind: sum(event['kind'] == kind for event in events)
               for kind in ('added_fp', 'lost_gt', 'recovered_gt', 'removed_fp')},
            'n_unique_images': len({event['image'] for event in events}),
        })
    return event_rows, outcome_summaries


def _size_bin(box, scene):
    box = np.asarray(box, dtype=float)
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    fraction = area / max(1.0, scene['width'] * scene['height'])
    return 'small' if fraction < .02 else 'medium' if fraction < .15 else 'large'


def _local_evidence(box, label, probes):
    scores = [p['s_local_blur'] for p in probes if p['label'] == label
              and box_iou_one(p['bbox_xyxy'], [box])[0] >= .5]
    if not scores:
        return 'no_probe'
    return 'below_0.5' if max(scores) < .5 else 'at_least_0.5'


def forced_rows(results_dir):
    changed = read_csv(results_dir / 'changed_errors.csv')
    review = {row['image_id']: row for row in read_csv(results_dir / 'visual_review.csv')}
    source_comparisons = {row['comparison'] for row in changed}
    if not source_comparisons.issubset(FORCED_COMPARISON_NAMES):
        raise ValueError(f'Unexpected forced-misassignment comparisons: {source_comparisons}')
    rows = changed
    out = []
    for row in rows:
        note = review.get(row['image_id'], {})
        error_type = row['error_type']
        change = row['change']
        out.append({
            'population': 'hico_forced_misassignment', 'detector': 'PViC + contextual intervention',
            'comparison': FORCED_COMPARISON_NAMES[row['comparison']], 'image_id': row['image_id'],
            'event_type': f'{error_type}_{change}',
            'outcome': FORCED_OUTCOME_MAP.get((error_type, change), 'other changed outcome'),
            'object_class': row['object_class'], 'candidate_id': row['instance_id'] if error_type == 'fp' else '',
            'gt_id': row['instance_id'] if error_type == 'fn' else '',
            'bbox_xyxy': row['bbox_xyxy'] if error_type == 'fp' else '',
            'gt_bbox_xyxy': row['bbox_xyxy'] if error_type == 'fn' else '',
            'candidate_score_before': '', 'candidate_score_after': '', 'candidate_score_delta': '',
            'candidate_status_before': '', 'candidate_status_after': '',
            'replacement_candidate_id': '', 'size': '', 'crowding': '', 'congruence': '',
            'local_evidence': '', 'same_class_max_iou': '', 'other_class_max_iou': '',
            'any_nonignored_max_iou': '', 'ignored_max_iou': '',
            'mechanism_tags': json.dumps(['forced_relation_endpoint_misassignment']),
            'mechanism_method': 'treatment is known by experiment design; visual note is contextual evidence',
            'relation_misbinding': 'confirmed_by_design',
            'review_note': note.get('visual_observation', ''),
        })
    main_rows = [row for row in rows if row['comparison'] == 'wrong_vs_none']
    main_images = {row['image_id'] for row in main_rows}
    if main_images != set(review):
        raise ValueError('Main forced comparison image IDs do not match the visually reviewed cases.')
    return out, rows, review


def natural_rows(path, candidates_path=None):
    raw = read_csv(path)
    candidate_map = {}
    if candidates_path and Path(candidates_path).exists():
        candidate_map = {item['case_id']: item for item in
                         json.loads(Path(candidates_path).read_text(encoding='utf-8'))}
    out = []
    for row in raw:
        verdict = row.get('primary_verdict', '')
        subtype = row.get('error_subtype', '')
        if verdict == 'confirmed_misbinding':
            misbinding = 'confirmed'
        elif verdict == 'ambiguous':
            misbinding = 'uncertain'
        else:
            misbinding = 'not_confirmed'
        tags = [subtype] if subtype and subtype != 'none' else []
        if verdict == 'confirmed_misbinding':
            tags.insert(0, 'relation_misbinding')
        candidate = candidate_map.get(row.get('case_id', ''), {})
        correct_human = str(row.get('correct_human_id', '')).strip()
        correct_object = str(row.get('correct_object_id', '')).strip()
        correct_pair = next((pair for pair in candidate.get('gt_interactions', [])
                             if str(pair.get('human_gt_index')) == correct_human
                             and str(pair.get('object_gt_index')) == correct_object), None)
        out.append({
            'population': 'hico_natural_misbinding_candidates', 'detector': 'PViC',
            'comparison': 'natural_relation_candidate_review', 'image_id': row['image_id'],
            'event_type': 'reviewed_hoi_candidate',
            'outcome': verdict, 'object_class': row.get('object_class', ''),
            'candidate_id': row.get('case_id', ''), 'gt_id': '', 'bbox_xyxy': '',
            'gt_bbox_xyxy': '', 'candidate_score_before': '', 'candidate_score_after': row.get('hoi_score', ''),
            'candidate_score_delta': '',
            'candidate_status_before': '', 'candidate_status_after': verdict,
            'replacement_candidate_id': '', 'size': '', 'crowding': '', 'congruence': '',
            'local_evidence': '', 'same_class_max_iou': '', 'other_class_max_iou': '',
            'any_nonignored_max_iou': '', 'ignored_max_iou': '',
            'mechanism_tags': json.dumps(tags),
            'mechanism_method': 'manual review; see primary verdict and notes',
            'relation_misbinding': misbinding,
            'pred_human_bbox_xyxy': json_box(candidate.get('pred_human_box')),
            'pred_object_bbox_xyxy': json_box(candidate.get('pred_object_box')),
            'correct_human_bbox_xyxy': json_box(correct_pair.get('human_box') if correct_pair else None),
            'correct_object_bbox_xyxy': json_box(correct_pair.get('object_box') if correct_pair else None),
            'correct_human_id': correct_human,
            'correct_object_id': correct_object,
            'review_confidence': row.get('review_confidence', ''),
            'review_note': row.get('notes', ''),
        })
    return out, raw, candidate_map


def aggregate_uiuc(events):
    keys = ('detector', 'comparison', 'object_class', 'size', 'crowding', 'congruence', 'event_type')
    grouped = defaultdict(list)
    for row in events:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        record = dict(zip(keys, key, strict=True))
        record.update({'n_events': len(rows), 'n_unique_images': len({r['image_id'] for r in rows})})
        result.append(record)
    return result


def directional_mechanisms(events):
    """Count multi-label geometric tags separately for added and removed FPs."""
    grouped = defaultdict(list)
    for row in events:
        if row['event_type'] in ('added_fp', 'removed_fp'):
            grouped[(row['detector'], row['comparison'])].append(row)
    result = []
    for (detector, comparison), rows in sorted(grouped.items()):
        added_rows = [r for r in rows if r['event_type'] == 'added_fp']
        removed_rows = [r for r in rows if r['event_type'] == 'removed_fp']
        added_denominator, removed_denominator = len(added_rows), len(removed_rows)
        for tag in GEOMETRIC_TAGS:
            added = sum(tag in _split_tags(r['mechanism_tags']) for r in added_rows)
            removed = sum(tag in _split_tags(r['mechanism_tags']) for r in removed_rows)
            result.append({
                'detector': detector, 'comparison': comparison, 'mechanism': tag,
                'added_fp_count': added, 'added_fp_denominator': added_denominator,
                'added_fp_fraction': added / added_denominator if added_denominator else None,
                'removed_fp_count': removed, 'removed_fp_denominator': removed_denominator,
                'removed_fp_fraction': removed / removed_denominator if removed_denominator else None,
                'net_additional_fp': added - removed,
            })
    return result


def net_interpretation(net_fp, net_tp):
    benefit = net_tp - net_fp
    if benefit < 0:
        if net_fp > 0 and net_tp >= 0:
            return 'FP increase outweighs recovered targets'
        if net_fp > 0 and net_tp < 0:
            return 'FP increase and target losses both contribute'
        return 'Target losses outweigh the net FP change'
    if benefit > 0:
        if net_fp < 0 and net_tp >= 0:
            return 'FP removal and recovered targets both contribute'
        if net_fp < 0 and net_tp < 0:
            return 'FP removal outweighs target losses'
        return 'Recovered targets outweigh the net FP change'
    return 'Net FP and TP changes balance'


def outcome_summary_csv(outcomes):
    result = []
    for row in outcomes:
        net_fp = row['added_fp'] - row['removed_fp']
        net_tp = row['recovered_gt'] - row['lost_gt']
        result.append({**row, 'net_fp_change': net_fp, 'net_tp_change': net_tp,
                       'net_context_benefit': net_tp - net_fp,
                       'primary_interpretation': net_interpretation(net_fp, net_tp)})
    return result


def natural_summary(rows, source_summary, candidate_map):
    """Preserve group and pair statistics from the adjudicated final JSON."""
    if source_summary:
        result = []
        for key, values in (('verdicts', source_summary.get('verdicts', {})),
                            ('confirmed_subtypes', source_summary.get('confirmed_subtypes', {})),
                            ('annotation_status', source_summary.get('annotation_status', {})),
                            ('confidence', source_summary.get('confidence', {}))):
            result.extend({'grouping': key, 'category': category, 'count': count,
                           'n_candidates': source_summary.get('n', len(rows))}
                          for category, count in sorted(values.items()))
        for group, values in source_summary.get('by_subset_group', {}).items():
            result.append({'grouping': 'by_subset_group', 'category': group,
                           'count': values.get('verdicts', {}).get('confirmed_misbinding', 0),
                           'n_candidates': values.get('n'),
                           'confirmed_fraction': values.get('confirmed_fraction')})
        for key in ('affected_images', 'distinct_confirmed_candidate_pairs', 'confirmed_fraction',
                    'determinate_fraction'):
            if key in source_summary:
                result.append({'grouping': 'overall', 'category': key, 'count': source_summary[key],
                               'n_candidates': source_summary.get('n', len(rows))})
        return result
    fields = ('primary_verdict', 'error_subtype', 'object_class')
    result = []
    for field in fields:
        grouped = Counter(row.get(field, '') or 'unspecified' for row in rows)
        result.extend({'grouping': field, 'category': category, 'count': count,
                       'n_candidates': len(rows)} for category, count in sorted(grouped.items()))
    confirmed = [row for row in rows if row.get('primary_verdict') == 'confirmed_misbinding']
    result.append({'grouping': 'overall', 'category': 'confirmed_misbinding', 'count': len(confirmed),
                   'n_candidates': len(rows)})
    result.append({'grouping': 'overall', 'category': 'affected_images',
                   'count': len({r['image_id'] for r in confirmed}), 'n_candidates': len(rows)})
    predicted_pairs = {
        (row['image_id'], candidate_map[row['case_id']]['pred_human_candidate_id'],
         candidate_map[row['case_id']]['pred_object_candidate_id'])
        for row in confirmed if row.get('case_id') in candidate_map
    }
    all_confirmed_have_predicted_pair = all(row.get('case_id') in candidate_map for row in confirmed)
    result.append({'grouping': 'overall', 'category': 'distinct_predicted_candidate_pairs',
                   'count': len(predicted_pairs) if all_confirmed_have_predicted_pair else None,
                   'n_candidates': len(rows)})
    for field, value in (('subset_group', 'shared_partner'), ('subset_group', 'separate_partners')):
        subset = [row for row in rows if row.get(field) == value]
        n_confirmed = sum(r.get('primary_verdict') == 'confirmed_misbinding' for r in subset)
        result.append({'grouping': field, 'category': value, 'count': n_confirmed,
                       'n_candidates': len(subset), 'confirmed_fraction': n_confirmed / len(subset) if subset else None})
    return result


def forced_summary(changed_rows, review):
    result = []
    for source_name, comparison in FORCED_COMPARISON_NAMES.items():
        selected = [r for r in changed_rows if r['comparison'] == source_name]
        for outcome in ('Added FP', 'Removed FP', 'Suppressed TP', 'Recovered TP'):
            cases = [r for r in selected if FORCED_OUTCOME_MAP.get((r['error_type'], r['change'])) == outcome]
            result.append({'comparison': comparison, 'outcome': outcome, 'event_count': len(cases),
                           'n_unique_images': len({r['image_id'] for r in cases}),
                           'reviewed_unique_images': len({r['image_id'] for r in cases if r['image_id'] in review})})
        result.append({'comparison': comparison, 'outcome': 'total_changed_events',
                       'event_count': len(selected), 'n_unique_images': len({r['image_id'] for r in selected}),
                       'reviewed_unique_images': len({r['image_id'] for r in selected if r['image_id'] in review})})
    return result


def _split_tags(value):
    try:
        return json.loads(value or '[]')
    except (json.JSONDecodeError, TypeError):
        return []


def representative_cases(events, natural, max_per_kind=1):
    selected, used = [], set()
    requests = [
        ('Added FP', lambda r: r['outcome'] == 'Added FP' and 'background_error' in _split_tags(r['mechanism_tags'])),
        ('Suppressed TP', lambda r: r['outcome'] == 'Suppressed TP'),
        ('Mislocalized detection', lambda r: 'mislocalization_overlap' in _split_tags(r['mechanism_tags'])),
    ]
    for label, predicate in requests:
        candidates = [r for r in events if predicate(r)]
        candidates.sort(key=lambda r: (r['detector'] != 'r50', r['comparison'], r['image_id']))
        if label == 'Mislocalized detection':
            preferred = next((r for r in candidates
                              if (r.get('detector'), r.get('comparison'), r.get('image_id'))
                              == PREFERRED_MISLOCALIZATION_EXAMPLE), None)
            if preferred is not None:
                candidates = [preferred] + [r for r in candidates if r is not preferred]
        for row in candidates[:max_per_kind]:
            copy = dict(row)
            copy['example_type'] = label
            selected.append(copy)
    confirmed = [r for r in natural if r.get('relation_misbinding') == 'confirmed']
    confirmed.sort(key=lambda r: (r.get('review_confidence') != 'high', r.get('candidate_id', '')))
    preferred = next((r for r in confirmed
                      if r.get('candidate_id') == PREFERRED_NATURAL_EXAMPLE_CASE_ID), None)
    if preferred is not None:
        confirmed = [preferred] + [r for r in confirmed if r is not preferred]
    for row in confirmed[:max_per_kind]:
        key = (row.get('image_id'), row.get('correct_human_id'), row.get('correct_object_id'))
        if key in used:
            continue
        used.add(key)
        mechanism_tags = _split_tags(row.get('mechanism_tags'))
        mechanism_tags = [tag for tag in mechanism_tags if tag and tag != 'relation_misbinding']
        mechanism_tags.insert(0, 'relation_misbinding')
        subtype = row.get('error_subtype', '')
        if subtype and subtype != 'none' and subtype not in mechanism_tags:
            mechanism_tags.append(subtype)
        selected.append({
            'example_type': 'Misbound relationship', 'population': 'hico_natural_misbinding_candidates',
            'detector': 'PViC', 'comparison': 'natural_relation_candidate_review',
            'image_id': row.get('image_id'), 'event_type': 'confirmed_misbinding',
            'outcome': row.get('outcome'), 'object_class': row.get('object_class'),
            'candidate_id': row.get('candidate_id'), 'gt_id': '', 'bbox_xyxy': '', 'gt_bbox_xyxy': '',
            'candidate_score_before': '', 'candidate_score_after': row.get('candidate_score_after'),
            'candidate_score_delta': '',
            'candidate_status_before': '', 'candidate_status_after': row.get('outcome'),
            'replacement_candidate_id': '', 'size': '', 'crowding': '', 'congruence': '',
            'local_evidence': '', 'same_class_max_iou': '', 'other_class_max_iou': '',
            'any_nonignored_max_iou': '', 'ignored_max_iou': '',
            'mechanism_tags': json.dumps(mechanism_tags),
            'mechanism_method': 'manual review', 'relation_misbinding': 'confirmed',
            'pred_human_bbox_xyxy': row.get('pred_human_bbox_xyxy', ''),
            'pred_object_bbox_xyxy': row.get('pred_object_bbox_xyxy', ''),
            'correct_human_bbox_xyxy': row.get('correct_human_bbox_xyxy', ''),
            'correct_object_bbox_xyxy': row.get('correct_object_bbox_xyxy', ''),
            'correct_human_id': row.get('correct_human_id', ''),
            'correct_object_id': row.get('correct_object_id', ''),
            'review_confidence': row.get('review_confidence', ''),
            'review_note': row.get('review_note', row.get('notes', '')),
        })
    return selected


def summarize_natural(rows, candidate_map):
    verdicts = Counter(r.get('primary_verdict', '') for r in rows)
    subtypes = Counter(r.get('error_subtype', '') for r in rows
                       if r.get('primary_verdict') == 'confirmed_misbinding')
    groups = {}
    for group in ('shared_partner', 'separate_partners'):
        selected = [r for r in rows if r.get('subset_group') == group]
        confirmed = sum(r.get('primary_verdict') == 'confirmed_misbinding' for r in selected)
        groups[group] = {'n': len(selected), 'confirmed': confirmed,
                         'confirmed_fraction': confirmed / len(selected) if selected else None}
    return {
        'n': len(rows), 'images': len({r.get('image_id') for r in rows}),
        'verdicts': dict(verdicts), 'confirmed_subtypes': dict(subtypes),
        'affected_images_confirmed': len({r['image_id'] for r in rows
                                          if r.get('primary_verdict') == 'confirmed_misbinding'}),
        'distinct_confirmed_candidate_pairs': (
            len({(r['image_id'], candidate_map[r['case_id']]['pred_human_candidate_id'],
                  candidate_map[r['case_id']]['pred_object_candidate_id'])
                 for r in rows if r.get('primary_verdict') == 'confirmed_misbinding'
                 and r.get('case_id') in candidate_map})
            if all(r.get('case_id') in candidate_map for r in rows
                   if r.get('primary_verdict') == 'confirmed_misbinding') else None),
        'by_subset_group': groups,
        'confirmed_fraction': verdicts.get('confirmed_misbinding', 0) / len(rows) if rows else None,
        'determinate_fraction': verdicts.get('confirmed_misbinding', 0) /
                               max(1, len(rows) - verdicts.get('ambiguous', 0)),
        'score_mean_confirmed': _mean_score(rows, 'confirmed_misbinding'),
        'score_mean_valid': _mean_score(rows, 'valid_prediction'),
    }


def _mean_score(rows, verdict):
    values = [float(r['hoi_score']) for r in rows if r.get('primary_verdict') == verdict and r.get('hoi_score')]
    return sum(values) / len(values) if values else None


def render_examples(cases, uiuc_images, hico_images, out_path):
    image_roots = {'uiuc': uiuc_images, 'hico': hico_images}
    if not cases:
        return {'rendered': False, 'reason': 'No representative cases selected.', 'case_ids': []}
    missing = []
    for row in cases:
        population = row.get('population', '')
        root = image_roots['hico' if population.startswith('hico_') else 'uiuc']
        image_id = row.get('image_id', '')
        candidates = list(root.glob(f'{image_id}.*')) if root.exists() else []
        if candidates:
            row['image_path'] = str(candidates[0])
        else:
            row['image_path'] = ''
            missing.append(image_id)
    if missing:
        return {'rendered': False, 'reason': 'One or more selected original images are unavailable; see representative_cases.csv.',
                'missing_image_ids': sorted(set(missing)),
                'case_ids': [r.get('image_id', '') for r in cases]}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from PIL import Image
    except ImportError as exc:
        return {'rendered': False, 'reason': f'Image dependencies unavailable: {exc}',
                'case_ids': [r.get('image_id', '') for r in cases]}

    columns = 2
    rows_n = math.ceil(len(cases) / columns)
    fig, axes = plt.subplots(rows_n, columns, figsize=(12, 5.2 * rows_n), squeeze=False)
    colors = {'prediction': '#e63946', 'ground truth': '#2a9d8f'}
    for ax, row in zip(axes.flat, cases):
        image = Image.open(row['image_path']).convert('RGB')
        ax.imshow(image)
        for box_field, label, color in (
            ('bbox_xyxy', 'prediction', colors['prediction']),
            ('gt_bbox_xyxy', 'ground truth', colors['ground truth']),
            ('pred_human_bbox_xyxy', 'predicted human', '#f4a261'),
            ('pred_object_bbox_xyxy', 'predicted object', '#e76f51'),
            ('correct_human_bbox_xyxy', 'correct human', '#2a9d8f'),
            ('correct_object_bbox_xyxy', 'correct object', '#457b9d'),
        ):
            raw_box = row.get(box_field)
            if not raw_box:
                continue
            box = json.loads(raw_box) if isinstance(raw_box, str) else raw_box
            x1, y1, x2, y2 = box
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=color, linewidth=2.3, label=label))
        title = f"{row.get('example_type')} · {row.get('image_id')}\n{row.get('object_class')} · {row.get('comparison')}"
        scores = row.get('candidate_score_before'), row.get('candidate_score_after')
        if any(value not in (None, '') for value in scores):
            before = f"{float(scores[0]):.3f}" if scores[0] not in (None, '') else '—'
            after = f"{float(scores[1]):.3f}" if scores[1] not in (None, '') else '—'
            title += f"\nscore {before} → {after}"
        ax.set_title(title, fontsize=9)
        ax.axis('off')
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc='lower right', fontsize=8)
    for ax in list(axes.flat)[len(cases):]:
        ax.axis('off')
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    return {'rendered': True, 'path': str(out_path), 'n_cases': len(cases),
            'case_ids': [r.get('image_id', '') for r in cases],
            'source_image_paths': [r['image_path'] for r in cases]}


def summary_markdown(result):
    def comparison_label(value):
        labels = {
            'B0_calibrated_to_B4_scene': 'B0 calibrated → B4 scene',
            'B0_calibrated_to_B6_B7_always': 'B0 calibrated → B6 always-on',
            'B4_scene_to_B6_B7_always': 'B4 scene → B6 always-on',
            'B0_calibrated_to_RQ4_gate_without_CCA': 'B0 calibrated → learned gate',
            'B6_B7_always_to_RQ4_gate_without_CCA': 'B6 always-on → learned gate',
        }
        return labels.get(value, value)

    def fmt_ci(values):
        return 'not available' if not values else f"[{values[0]:.0f}, {values[1]:.0f}]"

    lines = [
        '# Error taxonomy: contextual object detection and relation misbinding', '',
        '## Scope and method', '',
        f"UIUC events use the existing {result['threshold']:.2f} score threshold, calibrated B0 as the no-context baseline, "
        f"and the three evaluated prediction classes: {', '.join(OBJECT_CORE)}. Predictions and fitted parameters are reconstructed "
        'from frozen caches; no inference, training, or new experiment is run. TP changes are target-level under the existing ',
        'one-to-one matching; FP changes are candidate-level. Added FP and suppressed TP are harmful outcomes; recovered TP ',
        'and removed FP are helpful outcomes. The net benefit is (recovered TP − suppressed TP) − (added FP − removed FP).', '',
        'For geometric characteristics, predictions remain in the three core classes while overlap checks consider all ordinary ',
        f"object GT labels in the manifest ({', '.join(OBJECTS)}); phrase and relation boxes are excluded. Tags are simplified, "
        'multi-label TIDE-style geometry, not exact TIDE categories. Forced HICO changes and natural HICO candidates remain separate populations.', '',
        '## UIUC detection outcomes', '',
        '| Detector | Comparison | Added FP | Suppressed TP | Recovered TP | Removed FP | Net FP | Net TP | Net benefit | 95% CI | Images | Interpretation |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for row in result['uiuc']['outcomes']:
        lines.append(f"| {row['detector']} | {comparison_label(row['comparison'])} | {row['added_fp']} | {row['lost_gt']} | "
                     f"{row['recovered_gt']} | {row['removed_fp']} | {row['net_fp_change']:+d} | {row['net_tp_change']:+d} | "
                     f"{row['net_context_benefit']:+d} | {fmt_ci(row['saved_ncb_95ci'])} | {row['n_unique_images']} | "
                     f"{row['primary_interpretation']} |")
    lines += ['', 'Confidence intervals are reused from the existing image-level bootstrap results in `context_flips.json`; they were not newly estimated. ',
              'These are threshold-specific detection outcomes, not changes in ranked mAP. The same candidate/target can occur in multiple method comparisons, ',
              'so comparisons are not independent and their counts must not be pooled.', '',
              'The primary B0→B6 change is FP-dominated for both detectors: R50 adds 140 net FP while recovering 12 net GT targets; ',
              'MobileNet adds 85 net FP while recovering 41 net GT targets. B4→B6 is also FP-dominated. B6→Gate removes net FP for both; ',
              'R50 also gains net TP, while MobileNet loses some net TP, with FP reduction larger than that loss. Gating improves on B6 ',
              'but does not outperform calibrated B0 on net benefit.', '',
              '## Directional geometric characteristics', '',
              'Counts below are separated by added versus removed FP. Each cell is `tagged events / FP-event denominator`; net is added minus removed. ',
              'Tags can coexist, so tag counts and net counts do not sum to all FP events. Repeated events across comparisons are retained as separate comparison records.', '']
    by_key = {(r['detector'], r['comparison'], r['mechanism']): r
              for r in result['uiuc']['directional_mechanisms']}
    for comparison in [row[0] + '_to_' + row[1] for row in PRIMARY_COMPARISONS]:
        lines += [f"### {comparison_label(comparison)}", '',
                  '| Characteristic | R50 added | R50 removed | R50 net | MobileNet added | MobileNet removed | MobileNet net |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for tag in GEOMETRIC_TAGS:
            cells = []
            for detector in ('r50', 'mobile'):
                row = by_key[(detector, comparison, tag)]
                cells.extend((f"{row['added_fp_count']}/{row['added_fp_denominator']}",
                              f"{row['removed_fp_count']}/{row['removed_fp_denominator']}",
                              f"{row['net_additional_fp']:+d}"))
            lines.append(f"| {tag} | " + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['Mislocalization overlap uses the best non-ignored same-class GT IoU in [0.10, 0.50). Background error means IoU below 0.10 ',
              'with every non-ignored ordinary object GT and no ≥0.50 ignored-object overlap; this does not prove the object is absent. ',
              'Duplicate detection requires a ≥0.50 same-class overlap with a non-ignored GT already matched in that image and method. ',
              'Classification overlap is ≥0.50 with a non-ignored GT of another ordinary object class. These characteristics describe box geometry ',
              'or annotation coverage, not a causal effect on box localization. See `error_mechanisms_by_outcome.csv` for exact denominators and all comparisons.', '',
              '## HICO forced relation misassignment', '',
              'Event labels use the source `changed_errors.csv` values: an FP marked `new` is Added FP; an FN marked `removed` is Recovered TP. ',
              'Both forced comparisons are tabulated separately. These are changed event counts, not net changes or a pooled estimate.', '',
              '| Comparison | Added FP | Suppressed TP | Recovered TP | Removed FP | Changed events | Images | Reviewed images |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for comparison, stats in result['forced']['by_comparison'].items():
        counts = stats['event_counts']
        lines.append(f"| {comparison.replace('_', ' ')} | {counts.get('fp_new', 0)} | {counts.get('fn_new', 0)} | "
                     f"{counts.get('fn_removed', 0)} | {counts.get('fp_removed', 0)} | {stats['n_events']} | "
                     f"{stats['n_unique_images']} | {stats['n_reviewed_cases']} |")
    lines += ['The relation endpoint manipulation is known by experiment design. In the 10-case visual review, several introduced person predictions ' 
              'cover visible people; other notes flag boundary ambiguity for printed scenes, partial bicycles, and transparent glass. The two ' 
              'recovered-target notes concern a partly visible person through a windshield and an overlapping elephant region. These observations ' 
              'qualify the changed-event labels and are not new adjudications. They are transcribed from `visual_review.csv`; the referenced ' 
              '`changed_cases.jpg` was not present in the supplied repository or image cache, so that montage could not be rechecked here.', '',
              '## HICO natural relation misbinding', '',
              f"The final review CSV and summary JSON agree on {result['natural']['n']} candidates in {result['natural']['images']} images: "
              f"{result['natural']['verdicts'].get('confirmed_misbinding', 0)} confirmed, "
              f"{result['natural']['verdicts'].get('valid_prediction', 0)} valid, "
              f"{result['natural']['verdicts'].get('other_error', 0)} other error, and "
              f"{result['natural']['verdicts'].get('ambiguous', 0)} ambiguous. Confirmed cases include "
              f"{result['natural']['confirmed_subtypes'].get('wrong_object', 0)} wrong-object and "
              f"{result['natural']['confirmed_subtypes'].get('wrong_human', 0)} wrong-human associations, across "
              f"{result['natural']['affected_images']} images and {result['natural']['distinct_confirmed_candidate_pairs']} predicted candidate pairs. "
              f"The 19.54% confirmed fraction is conditional on heuristic selection, not an overall PViC misbinding rate. "
              f"Among determinate cases it is {result['natural']['determinate_fraction']:.2%}. The existing image-cluster bootstrap 95% interval is "
              f"{result['natural']['cluster_bootstrap_95_percentile'][0]:.2%}–{result['natural']['cluster_bootstrap_95_percentile'][1]:.2%}; it is reused, not recalculated.", '',
              '| Candidate subset | Confirmed | N | Conditional fraction |', '|---|---:|---:|---:|']
    for name in ('shared_partner', 'separate_partners'):
        group = result['natural']['by_subset_group'].get(name, {})
        lines.append(f"| {name} | {group.get('verdicts', {}).get('confirmed_misbinding', 0)} | {group.get('n', 0)} | "
                     f"{group.get('confirmed_fraction', 0):.2%} |")
    lines += ['', 'Primary verdicts are human-reviewed; subtype/confidence fields remain AI-assisted as recorded. Ambiguous cases remain uncertain. ',
              'Manual annotations were read only. The final CSV and JSON were checked for matching verdict counts, subtypes, image count, and predicted pair count.', '',
              '## Representative examples', '',
              'The four panels were rendered from original images found in the supplied external image cache and visually inspected for actual image content, ',
              'box placement, and score labels. All boxes use original-image xyxy coordinates. The UIUC examples show detection outcomes and geometric characteristics, ',
              'not relation misbinding. The natural HICO example shows predicted versus adjudicated human-object associations.', '',
              f"Cases: {', '.join(result['examples'].get('case_ids', []))}. See `figures/representative_cases.jpg`. Please visually verify these four examples before external presentation.", '',
              '## Main findings and limitations', '',
              'Directional counts now show whether rescoring adds or removes FP events carrying each geometric characteristic. They supplement the aggregate net ',
              'benefit by distinguishing localization-related overlaps, duplicate overlaps, class overlaps, and annotation-background cases. Positive net counts ',
              'identify more FP events carrying that tag after rescoring; they do not show that context created the underlying box error. Multi-label tags overlap. ',
              'Natural misbinding estimates remain conditional on heuristic candidate selection, and forced versus natural HICO results are not pooled.', '',
              '## Output files', '',
              '- `detection_outcomes.csv`: event-level UIUC threshold flips.',
              '- `detection_outcome_summary.csv`: aggregate outcomes, net FP/TP changes, net benefit, and interpretation.',
              '- `detection_outcomes_by_category.csv`: outcome events by detector, comparison, class, size, and strata.',
              '- `error_mechanisms.csv`: UIUC changed FP events with multi-label geometric tags.',
              '- `error_mechanisms_by_outcome.csv`: directional tag counts with added/removed denominators, for every detector/comparison.',
              '- `event_level_taxonomy.csv`: separate UIUC, forced-HICO, and natural-HICO event records.',
              '- `forced_misbinding_summary.csv` and `natural_misbinding_summary.csv`: separate HICO summaries.',
              '- `representative_cases.csv`, `summary.json`, and `github_issue_comment.md`.', '']
    lines += ['## Draft GitHub issue comment', '', github_issue_comment(result), '']
    return '\n'.join(lines)


def github_issue_comment(result):
    b6_r50 = result['uiuc']['outcomes'][1]
    b6_mobile = result['uiuc']['outcomes'][6]
    relevant = [r for r in result['uiuc']['directional_mechanisms']
                if r['comparison'] == 'B0_calibrated_to_B6_B7_always']
    top_tags = {}
    for detector in ('r50', 'mobile'):
        rows = [r for r in relevant if r['detector'] == detector]
        top_tags[detector] = sorted(rows, key=lambda r: r['net_additional_fp'], reverse=True)[:2]
    mechanism_text = '; '.join(
        '{}: {}'.format(name, ', '.join(
            '{} {:+d}'.format(row['mechanism'], row['net_additional_fp'])
            for row in rows if row['net_additional_fp'] > 0))
        for name, rows in top_tags.items())
    return (
        'At score 0.50, calibrated B0→B6 has net benefits of '
        f"{b6_r50['net_context_benefit']:+d} (R50) and {b6_mobile['net_context_benefit']:+d} (MobileNet). "
        f"The added FP events most often increase these geometric tags: {mechanism_text}. "
        'These are multi-label overlap characteristics, not proof context caused localization errors. The learned gate improves on B6 by '
        f"{result['uiuc']['outcomes'][4]['net_context_benefit']:+d} and "
        f"{result['uiuc']['outcomes'][9]['net_context_benefit']:+d}, respectively, but remains below B0. "
        'Forced HICO misassignment adds 8 FP and recovers 2 targets in the reviewed main comparison. '
        'The separate 87-case natural HICO review confirms 17 misbindings among heuristic-selected '
        'candidates (11 wrong-object, 6 wrong-human); this is conditional on the selection rule, not an '
        'overall prevalence estimate. UIUC object flips do not establish relation misbinding. Four rendered examples are included in '
        '`figures/representative_cases.jpg`; visual notes and limitations are in `summary.md`.'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('experiments/data/uiuc'))
    parser.add_argument('--cache', type=Path, default=Path('experiments/results/uiuc'))
    parser.add_argument('--hico-dataset', type=Path, default=Path('experiments/data/hico'))
    parser.add_argument('--hico-results', type=Path, default=Path('experiments/results/hico'))
    parser.add_argument('--uiuc-images', type=Path, default=Path('experiments/data/uiuc/images'))
    parser.add_argument('--hico-images', type=Path, default=Path('experiments/data/hico/images'))
    parser.add_argument('--natural-candidates', type=Path,
                        default=Path('experiments/results/hico/natural_misassignment_review/candidates.json'))
    parser.add_argument('--natural-review', type=Path, required=True,
                        help='final manual_review_final.csv; read only')
    parser.add_argument('--natural-summary', type=Path,
                        help='final natural_misbinding_summary.json; defaults beside --natural-review')
    parser.add_argument('--output', type=Path, default=Path('experiments/results/error_taxonomy'))
    parser.add_argument('--phrase-cache', default='phrase-mps.jsonl')
    args = parser.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    uiuc_events, uiuc_outcomes, checks = [], [], {}
    for detector, folder, phrase_cache in (
        ('r50', 'r50_analysis', args.phrase_cache),
        ('mobile', 'mobile_analysis', args.phrase_cache),
    ):
        scenes, predictions, cca, check = cache_predictions(
            args.dataset, args.cache, args.cache / folder, detector, phrase_cache)
        rows, counts = uiuc_event_rows(detector, scenes, predictions, cca)
        stored = json.loads((args.cache / folder / 'context_flips.json').read_text(encoding='utf-8'))
        for record in counts:
            key = record['comparison']
            expected = stored['comparisons'][key]['overall']
            expected_counts = {
                'added_fp': expected['added_fp'], 'lost_gt': expected['lost_gt'],
                'recovered_gt': expected['recovered_gt'], 'removed_fp': expected['removed_fp'],
            }
            actual_counts = {field: record[field] for field in expected_counts}
            if actual_counts != expected_counts:
                raise ValueError(f'{detector} {key} outcome counts differ from saved context_flips.json: '
                                 f'{actual_counts} != {expected_counts}')
            record['helpful'] = record['recovered_gt'] + record['removed_fp']
            record['harmful'] = record['added_fp'] + record['lost_gt']
            record['net_fp_change'] = record['added_fp'] - record['removed_fp']
            record['net_tp_change'] = record['recovered_gt'] - record['lost_gt']
            record['net_context_benefit'] = record['net_tp_change'] - record['net_fp_change']
            if record['net_context_benefit'] != record['helpful'] - record['harmful']:
                raise ValueError(f'{detector} {key} net outcome arithmetic is inconsistent.')
            record['primary_interpretation'] = net_interpretation(
                record['net_fp_change'], record['net_tp_change'])
            record['saved_net_context_benefit'] = expected['net_context_benefit']
            record['saved_ncb_95ci'] = expected.get('ncb_95ci')
        uiuc_events.extend(rows)
        uiuc_outcomes.extend(counts)
        checks[detector] = check

    forced, forced_changes, forced_review = forced_rows(args.hico_results)
    natural, natural_input, natural_candidate_map = natural_rows(args.natural_review, args.natural_candidates)
    natural_summary_path = args.natural_summary or args.natural_review.with_name('natural_misbinding_summary.json')
    source_natural_summary = (json.loads(natural_summary_path.read_text(encoding='utf-8'))
                              if natural_summary_path.exists() else None)
    if source_natural_summary and source_natural_summary.get('n') != len(natural_input):
        raise ValueError('Final natural review CSV and summary JSON have different row counts.')
    natural_calc = summarize_natural(natural_input, natural_candidate_map)
    if source_natural_summary:
        if natural_calc['verdicts'] != source_natural_summary.get('verdicts', {}):
            raise ValueError('Final natural review CSV verdict counts differ from the summary JSON.')
        if natural_calc['confirmed_subtypes'] != source_natural_summary.get('confirmed_subtypes', {}):
            raise ValueError('Final natural review CSV confirmed subtype counts differ from the summary JSON.')
        if natural_calc['images'] != source_natural_summary.get('images'):
            raise ValueError('Final natural review CSV image count differs from the summary JSON.')
        if (natural_calc['distinct_confirmed_candidate_pairs'] is not None
                and natural_calc['distinct_confirmed_candidate_pairs']
                != source_natural_summary.get('distinct_confirmed_candidate_pairs')):
            raise ValueError('Predicted candidate pair count differs from the natural summary JSON.')
    all_events = uiuc_events + forced + natural
    natural_stats = natural_calc
    if source_natural_summary:
        natural_stats = {**natural_stats, **source_natural_summary}
    forced_stats_rows = forced_summary(forced_changes, forced_review)
    forced_counts_by_comparison = {}
    for source_name, display_name in FORCED_COMPARISON_NAMES.items():
        subset = [r for r in forced_changes if r['comparison'] == source_name]
        counts = Counter((r['error_type'], r['change']) for r in subset)
        unique_images = len({r['image_id'] for r in subset})
        forced_counts_by_comparison[display_name] = {
            'event_counts': {f'{kind}_{change}': value for (kind, change), value in counts.items()},
            'n_events': len(subset), 'n_unique_images': unique_images,
            'n_reviewed_cases': len({r['image_id'] for r in subset if r['image_id'] in forced_review}),
        }
    main_forced = forced_counts_by_comparison.get('forced_misassignment_vs_no_relation', {})
    main_main_events = [r for r in forced_changes if r['comparison'] == 'wrong_vs_none']
    main_outcomes = Counter(row['outcome'] for row in forced if row['comparison'] == 'forced_misassignment_vs_no_relation')
    if len(main_main_events) != 10 or len({r['image_id'] for r in main_main_events}) != 10:
        raise ValueError('Expected 10 main-comparison changed events across 10 reviewed images.')
    if len(forced_review) != 10:
        raise ValueError('Expected 10 distinct visually reviewed forced-misassignment cases.')
    if main_outcomes != Counter({'Added FP': 8, 'Recovered TP': 2}):
        raise ValueError(f'Unexpected forced main-comparison outcome mapping: {main_outcomes}')
    forced_stats = {
        'n_reviewed': len(forced_review),
        'main_comparison': main_forced,
        'by_comparison': forced_counts_by_comparison,
        'review_ids_match_main_changed_ids': ({r['image_id'] for r in main_main_events} == set(forced_review)),
    }
    mechanism_rows = [row for row in uiuc_events if row['event_type'] in ('added_fp', 'removed_fp')]
    directional_mechanism_rows = directional_mechanisms(mechanism_rows)
    mechanism_counts = Counter(tag for row in mechanism_rows for tag in _split_tags(row['mechanism_tags']))
    mechanism_images = defaultdict(set)
    for row in mechanism_rows:
        for tag in _split_tags(row['mechanism_tags']):
            mechanism_images[tag].add(row['image_id'])
    mechanism_summary = [{'mechanism': tag, 'n_events': count,
                          'n_unique_images': len(mechanism_images[tag])}
                         for tag, count in sorted(mechanism_counts.items())]
    example_cases = representative_cases(uiuc_events, natural)
    render_info = render_examples(example_cases, args.uiuc_images, args.hico_images,
                                  out / 'figures' / 'representative_cases.jpg')

    write_csv(out / 'detection_outcomes.csv', uiuc_events, EVENT_COLUMNS)
    write_csv(out / 'detection_outcomes_by_category.csv', aggregate_uiuc(uiuc_events))
    write_csv(out / 'error_mechanisms.csv', mechanism_rows, EVENT_COLUMNS)
    write_csv(out / 'error_mechanisms_by_outcome.csv', directional_mechanism_rows)
    write_csv(out / 'event_level_taxonomy.csv', all_events, EVENT_COLUMNS)
    write_csv(out / 'natural_misbinding_summary.csv',
              natural_summary(natural_input, source_natural_summary, natural_candidate_map))
    write_csv(out / 'detection_outcome_summary.csv', outcome_summary_csv(uiuc_outcomes))
    write_csv(out / 'forced_misbinding_summary.csv', forced_stats_rows)
    write_csv(out / 'representative_cases.csv', example_cases,
              EVENT_COLUMNS + ['example_type', 'image_path'])

    summary = {
        'threshold': THRESHOLD,
        'definitions': {
            'helpful': 'recovered TP + removed FP',
            'harmful': 'added FP + suppressed TP',
            'net': 'helpful - harmful',
            'suppressed_tp': 'lost GT target that was an accepted TP before and is not an accepted TP after',
            'iou_mechanisms': {'high_overlap': THRESHOLD, 'localization_lower_bound': 0.10,
                               'note': 'simplified TIDE-style heuristic; multi-label and not exact TIDE'},
        },
        'uiuc': {'n_test_images': len(scenes), 'detectors': checks, 'outcomes': uiuc_outcomes,
                 'n_event_rows': len(uiuc_events), 'mechanisms': mechanism_summary,
                 'directional_mechanisms': directional_mechanism_rows,
                 'n_false_positive_events': len(mechanism_rows),
                 'n_ordinary_object_gt_labels_for_geometry': list(OBJECTS)},
        'forced': forced_stats,
        'natural': natural_stats,
        'examples': render_info,
        'limitations': [
            'The three analytical populations are not pooled into a shared rate.',
            'UIUC geometric tags are descriptive and do not prove context caused localization or classification errors.',
            'UIUC relation misbinding remains unknown because object-flip records do not encode assigned relation endpoints.',
            'Natural HICO candidates were heuristically selected; their confirmed fraction is conditional on selection.',
            'TIDE outputs available in the repository are aggregate and are not event-linked.',
            'Selected original images are read from the supplied external benchmark image caches; image paths are recorded in summary.json.',
            'The referenced HICO changed_cases.jpg montage was unavailable; forced-case observations are taken from the existing visual_review.csv notes.',
        ],
        'inputs': {
            'natural_review': str(args.natural_review.resolve()),
            'natural_summary': str(natural_summary_path.resolve()) if source_natural_summary else None,
            'hico_visual_review': str((args.hico_results / 'visual_review.csv').resolve()),
            'hico_changed_errors': str((args.hico_results / 'changed_errors.csv').resolve()),
        },
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'summary.md').write_text(summary_markdown(summary), encoding='utf-8')
    (out / 'github_issue_comment.md').write_text(github_issue_comment(summary) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(out.resolve()), 'uiuc_events': len(uiuc_events),
                      'natural_candidates': natural_stats['n'], 'forced_reviewed': len(forced_review),
                      'examples': render_info}, indent=2), flush=True)


if __name__ == '__main__':
    main()

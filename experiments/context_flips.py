"""Context flip analysis on the frozen UIUC caches.

For each pair of methods (A -> B) this counts, at score threshold 0.50, which
detections changed:
  helped = false positives that B removes + ground-truth objects that B recovers
  hurt   = false positives that B adds   + ground-truth objects that B loses
Net Context Benefit (NCB) = helped - hurt, reported overall and per stratum,
with an image-level bootstrap 95% interval.

The fitted models are rebuilt with the same code and seed as experiment.py, and
the script checks that the reproduced AP matches the saved metrics.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import CONTROLS, PHRASES
from decode import fit_layout, normalized_cooccurrence
from experiment import OBJECT_CORE, by_method, decode_objects, design, fit_decoders, full_cache
from metrics import box_iou_one, evaluate, match, read_cache

THRESHOLD = 0.50
COMPARISONS = [
    ('B0_calibrated', 'B4_scene', 'scene context only'),
    ('B0_calibrated', 'B6_B7_always', 'scene + relation context, always on'),
    ('B4_scene', 'B6_B7_always', 'relation message only (scene context held fixed)'),
    ('B0_calibrated', 'RQ4_gate_without_CCA', 'scene + gated relation context'),
    ('B6_B7_always', 'RQ4_gate_without_CCA', 'what the gate changes vs. always on'),
    ('B0_nms', 'B6_B7_always', 'raw detector score vs. always on (uncalibrated reference)'),
]


def size_bin(box, scene):
    box = np.asarray(box)
    area = np.prod(np.maximum(0, box[2:] - box[:2])) / (scene['width'] * scene['height'])
    return 'small' if area < .02 else 'medium' if area < .15 else 'large'


def image_strata(scene):
    crowded = sum(a['label'] in OBJECT_CORE and not a['ignore'] for a in scene['gt']) >= 3
    congruence = 'other'
    labels = scene.get('labels', {})
    if any(labels.get(p) == 1 for p in PHRASES):
        congruence = 'riding_positive'
    elif any(labels.get(p) == 1 for p in CONTROLS):
        congruence = 'next_to_hard_negative'
    return {'crowding': 'crowded' if crowded else 'uncrowded', 'congruence': congruence}


def local_bin(box, label, probes):
    scores = [p['s_local_blur'] for p in probes if p['label'] == label
              and box_iou_one(p['bbox_xyxy'], [box])[0] >= 0.5]
    if not scores:
        return 'no_probe'
    return 'below_0.5' if max(scores) < 0.5 else 'at_least_0.5'


def outcomes_at_threshold(scenes, predicted):
    """Return {image: {'tp': {(label, gt_idx)}, 'fp': {(label, candidate_id): box}}}."""
    result = defaultdict(lambda: {'tp': set(), 'fp': {}})
    for label in OBJECT_CORE:
        _, outcomes = match(scenes, predicted, label)
        boxes = {(s['id'], row[3]): row[1] for s in scenes for row in predicted.get(s['id'], ()) if row[0] == label}
        for score, image_id, tp, candidate, gt_idx in outcomes:
            if score < THRESHOLD:
                continue
            if tp:
                result[image_id]['tp'].add((label, gt_idx))
            else:
                result[image_id]['fp'][(label, candidate)] = boxes[(image_id, candidate)]
    return result


def flip_events(scenes, before, after, cca):
    events = []
    for scene in scenes:
        i = scene['id']
        base = image_strata(scene)
        probes = cca.get(i, ())
        gt_boxes = {label: [a for a in scene['gt'] if a['label'] == label] for label in OBJECT_CORE}
        b, a = before[i], after[i]

        def gt_event(kind, key):
            label, idx = key
            box = gt_boxes[label][idx]['box']
            return {'image': i, 'kind': kind, 'class': label, 'size': size_bin(box, scene),
                    'local_evidence': local_bin(box, label, probes), **base}

        def fp_event(kind, key, box):
            label = key[0]
            return {'image': i, 'kind': kind, 'class': label, 'size': size_bin(box, scene),
                    'local_evidence': local_bin(box, label, probes), **base}

        events += [gt_event('recovered_gt', k) for k in a['tp'] - b['tp']]
        events += [gt_event('lost_gt', k) for k in b['tp'] - a['tp']]
        events += [fp_event('removed_fp', k, b['fp'][k]) for k in b['fp'].keys() - a['fp'].keys()]
        events += [fp_event('added_fp', k, a['fp'][k]) for k in a['fp'].keys() - b['fp'].keys()]
    return events


def summarize(events, image_ids, axis=None):
    groups = defaultdict(list)
    for e in events:
        groups['all' if axis is None else e[axis]].append(e)
    index = {i: k for k, i in enumerate(image_ids)}
    rng = np.random.default_rng(543)
    draws = rng.integers(0, len(image_ids), size=(2000, len(image_ids)))
    table = {}
    for key, rows in sorted(groups.items()):
        counts = {k: sum(r['kind'] == k for r in rows) for k in ('removed_fp', 'recovered_gt', 'added_fp', 'lost_gt')}
        helped = counts['removed_fp'] + counts['recovered_gt']
        hurt = counts['added_fp'] + counts['lost_gt']
        per_image = np.zeros(len(image_ids))
        for r in rows:
            per_image[index[r['image']]] += 1 if r['kind'] in ('removed_fp', 'recovered_gt') else -1
        boot = per_image[draws].sum(axis=1)
        table[key] = {**counts, 'helped': helped, 'hurt': hurt, 'net_context_benefit': helped - hurt,
                      'ncb_95ci': [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return table


def ap_from(scores, hits, positives):
    if positives == 0:
        return None
    order = np.argsort(-scores, kind='stable')
    hits = hits[order]
    cumulative = hits.cumsum()
    recalls = cumulative / positives
    precision = cumulative / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, recalls]) * envelope))


def per_image(scenes, predicted, label):
    """Scores and hit flags per image. Matching is done per image, so images can be resampled."""
    _, outcomes = match(scenes, predicted, label)
    scores = defaultdict(list)
    hits = defaultdict(list)
    for score, image_id, tp, _, _ in outcomes:
        scores[image_id].append(score)
        hits[image_id].append(tp)
    positives = {s['id']: sum(a['label'] == label and not a['ignore'] for a in s['gt']) for s in scenes}
    return {s['id']: (np.array(scores[s['id']], dtype=float), np.array(hits[s['id']], dtype=float), positives[s['id']])
            for s in scenes}


def ap_delta_ci(scenes, pred, pairs, reps=1000):
    """Image-level paired bootstrap for the change in 3-class mean AP@0.5 between two methods."""
    ids = [s['id'] for s in scenes]
    methods = {m for pair in pairs for m in pair}
    table = {m: {label: per_image(scenes, pred[m], label) for label in OBJECT_CORE} for m in methods}

    def mean_ap(method, sample):
        values = []
        for label in OBJECT_CORE:
            rows = table[method][label]
            chosen = [rows[ids[k]] for k in sample]
            values.append(ap_from(np.concatenate([c[0] for c in chosen]), np.concatenate([c[1] for c in chosen]),
                                  sum(c[2] for c in chosen)))
        return 100 * float(np.mean([v for v in values if v is not None]))

    rng = np.random.default_rng(543)
    draws = rng.integers(0, len(ids), size=(reps, len(ids)))
    full = np.arange(len(ids))
    result = {}
    for before, after in pairs:
        point = mean_ap(after, full) - mean_ap(before, full)
        boot = [mean_ap(after, d) - mean_ap(before, d) for d in draws]
        result[f'{before}_to_{after}'] = {'delta_ap50_points': point,
                                          'ci95': [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                                          'bootstrap_reps': reps}
    return result


def run(dataset, cache, detector, reference, output, phrase_cache='phrase-mps.jsonl'):
    manifest = json.loads((dataset / 'manifest.json').read_text())
    eligible = [r for r in manifest['images'] if r['infer']]
    test, fit, val = [[r for r in eligible if r['split'] == s] for s in ('test', 'fit', 'val')]
    geometry_training = [r for r in manifest['images'] if r['split'] in ('train', 'fit')]
    raw = full_cache(eligible, cache / f'{detector}.jsonl')
    phrase = full_cache(eligible, cache / phrase_cache)
    cca_file = cache / 'cca.jsonl'
    cca = read_cache(cca_file) if cca_file.exists() and detector == 'r50' else {}
    layout, prior = fit_layout(geometry_training), normalized_cooccurrence(geometry_training)
    designs = design(eligible, raw, phrase, layout, prior, cca)
    model = fit_decoders(fit, val, designs)
    pred = by_method({r['id']: decode_objects(r, designs[r['id']], model) for r in test})

    saved = json.loads(reference.read_text())['object_three_classes']
    check = {}
    for name in ('B0_nms', 'B0_calibrated', 'B4_scene', 'B6_B7_always', 'RQ4_gate_without_CCA'):
        got = evaluate(test, pred[name], OBJECT_CORE)['mAP50']
        check[name] = {'reproduced_mAP50': got, 'saved_mAP50': saved[name]['mAP50'],
                       'matches': abs(got - saved[name]['mAP50']) < 1e-6}
    print(json.dumps(check, indent=1), flush=True)

    image_ids = [r['id'] for r in test]
    state = {name: outcomes_at_threshold(test, pred[name]) for name in {m for c in COMPARISONS for m in c[:2]}}
    result = {'detector': detector, 'threshold': THRESHOLD, 'n_test_images': len(test),
              'reproduction_check': check, 'comparisons': {}}
    all_events = []
    for before, after, meaning in COMPARISONS:
        events = flip_events(test, state[before], state[after], cca)
        key = f'{before}_to_{after}'
        all_events += [{'comparison': key, **e} for e in events]
        result['comparisons'][key] = {
            'meaning': meaning,
            'overall': summarize(events, image_ids)['all'],
            'by_stratum': {axis: summarize(events, image_ids, axis)
                           for axis in ('class', 'size', 'crowding', 'congruence', 'local_evidence')}}
    result['ap_change_with_95ci'] = ap_delta_ci(test, pred, [
        ('B0_calibrated', 'B4_scene'), ('B0_calibrated', 'B5_npmi'), ('B0_calibrated', 'B6_B7_always'),
        ('B0_calibrated', 'RQ4_gate_without_CCA'), ('B4_scene', 'B6_B7_always'),
        ('B6_B7_always', 'RQ4_gate_without_CCA')])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'context_flips.json').write_text(json.dumps(result, indent=2) + '\n')
    fields = ['comparison', 'image', 'kind', 'class', 'size', 'crowding', 'congruence', 'local_evidence']
    with (output / 'context_flip_events.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_events)
    print(f'{detector}: wrote {output / "context_flips.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--detector', default='r50')
    parser.add_argument('--reference', type=Path, help='saved metrics.json used for the reproduction check')
    parser.add_argument('--phrase-cache', default='phrase-mps.jsonl', help='phrase cache file name inside CACHE')
    args = parser.parse_args()
    run(args.dataset, args.cache, args.detector, args.reference or args.output / 'metrics.json', args.output,
        args.phrase_cache)


if __name__ == '__main__':
    main()

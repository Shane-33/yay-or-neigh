"""Fit a reliability gate on the earlier pilot and evaluate on the fresh HICO scenes."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.special import logit

from experiment import save_json
from gate import apply_gate, fit_gate
from metrics import box_iou_one, flip_stats

sys.path.append(str(Path(__file__).resolve().parent.parent / 'hico_misbinding'))
from evaluate import PRIMARY_THRESHOLD, STRENGTH, boosted, match_predictions


def records(file):
    with file.open() as stream:
        return {row['image_id']: row for line in stream if (row := json.loads(line))}


def read_split(manifest, cache):
    scenes = {s['image_id']: s for s in json.loads(manifest.read_text())['images']}
    inference = records(cache / 'inference.jsonl')
    interventions = records(cache / 'interventions.jsonl')
    if set(scenes) != set(inference) or set(scenes) != set(interventions):
        raise ValueError('HICO sample and cached images differ')
    return [(scenes[id_], inference[id_], interventions[id_]) for id_ in sorted(scenes)]


def geometries(actor, target):
    aw, ah = actor[2] - actor[0], actor[3] - actor[1]
    ow, oh = target[2] - target[0], target[3] - target[1]
    scale = max(aw, ah, ow, oh, 1.0)
    dx = abs(actor[0] + actor[2] - target[0] - target[2]) / (2 * scale)
    dy = (actor[1] + actor[3] - target[1] - target[3]) / (2 * scale)
    return [dx, dy, math.log(max(ow * oh, 1.0) / max(aw * ah, 1.0)), box_iou_one(actor, [target])[0]]


def edge_features(record, edge, intervention):
    candidates = {d['id']: d for d in record['candidates']}
    native = {(h, o, v): (score, prob) for h, o, v, score, prob in record['pvic_relations']}
    a, b = [candidates[id_] for id_ in edge]
    native_score, native_verb = native.get((*edge, intervention['verb_id']), (0., 0.))
    common = [native_score, native_verb, intervention['verb_probability'], *geometries(a['box'], b['box'])]
    return [(d, [d['score'], partner['score'], is_actor, *common])
            for d, partner, is_actor in ((a, b, 1.), (b, a, 0.))]


def train_arrays(rows):
    features, base, increment, targets = [], [], [], []
    for scene, record, item in rows:
        intervention = item['intervention']
        for arm in ('correct', 'wrong'):
            for d, x in edge_features(record, intervention[arm], intervention):
                same = [g['box'] for g in scene['objects'] if g['label'] == d['label']]
                match = any(iou >= .50 for iou in box_iou_one(d['box'], same))
                features.append(x)
                base.append(logit(np.clip(d['score'], 1e-6, 1 - 1e-6)))
                increment.append(STRENGTH * intervention['verb_probability'])
                targets.append(float(match))
    return tuple(np.array(data) for data in (features, base, increment, targets))


def predict(rows, fit):
    flip_rows = {arm: [] for arm in ('correct', 'wrong')}
    totals = {arm: {'tp': 0, 'fp': 0, 'fn': 0} for arm in ('none', 'correct', 'wrong', 'correct_gated', 'wrong_gated')}
    gate_scores = {arm: [] for arm in flip_rows}
    for scene, record, item in rows:
        intervention = item['intervention']
        gt = scene['objects']
        known = {g['label'] for g in gt}
        candidates = [d for d in record['candidates'] if d['label'] in known]
        baseline = {d['id']: d['score'] for d in candidates}
        for k in totals['none']:
            totals['none'][k] += len(item['outcomes']['none'][k])
        for arm in flip_rows:
            scores = baseline.copy()
            if intervention:
                endpoints = edge_features(record, intervention[arm], intervention)
                weights = apply_gate(fit, np.asarray([x for _, x in endpoints]))
                gate_scores[arm].extend(weights.tolist())
                for (d, _), weight in zip(endpoints, weights, strict=True):
                    scores[d['id']] = boosted(d['score'], intervention['verb_probability'] * weight)
            accepted = [d for d in candidates if scores[d['id']] >= PRIMARY_THRESHOLD]
            gated = match_predictions(accepted, gt)
            unfiltered = item['outcomes'][arm]
            for k in totals[arm]:
                totals[arm][k] += len(unfiltered[k])
                totals[arm + '_gated'][k] += len(gated[k])
            before_fp, after_fp = set(unfiltered['fp']), set(gated['fp'])
            before_fn, after_fn = set(unfiltered['fn']), set(gated['fn'])
            flip_rows[arm].append({'id': scene['image_id'], 'added_fp': len(after_fp - before_fp),
                                   'removed_fp': len(before_fp - after_fp), 'recovered_gt': len(before_fn - after_fn),
                                   'lost_gt': len(after_fn - before_fn), 'fp_none': len(before_fp),
                                   'fp_context': len(after_fp), 'fn_none': len(before_fn), 'fn_context': len(after_fn)})
    return totals, {arm: flip_stats(x) for arm, x in flip_rows.items()}, {arm: float(np.median(x)) for arm, x in gate_scores.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('pilot_manifest', 'pilot_cache', 'test_manifest', 'test_cache', 'output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    pilot = read_split(args.pilot_manifest, args.pilot_cache)
    test = read_split(args.test_manifest, args.test_cache)
    if {r[0]['image_id'] for r in pilot} & {r[0]['image_id'] for r in test}:
        raise ValueError('Pilot and held-out HICO overlap')
    pilot = [r for r in pilot if r[2]['intervention']]
    random.Random(549).shuffle(pilot)
    split = min(len(pilot) - 1, max(1, round(len(pilot) * .75)))
    fit = fit_gate(train_arrays(pilot[:split]), train_arrays(pilot[split:]))
    totals, flips, gate_weights = predict(test, fit)
    save_json(args.output, {'fit_ids': [r[0]['image_id'] for r in pilot[:split]],
                            'validation_ids': [r[0]['image_id'] for r in pilot[split:]], 'test_n': len(test),
                            'threshold': PRIMARY_THRESHOLD, 'totals': totals, 'gate_error_flips': flips,
                            'median_gate_weight': gate_weights, 'gate': fit})


if __name__ == '__main__':
    main()

"""VOC-style box metrics, frozen NMS, and paired image-level error comparison."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_cache(path):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    result = {r['id']: r['pred'] for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate image ID in {path}')
    return result


def box_iou_one(box, others):
    others = np.asarray(others).reshape(-1, 4)
    if len(others) == 0:
        return np.zeros(0)
    box = np.asarray(box)
    cross = np.maximum(0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])).prod(axis=1)
    area = (box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(axis=1)
    return np.divide(cross, area - cross, out=np.zeros_like(cross, dtype=float), where=area > cross)


def suppression(rows, *, soft=False, max_per_class=30, minimum=0.01, threshold=0.5):
    by_label = defaultdict(list)
    # row 3 onward is arbitrary payload. Row 3 often holds an immutable candidate index.
    for row in rows:
        by_label[row[0]].append(row)
    output = []
    for group in by_label.values():
        scores = np.array([r[2] for r in group])
        boxes = np.array([r[1] for r in group])
        active = np.arange(len(group))
        for _ in range(max_per_class):
            if not len(active):
                break
            position = scores[active].argmax()
            best = active[position]
            if scores[best] < minimum:
                break
            current = list(group[best])
            current[2] = float(scores[best])
            output.append(current)
            active = np.delete(active, position)
            overlaps = box_iou_one(boxes[best], boxes[active])
            if soft:
                scores[active] *= np.exp(-(overlaps ** 2) / 0.5)
                active = active[scores[active] >= minimum]
            else:
                active = active[overlaps <= threshold]
    return output


def match(gt, predictions, label, threshold=0.5):
    # Predictions are ranked globally. Each non-difficult annotation can match only once.
    reference = {r['id']: [a for a in r['gt'] if a['label'] == label] for r in gt}
    boxes = {key: np.array([a['box'] for a in annotations]) for key, annotations in reference.items()}
    positives = sum(not a['ignore'] for group in reference.values() for a in group)
    ranked = [(row[2], scene['id'], ix, row) for scene in gt
              for ix, row in enumerate(predictions.get(scene['id'], ())) if row[0] == label]
    matched = defaultdict(set)
    outcomes = []
    for score, image_id, _, row in sorted(ranked, key=lambda r: -r[0]):
        ref = reference[image_id]
        overlaps = box_iou_one(row[1], boxes[image_id])
        best = int(np.argmax(overlaps)) if len(ref) else -1
        if best >= 0 and overlaps[best] >= threshold and ref[best]['ignore']:
            continue
        valid = best >= 0 and overlaps[best] >= threshold and best not in matched[image_id]
        if valid:
            matched[image_id].add(best)
        outcomes.append((score, image_id, int(valid), row[3] if len(row) > 3 else None, best if valid else None))
    return positives, outcomes


def pr_summary(positives, outcomes, precision_target=0.8):
    if positives == 0:
        return {'ap': None, 'n_gt': 0, 'n_pred': len(outcomes), 'recall_at_80_precision': None, 'ece': None}
    if not outcomes:
        return {'ap': 0.0, 'n_gt': positives, 'n_pred': 0, 'recall_at_80_precision': 0.0, 'ece': None}
    scores = np.array([item[0] for item in outcomes])
    hits = np.array([item[2] for item in outcomes])
    cumulative = hits.cumsum()
    recalls = cumulative / positives
    precision = cumulative / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(np.r_[0.0, recalls]) * envelope)
    ece = 0.0
    for subset in np.array_split(np.arange(len(scores)), min(10, len(scores))):
        ece += abs(scores[subset].mean() - hits[subset].mean()) * len(subset) / len(scores)
    return {'ap': float(ap), 'n_gt': positives, 'n_pred': len(outcomes),
            'recall_at_80_precision': float(np.max(recalls[precision >= precision_target], initial=0.0)),
            'ece': float(ece)}


def evaluate(gt, predictions, labels):
    per_class = {label: pr_summary(*match(gt, predictions, label)) for label in labels}
    valid = [r['ap'] for r in per_class.values() if r['ap'] is not None]
    recall = [r['recall_at_80_precision'] for r in per_class.values() if r['recall_at_80_precision'] is not None]
    return {'mAP50': float(np.mean(valid)) if valid else None,
            'macro_recall_at_80_precision': float(np.mean(recall)) if recall else None, 'per_class': per_class}


def pr_points(positives, outcomes):
    hits = np.array([r[2] for r in outcomes]).cumsum()
    return ([float(x) for x in hits / max(1, positives)],
            [float(x) for x in hits / np.arange(1, len(hits) + 1)])


def error_flips(scenes, methods, labels, threshold=0.5):
    events = {method: defaultdict(lambda: [set(), set()]) for method in methods}
    reference_keys = {s['id']: {(label, i) for label in labels
                               for i, ann in enumerate(a for a in s['gt'] if a['label'] == label) if not ann['ignore']}
                      for s in scenes}
    for method, predicted in methods.items():
        for label in labels:
            _, outcomes = match(scenes, predicted, label)
            for score, image_id, tp, candidate, gt_id in outcomes:
                if score >= threshold:
                    events[method][image_id][0 if tp else 1].add((label, gt_id if tp else candidate))
    baseline, revised = events.values()
    rows = []
    for scene in scenes:
        i = scene['id']
        tp0, fp0 = baseline[i]
        tp1, fp1 = revised[i]
        rows.append({'id': i, 'added_fp': len(fp1 - fp0), 'removed_fp': len(fp0 - fp1),
                     'recovered_gt': len(tp1 - tp0), 'lost_gt': len(tp0 - tp1),
                     'fp_none': len(fp0), 'fp_context': len(fp1), 'fn_none': len(reference_keys[i] - tp0),
                     'fn_context': len(reference_keys[i] - tp1)})
    return rows


def flip_stats(rows):
    if not rows:
        return {'n_images': 0}
    result = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'id'}
    rng = np.random.default_rng(543)
    indices = rng.integers(0, len(rows), size=(2000, len(rows)))
    for key in ('fp', 'fn'):
        delta = np.array([r[f'{key}_context'] - r[f'{key}_none'] for r in rows])
        result[f'net_{key}_95ci_per_100_images'] = np.percentile(delta[indices].mean(axis=1) * 100, [2.5, 97.5]).tolist()
    return {'n_images': len(rows), **result}

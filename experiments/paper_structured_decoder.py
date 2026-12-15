"""Paper-style visual phrase decoder on frozen modern UIUC detections referencing Sadeghi and Farhadi(2011)"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from data import OBJECTS, PHRASES
from decode import candidate_targets
from metrics import box_iou_one, evaluate, read_cache, suppression


CLASSES = (*OBJECTS, *PHRASES)
CORE = ('person', 'horse', 'bicycle')
FEATURE_DIM = 1 + 9 * len(CLASSES)
FEATURE_DESCRIPTION = {
    '0': 'candidate detector confidence',
    'neighbor_triplets': 'per detector class and spatial bin: neighbor confidence, IoU, neighbor-area / candidate-area',
    'spatial_bins': {'0': 'neighbor center above candidate', '1': 'neighbor center below candidate',
                     '2': 'boxes overlap'},
    'neighbor_selection': 'highest-confidence eligible neighbor per class and spatial bin',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def make_candidates(raw, *, minimum=0.01):
    """Apply classwise hard NMS, then attach each row's original cache ID."""
    indexed = [[row[0], row[1], float(row[2]), index]
               for index, row in enumerate(raw)]
    return suppression(indexed, max_per_class=30, minimum=minimum, threshold=0.5)


def hard_nms_baseline(raw, *, max_per_class, minimum):
    return suppression([[row[0], row[1], float(row[2]), index]
                        for index, row in enumerate(raw)],
                       max_per_class=max_per_class, minimum=minimum, threshold=0.5)


def paper_features(rows):
    """Build the paper's score + class-by-spatial-bin context features."""
    x = np.zeros((len(rows), FEATURE_DIM), dtype=np.float64)
    class_ids = np.asarray([CLASSES.index(row[0]) for row in rows], dtype=np.int64)
    if not rows:
        return x, class_ids

    boxes = np.asarray([row[1] for row in rows], dtype=np.float64)
    scores = np.asarray([row[2] for row in rows], dtype=np.float64)
    widths_heights = boxes[:, 2:] - boxes[:, :2]
    if np.any(widths_heights <= 0):
        raise ValueError('Candidate boxes must have positive width and height')
    areas = widths_heights.prod(axis=1)
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    x[:, 0] = scores
    candidate_indices = np.arange(len(rows))
    for i in range(len(rows)):
        ious = box_iou_one(boxes[i], boxes)
        # 2 means overlap; otherwise use vertical center position.
        relation = np.where(ious > 0, 2,
                            np.where(center_y < center_y[i], 0,
                                     np.where(center_y > center_y[i], 1, -1)))
        eligible = candidate_indices[(candidate_indices != i) & (relation >= 0)]
        if not len(eligible):
            continue
        ordered = eligible[np.argsort(-scores[eligible], kind='stable')]
        slots = 1 + 9 * class_ids[ordered] + 3 * relation[ordered]
        # The first occurrence of a slot in score order is its best neighbor.
        first_positions = np.sort(np.unique(slots, return_index=True)[1])
        selected = ordered[first_positions]
        selected_slots = slots[first_positions]
        x[i, selected_slots] = scores[selected]
        x[i, selected_slots + 1] = ious[selected]
        x[i, selected_slots + 2] = areas[selected] / areas[i]
    return x, class_ids


def fit_structured_hinge(x, class_ids, targets, c_value, max_iterations):
    """Fit category-specific weights for the factorized structured SVM.

    For candidate i, S_i(y_i=1) = w[c_i] dot x_i and S_i(y_i=0) = 0.
    The image score is the sum over candidates and the structured loss is
    Hamming loss. Loss-augmented inference therefore decomposes exactly into
    the binary hinge terms below; no approximate search over label vectors is
    needed. Difficult/ambiguous candidates (target=-1) are excluded.
    """
    keep = targets >= 0
    x = np.asarray(x[keep], dtype=np.float64)
    class_ids = np.asarray(class_ids[keep], dtype=np.int64)
    targets = np.asarray(targets[keep], dtype=np.int8)
    if not len(targets):
        raise ValueError('No non-ignored candidates available for decoder training')

    signs = 2.0 * targets - 1.0
    n = len(targets)
    weights0 = np.zeros((len(CLASSES), FEATURE_DIM), dtype=np.float64)

    def objective(flat_weights):
        weights = flat_weights.reshape(len(CLASSES), FEATURE_DIM)
        scores = np.einsum('ij,ij->i', x, weights[class_ids])
        margins = signs * scores
        active = margins < 1.0
        loss = np.maximum(0.0, 1.0 - margins)
        value = 0.5 * np.sum(weights * weights) + c_value * loss.mean()
        gradient = weights.copy()
        for class_id in np.unique(class_ids):
            mask = active & (class_ids == class_id)
            if np.any(mask):
                gradient[class_id] -= (c_value / n) * (x[mask].T @ signs[mask])
        return float(value), gradient.ravel()

    result = minimize(objective, weights0.ravel(), method='L-BFGS-B', jac=True,
                      options={'maxiter': max_iterations, 'ftol': 1e-12, 'gtol': 1e-8})
    weights = result.x.reshape(len(CLASSES), FEATURE_DIM)
    if not np.isfinite(weights).all():
        raise RuntimeError('Structured hinge optimization produced non-finite weights')
    return weights, {
        'success': bool(result.success),
        'status': int(result.status),
        'message': str(result.message),
        'iterations': int(result.nit),
        'objective': float(result.fun),
        'labeled_candidates': int(n),
        'positive_candidates': int(np.count_nonzero(targets == 1)),
        'negative_candidates': int(np.count_nonzero(targets == 0)),
    }


def score_candidates(rows, features, class_ids, weights):
    scores = np.einsum('ij,ij->i', features, weights[class_ids])
    ranked = [[row[0], row[1], float(score), row[3]]
              for row, score in zip(rows, scores, strict=True)]
    decoded = [row for row in ranked if row[2] > 0.0]
    return ranked, decoded


def metric_block(scenes, predictions):
    return {
        'objects_all_8': evaluate(scenes, predictions, OBJECTS),
        'objects_core_3': evaluate(scenes, predictions, CORE),
        'phrases_2': evaluate(scenes, predictions, PHRASES),
    }


def save_csv(path, metrics):
    rows = []
    for system, groups in metrics.items():
        for group, result in groups.items():
            for label, values in result['per_class'].items():
                rows.append({'system': system, 'group': group, 'class': label,
                             'ap50': values['ap'], 'n_gt': values['n_gt'],
                             'n_pred': values['n_pred']})
            valid = [values['ap'] for values in result['per_class'].values()
                     if values['ap'] is not None]
            rows.append({'system': system, 'group': group, 'class': 'mAP50',
                         'ap50': float(np.mean(valid)) if valid else None,
                         'n_gt': None, 'n_pred': None})
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['system', 'group', 'class', 'ap50', 'n_gt', 'n_pred'])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--detector', default='r50', help='object cache basename under results/uiuc')
    parser.add_argument('--phrase-cache', default='phrase-mps.jsonl',
                        help='phrase cache basename under results/uiuc')
    parser.add_argument('--c', type=float, default=10.0,
                        help='structured-hinge loss weight (first-version default: 10)')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--max-iterations', type=int, default=2000)
    parser.add_argument('--output', type=Path,
                        help='optional output directory; default is a new timestamped paper_decoder run')
    args = parser.parse_args()
    if args.c <= 0 or args.max_iterations < 1:
        parser.error('--c and --max-iterations must be positive')

    root = args.root.resolve()
    cache = root / 'results' / 'uiuc'
    manifest_path = root / 'data' / 'uiuc' / 'manifest.json'
    object_cache_path = cache / f'{args.detector}.jsonl'
    phrase_cache_path = cache / args.phrase_cache
    for path in (manifest_path, object_cache_path, phrase_cache_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest_digest = sha256(manifest_path)
    for cache_path, expected_detector in ((object_cache_path, args.detector),
                                          (phrase_cache_path, 'phrase')):
        meta_path = cache_path.with_suffix('.meta.json')
        if not meta_path.is_file():
            raise FileNotFoundError(f'Missing cache metadata: {meta_path}')
        cache_meta = json.loads(meta_path.read_text())
        if cache_meta.get('manifest_sha256') != manifest_digest:
            raise ValueError(f'Manifest hash mismatch for {cache_path}')
        if cache_meta.get('detector') != expected_detector:
            raise ValueError(f'Detector metadata mismatch for {cache_path}')

    manifest = json.loads(manifest_path.read_text())
    scenes = [row for row in manifest['images'] if row.get('infer', True)]
    fit_scenes = [row for row in scenes if row['split'] == 'fit']
    val_scenes = [row for row in scenes if row['split'] == 'val']
    test_scenes = [row for row in scenes if row['split'] == 'test']
    eval_scenes = val_scenes if args.split == 'val' else test_scenes
    if not fit_scenes or not eval_scenes:
        raise ValueError('UIUC manifest must provide fit and requested evaluation scenes')
    split_hashes = [{row['sha256'] for row in group}
                    for group in (fit_scenes, val_scenes, test_scenes)]
    if (split_hashes[0] & split_hashes[1] or split_hashes[0] & split_hashes[2]
            or split_hashes[1] & split_hashes[2]):
        raise ValueError('Fit, validation, and test image hashes must be disjoint')

    object_cache = read_cache(object_cache_path)
    phrase_cache = read_cache(phrase_cache_path)
    needed = {row['id'] for row in (*fit_scenes, *val_scenes, *eval_scenes)}
    if not needed <= object_cache.keys() or not needed <= phrase_cache.keys():
        raise ValueError('Object or phrase cache is missing a fit/evaluation image')

    packs = {}
    for scene in fit_scenes:
        image_id = scene['id']
        objects = make_candidates(object_cache[image_id])
        phrases = make_candidates(phrase_cache[image_id], minimum=0.05)
        rows = objects + phrases
        x, class_ids = paper_features(rows)
        targets = np.asarray(candidate_targets(rows, scene['gt']), dtype=np.int8)
        packs[image_id] = {'objects': objects, 'phrases': phrases, 'rows': rows,
                           'features': x, 'class_ids': class_ids, 'targets': targets}

    def training_arrays(training_scenes):
        return tuple(np.concatenate([packs[scene['id']][key] for scene in training_scenes])
                     for key in ('features', 'class_ids', 'targets'))

    fit_x, fit_ids, fit_y = training_arrays(fit_scenes)
    weights, training = fit_structured_hinge(fit_x, fit_ids, fit_y,
                                             args.c, args.max_iterations)

    baseline = {}
    ranked = {}
    decoded = {}
    prediction_rows = []
    for scene in eval_scenes:
        image_id = scene['id']
        objects = make_candidates(object_cache[image_id])
        phrases = make_candidates(phrase_cache[image_id], minimum=0.05)
        rows = objects + phrases
        x, class_ids = paper_features(rows)
        baseline[image_id] = (
            hard_nms_baseline(object_cache[image_id], max_per_class=30, minimum=0.01)
            + hard_nms_baseline(phrase_cache[image_id], max_per_class=30, minimum=0.05)
        )
        ranked[image_id], decoded[image_id] = score_candidates(
            rows, x, class_ids, weights)
        for row, is_kept in zip(ranked[image_id],
                                [row[2] > 0 for row in ranked[image_id]], strict=True):
            prediction_rows.append({'image_id': image_id, 'class': row[0], 'box_xyxy': row[1],
                                    'decoder_score': row[2], 'decoded_positive': is_kept,
                                    'candidate_id': row[3]})

    metrics = {
        'baseline_detector_hard_nms': metric_block(eval_scenes, baseline),
        'paper_decoder_ranked': metric_block(eval_scenes, ranked),
        'paper_decoder_positive_at_zero': metric_block(eval_scenes, decoded),
    }
    out = args.output or cache / 'paper_decoder' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (out / 'weights.json').write_text(json.dumps({
        'classes': CLASSES,
        'feature_description': FEATURE_DESCRIPTION,
        'c': args.c,
        'weights': weights.tolist(),
        'training': training,
    }, indent=2, allow_nan=False))
    (out / 'metadata.json').write_text(json.dumps({
        'algorithm': 'Sadeghi-Farhadi-style factorized structured max-margin decoder',
        'scope_note': 'Modern UIUC detector outputs; available phrase classes are the two riding phrases.',
        'args': {'detector': args.detector, 'phrase_cache': args.phrase_cache,
                 'split': args.split, 'c': args.c, 'max_iterations': args.max_iterations},
        'manifest_sha256': manifest_digest,
        'object_cache_sha256': sha256(object_cache_path),
        'phrase_cache_sha256': sha256(phrase_cache_path),
        'fit_images': [row['id'] for row in fit_scenes],
        'validation_images': [row['id'] for row in val_scenes],
        'evaluation_split': args.split,
        'evaluation_images': [row['id'] for row in eval_scenes],
        'classes': CLASSES,
        'feature_dimension': FEATURE_DIM,
        'labeling': 'same-class candidate IoU >= 0.50 is positive; difficult-only overlap is ignored',
        'candidate_pool': 'classwise hard NMS before context feature construction; no post-score NMS',
        'baseline': 'hard NMS applied separately to object and phrase cache responses',
        'decoder_output': 'the decoder scores NMS-filtered candidates; no post-score NMS is applied',
        'decoder_decision': 'retain candidate when its structured score is greater than zero',
        'training_objective': 'L2-regularized mean binary structured hinge; exact factorization under additive score and Hamming loss',
    }, indent=2, allow_nan=False))
    with (out / 'predictions.jsonl').open('w') as stream:
        for row in prediction_rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    save_csv(out / 'per_class_ap.csv', metrics)
    print(f'Wrote paper-style decoder run: {out}')
    print(f'Fit images: {len(fit_scenes)}; validation images: {len(val_scenes)}; '
          f'{args.split} evaluation images: {len(eval_scenes)}')
    print(f'C: {args.c}')
    print(f'Optimizer success: {training["success"]}; iterations: {training["iterations"]}')


if __name__ == '__main__':
    main()

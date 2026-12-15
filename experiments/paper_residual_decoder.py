"""Paper-adapted contextual residual rescoring for frozen UIUC detections.

Unlike paper_structured_decoder.py, this decoder keeps each object's
pre-decoding detector score as a fixed base score and learns only a contextual
correction. The correction scale and hinge regularization are selected on the
validation split. Object and phrase detector outputs remain frozen.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from data import OBJECTS, PHRASES
from decode import candidate_targets
from metrics import evaluate, read_cache
from paper_structured_decoder import (
    CORE,
    hard_nms_baseline,
    make_candidates,
    paper_features,
)


CLASSES = (*OBJECTS, *PHRASES)
CONTEXT_DIM = 9 * len(CLASSES)
DEFAULT_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
DEFAULT_ALPHA_VALUES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def features_for_object_candidates(objects, phrases, *, use_phrase_context):
    """Return object-only or object-plus-phrase context, excluding base score."""
    if use_phrase_context:
        all_features, _ = paper_features(objects + phrases)
        return all_features[:len(objects), 1:]
    object_features, _ = paper_features(objects)
    return object_features[:, 1:]


def fit_context_residual(context, class_ids, base_scores, targets, c_value, max_iterations):
    """Fit class-specific context weights with the detector score fixed at 1x."""
    keep = targets >= 0
    context = np.asarray(context[keep], dtype=np.float64)
    class_ids = np.asarray(class_ids[keep], dtype=np.int64)
    base_scores = np.asarray(base_scores[keep], dtype=np.float64)
    targets = np.asarray(targets[keep], dtype=np.int8)
    if not len(targets):
        raise ValueError('No non-ignored object candidates available for decoder training')

    signs = 2.0 * targets - 1.0
    n = len(targets)
    weights0 = np.zeros((len(CLASSES), CONTEXT_DIM), dtype=np.float64)

    def objective(flat_weights):
        weights = flat_weights.reshape(len(CLASSES), CONTEXT_DIM)
        context_adjustment = np.einsum('ij,ij->i', context, weights[class_ids])
        margins = signs * (base_scores + context_adjustment)
        active = margins < 1.0
        loss = np.maximum(0.0, 1.0 - margins)
        value = 0.5 * np.sum(weights * weights) + c_value * loss.mean()
        gradient = weights.copy()
        for class_id in np.unique(class_ids):
            mask = active & (class_ids == class_id)
            if np.any(mask):
                gradient[class_id] -= (c_value / n) * (context[mask].T @ signs[mask])
        return float(value), gradient.ravel()

    result = minimize(objective, weights0.ravel(), method='L-BFGS-B', jac=True,
                      options={'maxiter': max_iterations, 'ftol': 1e-12, 'gtol': 1e-8})
    weights = result.x.reshape(len(CLASSES), CONTEXT_DIM)
    if not np.isfinite(weights).all():
        raise RuntimeError('Residual decoder optimization produced non-finite weights')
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


def score_residual(rows, context, class_ids, weights, alpha):
    correction = np.einsum('ij,ij->i', context, weights[class_ids])
    scores = np.asarray([row[2] for row in rows], dtype=np.float64) + alpha * correction
    ranked = [[row[0], row[1], float(score), row[3]]
              for row, score in zip(rows, scores, strict=True)]
    kept = [row for row in ranked if row[2] > 0.0]
    return ranked, kept


def object_metrics(scenes, predictions):
    return {
        'objects_core_3': evaluate(scenes, predictions, CORE),
        'objects_all_8': evaluate(scenes, predictions, OBJECTS),
    }


def candidate_pack(scene, object_cache, phrase_cache, use_phrase_context, predecode_nms):
    image_id = scene['id']
    objects = make_candidates(object_cache[image_id], mode=predecode_nms, minimum=0.01)
    phrases = make_candidates(phrase_cache[image_id], mode=predecode_nms, minimum=0.05)
    context = features_for_object_candidates(
        objects, phrases, use_phrase_context=use_phrase_context)
    _, class_ids = paper_features(objects)
    return {
        'objects': objects,
        'context': context,
        'class_ids': class_ids,
        'base_scores': np.asarray([row[2] for row in objects], dtype=np.float64),
        'targets': (np.asarray(candidate_targets(objects, scene['gt']), dtype=np.int8)
                    if scene['split'] != 'test' else None),
    }


def arrays_for(scenes, packs):
    return tuple(np.concatenate([packs[scene['id']][key] for scene in scenes])
                 for key in ('context', 'class_ids', 'base_scores', 'targets'))


def main(default_predecode_nms='soft'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--detector', default='r50')
    parser.add_argument('--phrase-cache', default='phrase-mps.jsonl')
    parser.add_argument('--predecode-nms', choices=['hard', 'soft'], default=default_predecode_nms)
    parser.add_argument('--c-values', type=float, nargs='+', default=list(DEFAULT_C_VALUES))
    parser.add_argument('--alpha-values', type=float, nargs='+', default=list(DEFAULT_ALPHA_VALUES))
    parser.add_argument('--max-iterations', type=int, default=2000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.c_values) <= 0 or args.max_iterations < 1:
        parser.error('--c-values and --max-iterations must be positive')
    if any(alpha < 0 for alpha in args.alpha_values):
        parser.error('--alpha-values must be non-negative')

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
    if not fit_scenes or not val_scenes or not test_scenes:
        raise ValueError('UIUC manifest must provide fit, val, and test scenes')
    hashes = [{row['sha256'] for row in group}
              for group in (fit_scenes, val_scenes, test_scenes)]
    if hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2]:
        raise ValueError('Fit, validation, and test image hashes must be disjoint')

    object_cache = read_cache(object_cache_path)
    phrase_cache = read_cache(phrase_cache_path)
    needed = {row['id'] for row in (*fit_scenes, *val_scenes, *test_scenes)}
    if not needed <= object_cache.keys() or not needed <= phrase_cache.keys():
        raise ValueError('Object or phrase cache is missing a fit/evaluation image')

    model_packs = {}
    for variant, use_phrase in (('object_only', False), ('phrase_context', True)):
        print(f'Preparing {variant} features...', flush=True)
        packs = {}
        for index, scene in enumerate((*fit_scenes, *val_scenes), start=1):
            packs[scene['id']] = candidate_pack(
                scene, object_cache, phrase_cache, use_phrase_context=use_phrase,
                predecode_nms=args.predecode_nms)
            if index % 20 == 0 or index == len(fit_scenes) + len(val_scenes):
                print(f'  {variant}: {index}/{len(fit_scenes) + len(val_scenes)} images', flush=True)
        model_packs[variant] = packs

    validation_sweeps = {}
    selected = {}
    for variant in ('object_only', 'phrase_context'):
        packs = model_packs[variant]
        fit_context, fit_ids, fit_base, fit_y = arrays_for(fit_scenes, packs)
        candidates = []
        print(f'Tuning C and correction scale for {variant}...', flush=True)
        for c_value in sorted(set(args.c_values)):
            weights, training = fit_context_residual(
                fit_context, fit_ids, fit_base, fit_y, c_value, args.max_iterations)
            if not training['success']:
                print(f'  C={c_value} did not converge for {variant}; skipping it', flush=True)
                continue
            for alpha in sorted(set(args.alpha_values)):
                scaled = {}
                for scene in val_scenes:
                    pack = packs[scene['id']]
                    scaled[scene['id']], _ = score_residual(
                        pack['objects'], pack['context'], pack['class_ids'], weights, alpha=alpha)
                score = object_metrics(val_scenes, scaled)['objects_core_3']['mAP50']
                candidates.append((score, -alpha, -c_value, c_value, alpha, weights, training))
        if not candidates:
            raise RuntimeError(f'No converged validation fit for {variant}')
        best = max(candidates, key=lambda item: item[:3])
        _, _, _, selected_c, selected_alpha, _, _ = best
        validation_sweeps[variant] = [
            {'c': item[3], 'alpha': item[4],
             'validation_core_object_mAP50': item[0],
             'training': item[6]}
            for item in candidates
        ]
        selected[variant] = {'c': selected_c, 'alpha': selected_alpha,
                             'validation_core_object_mAP50': best[0]}
        print(f'  selected C={selected_c}, alpha={selected_alpha}, '
              f'validation core mAP={best[0]:.4f}', flush=True)

    # Refit on fit + validation after selecting C and alpha on validation.
    final_scenes = (*fit_scenes, *val_scenes)
    final_models = {}
    for variant in ('object_only', 'phrase_context'):
        packs = model_packs[variant]
        x, ids, base, targets = arrays_for(final_scenes, packs)
        weights, training = fit_context_residual(
            x, ids, base, targets, selected[variant]['c'], args.max_iterations)
        final_models[variant] = {'weights': weights, 'training': training}

    # Build test features once for each context configuration.
    test_predictions = {}
    prediction_rows = []
    baseline_hard = {}
    baseline_soft = {}
    for variant, use_phrase in (('object_only', False), ('phrase_context', True)):
        print(f'Scoring test images for {variant}...', flush=True)
        predictions = {}
        for index, scene in enumerate(test_scenes, start=1):
            pack = candidate_pack(scene, object_cache, phrase_cache,
                                  use_phrase_context=use_phrase,
                                  predecode_nms=args.predecode_nms)
            ranked, kept = score_residual(
                pack['objects'], pack['context'], pack['class_ids'],
                final_models[variant]['weights'], selected[variant]['alpha'])
            predictions[scene['id']] = ranked
            if variant == 'object_only':
                baseline_hard[scene['id']] = (
                    hard_nms_baseline(object_cache[scene['id']], max_per_class=30, minimum=0.01)
                    + hard_nms_baseline(phrase_cache[scene['id']], max_per_class=30, minimum=0.05)
                )
                baseline_soft[scene['id']] = (
                    make_candidates(object_cache[scene['id']], mode='soft', minimum=0.01)
                    + make_candidates(phrase_cache[scene['id']], mode='soft', minimum=0.05)
                )
            for row in ranked:
                prediction_rows.append({
                    'method': variant,
                    'image_id': scene['id'],
                    'class': row[0],
                    'box_xyxy': row[1],
                    'decoder_score': row[2],
                    'decoded_positive': row[2] > 0,
                    'candidate_id': row[3],
                })
            if index % 200 == 0 or index == len(test_scenes):
                print(f'  {variant}: {index}/{len(test_scenes)} images', flush=True)
        test_predictions[variant] = predictions

    baseline_predictions = {
        'baseline_detector_hard_nms': object_metrics(test_scenes, baseline_hard),
        'baseline_detector_soft_nms': object_metrics(test_scenes, baseline_soft),
    }
    metrics = dict(baseline_predictions)
    for variant, predictions in test_predictions.items():
        metrics[f'{variant}_decoder_ranked'] = object_metrics(test_scenes, predictions)

    output_name = ('paper_decoder_residual_hard_nms' if args.predecode_nms == 'hard'
                   else 'paper_decoder_residual')
    out = args.output or cache / output_name / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    weight_records = {}
    for variant, model in final_models.items():
        weight_records[variant] = {
            'weights': model['weights'].tolist(),
            'training': model['training'],
            'selected_c': selected[variant]['c'],
            'selected_alpha': selected[variant]['alpha'],
            'validation_core_object_mAP50': selected[variant]['validation_core_object_mAP50'],
        }
    (out / 'weights.json').write_text(json.dumps({
        'classes': CLASSES,
        'context_feature_description': 'paper_structured_decoder.py features excluding the candidate confidence column',
        'score_rule': f'{args.predecode_nms}-NMS detector score + alpha * learned_context_correction',
        'models': weight_records,
    }, indent=2, allow_nan=False))
    (out / 'validation_selection.json').write_text(json.dumps({
        'selected': selected,
        'sweep': validation_sweeps,
        'c_values': sorted(set(args.c_values)),
        'alpha_values': sorted(set(args.alpha_values)),
    }, indent=2, allow_nan=False))
    (out / 'metadata.json').write_text(json.dumps({
        'algorithm': 'paper-inspired contextual residual rescoring',
        'args': {'detector': args.detector, 'phrase_cache': args.phrase_cache,
                 'predecode_nms': args.predecode_nms,
                 'c_values': sorted(set(args.c_values)),
                 'alpha_values': sorted(set(args.alpha_values)),
                 'max_iterations': args.max_iterations},
        'manifest_sha256': manifest_digest,
        'object_cache_sha256': sha256(object_cache_path),
        'phrase_cache_sha256': sha256(phrase_cache_path),
        'fit_images': [row['id'] for row in fit_scenes],
        'validation_images': [row['id'] for row in val_scenes],
        'evaluation_images': [row['id'] for row in test_scenes],
        'candidate_pool': f'{args.predecode_nms} NMS before features; object candidates are the only decoder outputs',
        'soft_nms': 'same-class Gaussian score decay exp(-IoU^2 / 0.5), score floors 0.01 objects and 0.05 phrases, maximum 30 per class',
        'training_labels': 'same-class object candidate IoU >= 0.50 is positive; difficult-only overlap is ignored',
        'score_rule': f'original {args.predecode_nms}-NMS object score is fixed at coefficient 1; learned paper-context correction is scaled by alpha selected on validation',
        'variants': {
            'object_only': 'paper context features use object detections only',
            'phrase_context': 'paper context features include phrase detections; phrases are not decoder outputs',
        },
    }, indent=2))
    with (out / 'predictions.jsonl').open('w') as stream:
        for row in prediction_rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(f'Saved residual decoder run: {out}')
    for variant in ('object_only', 'phrase_context'):
        print(f'{variant}: C={selected[variant]["c"]}, alpha={selected[variant]["alpha"]}, '
              f'test core mAP={metrics[f"{variant}_decoder_ranked"]["objects_core_3"]["mAP50"]:.4f}')
    print(f'Pre-decoding NMS: {args.predecode_nms}')


if __name__ == '__main__':
    main()

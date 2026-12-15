"""Compare the saved R50 B-series decoder and residual runs."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import expit

from data import OBJECTS
from decode import features as build_features, linear
from metrics import evaluate, match, read_cache, suppression
from paper_structured_decoder import make_candidates

CORE = ('person', 'horse', 'bicycle')
BOOTSTRAP_SEED = 543
SCENE_COLS = list(range(17))
RELATION_COLS = [*SCENE_COLS, 18]


def direct_candidates(rows):
    return suppression([[r[0], r[1], r[2], i, r[3], r[4]] for i, r in enumerate(rows)],
                       max_per_class=30, minimum=.05)


def build_b6_design(scenes, objects, phrases, layout, prior, cca):
    """Build only the B-series features needed here, without importing its torch gate module."""
    return {
        scene['id']: build_features(
            scene, objects[scene['id']], direct_candidates(phrases.get(scene['id'], ())),
            layout, prior, cca.get(scene['id'], {}))
        for scene in scenes
    }

def latest_run(root, folder):
    parent = root / 'results' / 'uiuc' / folder
    runs = sorted((path for path in parent.iterdir() if path.is_dir()),
                  key=lambda path: path.name, reverse=True)
    if not runs:
        raise FileNotFoundError(f'No saved runs in {parent}')
    return runs[0]


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def scalar(metrics, group, method, key='mAP50'):
    return float(metrics[group][method][key])


def read_prediction_file(path, methods):
    result = {method: {} for method in methods}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            method = row['method']
            if method not in result:
                continue
            result[method].setdefault(row['image_id'], []).append(
                [row['class'], row['box_xyxy'], float(row['decoder_score']), row['candidate_id']])
    return result


def weighted_ap_batch(hits, image_indices, positives_by_image, draws, chunk_size=64):
    """Image-bootstrap AP with repeated sampled images represented by weights."""
    values = np.zeros(len(draws), dtype=np.float64)
    for start in range(0, len(draws), chunk_size):
        sample = draws[start:start + chunk_size]
        denominators = sample @ positives_by_image
        outcome_weights = sample[:, image_indices].astype(np.float64)
        weighted_hits = outcome_weights * hits[None, :]
        tp = np.cumsum(weighted_hits, axis=1)
        fp_and_tp = np.cumsum(outcome_weights, axis=1)
        precision = np.divide(tp, fp_and_tp, out=np.zeros_like(tp), where=fp_and_tp > 0)
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        values[start:start + len(sample)] = np.divide(
            np.sum(weighted_hits * envelope, axis=1), denominators,
            out=np.zeros(len(sample), dtype=np.float64), where=denominators > 0)
    return values


def bootstrap_method_aps(scenes, predictions, labels, draws, image_index):
    result = {}
    for label in labels:
        positives, outcomes = match(scenes, predictions, label)
        hits = np.asarray([item[2] for item in outcomes], dtype=np.float64)
        ids = np.asarray([image_index[item[1]] for item in outcomes], dtype=np.int64)
        positive_counts = np.asarray([
            sum(a['label'] == label and not a['ignore'] for a in scene['gt'])
            for scene in scenes
        ], dtype=np.float64)
        boot = weighted_ap_batch(hits, ids, positive_counts, draws)
        point = float(evaluate(scenes, predictions, (label,))['per_class'][label]['ap'])
        result[label] = {'point': point, 'bootstrap': boot}
    return result


def aggregate_bootstrap(class_results, labels):
    return np.mean(np.stack([class_results[label]['bootstrap'] for label in labels]), axis=0)


def ci_record(method_a, method_b, group, values_a, values_b, point_delta_pp):
    diff = values_b - values_a
    return {
        'comparison': f'{method_b} - {method_a}',
        'reference': method_a,
        'method': method_b,
        'metric': group,
        'delta_pp': float(point_delta_pp),
        'ci95_low_pp': 100.0 * float(np.percentile(diff, 2.5)),
        'ci95_high_pp': 100.0 * float(np.percentile(diff, 97.5)),
    }


def collect_rows(methods, bootstrap, references):
    rows = []
    for index, (name, info) in enumerate(methods.items(), start=1):
        reference = references.get(name)
        metrics = info['metrics']
        core = float(metrics['objects_core_3']['mAP50'])
        all8 = float(metrics['objects_all_8']['mAP50'])
        ref_metrics = methods[reference]['metrics'] if reference else None
        row = {
            'step': index,
            'method': name,
            'family': info['family'],
            'candidate_pool': info['candidate_pool'],
            'core_mAP50': core,
            'all8_mAP50': all8,
            'reference': reference,
            'delta_core_vs_reference_pp': None if ref_metrics is None else 100.0 * (
                core - float(ref_metrics['objects_core_3']['mAP50'])),
            'delta_all8_vs_reference_pp': None if ref_metrics is None else 100.0 * (
                all8 - float(ref_metrics['objects_all_8']['mAP50'])),
        }
        if reference:
            for metric, label, key in (('core', 'core 3', 'core'), ('all8', 'all 8', 'all8')):
                ci = bootstrap[(reference, name, key)]
                row[f'{metric}_ci95_low_pp'] = ci['ci95_low_pp']
                row[f'{metric}_ci95_high_pp'] = ci['ci95_high_pp']
        else:
            row.update({'core_ci95_low_pp': None, 'core_ci95_high_pp': None,
                        'all8_ci95_low_pp': None, 'all8_ci95_high_pp': None})
        rows.append(row)
    return rows


def collect_class_rows(methods, references):
    rows = []
    for method, info in methods.items():
        reference_name = references.get(method)
        current = info['metrics']['objects_all_8']['per_class']
        reference = (methods[reference_name]['metrics']['objects_all_8']['per_class']
                     if reference_name else None)
        for category, values in current.items():
            if category == 'mAP50':
                continue
            reference_ap = reference[category]['ap'] if reference else None
            ap = values['ap']
            rows.append({
                'method': method,
                'family': info['family'],
                'candidate_pool': info['candidate_pool'],
                'category': category,
                'ap50': ap,
                'reference': reference_name,
                'delta_vs_reference_pp': None if reference_ap is None or ap is None
                else 100.0 * (ap - reference_ap),
            })
    return rows


def phrase_contribution_rows(methods, residual_names):
    rows = []
    for mode in ('hard', 'soft'):
        object_name = residual_names[(mode, 'object_only')]
        phrase_name = residual_names[(mode, 'phrase_context')]
        object_classes = methods[object_name]['metrics']['objects_all_8']['per_class']
        phrase_classes = methods[phrase_name]['metrics']['objects_all_8']['per_class']
        for category in OBJECTS:
            object_ap = object_classes[category]['ap']
            phrase_ap = phrase_classes[category]['ap']
            rows.append({
                'candidate_pool': f'{mode} NMS',
                'category': category,
                'object_context_ap50': object_ap,
                'object_plus_phrase_context_ap50': phrase_ap,
                'phrase_context_delta_pp': None if object_ap is None or phrase_ap is None
                else 100.0 * (phrase_ap - object_ap),
            })
    return rows


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def full_object_metrics(scenes, predictions):
    return {
        'objects_core_3': evaluate(scenes, predictions, CORE),
        'objects_all_8': evaluate(scenes, predictions, OBJECTS),
    }


def read_residual_predictions(run_dir):
    methods = read_prediction_file(run_dir / 'predictions.jsonl',
                                   ('object_only', 'phrase_context'))
    return {
        'object_only': methods['object_only'],
        'phrase_context': methods['phrase_context'],
    }


def reconstruct_b_series(test_scenes, manifest, cache, detector, phrase_cache_name,
                         fitted_parameters):
    """Recreate B0/B1/B4/B6 from saved B6 parameters and frozen detections."""
    raw = read_cache(cache / f'{detector}.jsonl')
    phrase = read_cache(cache / phrase_cache_name)
    saved = read_json(fitted_parameters)
    layout = {
        name: {kind: (np.asarray(pair[0]), np.asarray(pair[1]))
               for kind, pair in groups.items()}
        for name, groups in saved['layout'].items()
    }
    prior = np.asarray(saved['npmi'], dtype=np.float64)
    models = saved['models']
    b6_designs = build_b6_design(test_scenes, raw, phrase, layout, prior, {})
    result = {name: {} for name in (
        'B0 detector + hard NMS',
        'B1 detector + Soft-NMS',
        'B4 scene-context calibration',
        'B6 scene + relation rescoring',
    )}
    candidate_audit = {'hard_object_candidate_rows_compared': 0,
                       'hard_phrase_candidate_rows_compared': 0,
                       'object_candidate_pool_matches_hard_residual': True,
                       'phrase_candidate_pool_matches_hard_residual': True}
    for scene in test_scenes:
        image_id = scene['id']
        bundle = b6_designs[image_id]
        result['B0 detector + hard NMS'][image_id] = bundle['objects']
        result['B1 detector + Soft-NMS'][image_id] = suppression(
            [[*row, index] for index, row in enumerate(raw[image_id])],
            soft=True, max_per_class=30, minimum=0.01, threshold=0.5)
        b4_scores = expit(linear(models['scene'], bundle['x'][:, SCENE_COLS]))
        b6_scores = expit(linear(models['bidirectional'], bundle['x'][:, RELATION_COLS]))
        result['B4 scene-context calibration'][image_id] = [
            [*row[:2], float(score), *row[3:]]
            for row, score in zip(bundle['objects'], b4_scores, strict=True)
        ]
        result['B6 scene + relation rescoring'][image_id] = [
            [*row[:2], float(score), *row[3:]]
            for row, score in zip(bundle['objects'], b6_scores, strict=True)
        ]

        hard_expected = make_candidates(raw[image_id], mode='hard', minimum=0.01)
        b6_object_ids = [int(row[-1]) for row in bundle['objects']]
        expected_object_ids = [int(row[3]) for row in hard_expected]
        if b6_object_ids != expected_object_ids:
            candidate_audit['object_candidate_pool_matches_hard_residual'] = False
        candidate_audit['hard_object_candidate_rows_compared'] += len(hard_expected)

        phrase_expected = make_candidates(phrase[image_id], mode='hard', minimum=0.05)
        b6_phrase_ids = [int(row[3]) for row in bundle['direct']]
        expected_phrase_ids = [int(row[3]) for row in phrase_expected]
        if b6_phrase_ids != expected_phrase_ids:
            candidate_audit['phrase_candidate_pool_matches_hard_residual'] = False
        candidate_audit['hard_phrase_candidate_rows_compared'] += len(phrase_expected)

    return result, candidate_audit


def baseline_agreement(saved_b6, methods):
    comparisons = (
        ('B0 detector + hard NMS', 'B0_nms'),
        ('B1 detector + Soft-NMS', 'B1_soft_nms'),
        ('B4 scene-context calibration', 'B4_scene'),
        ('B6 scene + relation rescoring', 'B6_B7_always'),
    )
    audit = {}
    max_difference = 0.0
    for method_name, saved_name in comparisons:
        current = methods[method_name]['metrics']
        saved_core = saved_b6['object_three_classes'][saved_name]
        saved_all = saved_b6['object_eight_classes'][saved_name]
        deltas = {}
        for current_group, saved_group in (('objects_core_3', saved_core),
                                           ('objects_all_8', saved_all)):
            current_result = current[current_group]
            delta = abs(float(current_result['mAP50']) - float(saved_group['mAP50']))
            max_difference = max(max_difference, delta)
            deltas[f'{current_group}_mAP50'] = delta
            for category, values in current_result['per_class'].items():
                if values['ap'] is None or saved_group['per_class'][category]['ap'] is None:
                    continue
                class_delta = abs(float(values['ap']) - float(saved_group['per_class'][category]['ap']))
                max_difference = max(max_difference, class_delta)
                deltas[f'{current_group}_{category}_ap'] = class_delta
        audit[method_name] = deltas
    audit['max_absolute_ap_difference'] = max_difference
    audit['matches_saved_b_series_metrics'] = max_difference < 1e-10
    return audit


def residual_baseline_agreement(saved_b6, hard_metrics, soft_metrics):
    pairs = (
        ('hard', hard_metrics['baseline_detector_hard_nms'],
         saved_b6['object_three_classes']['B0_nms'],
         saved_b6['object_eight_classes']['B0_nms']),
        ('soft', soft_metrics['baseline_detector_soft_nms'],
         saved_b6['object_three_classes']['B1_soft_nms'],
         saved_b6['object_eight_classes']['B1_soft_nms']),
    )
    results = {}
    for name, candidate, ref_core, ref_all in pairs:
        deltas = []
        for group, reference in (('objects_core_3', ref_core), ('objects_all_8', ref_all)):
            result = candidate[group]
            deltas.append(abs(float(result['mAP50']) - float(reference['mAP50'])))
            for label, values in result['per_class'].items():
                a, b = values['ap'], reference['per_class'][label]['ap']
                if a is not None and b is not None:
                    deltas.append(abs(float(a) - float(b)))
        results[name] = {'max_absolute_ap_difference': max(deltas, default=0.0),
                         'matches_per_class_and_aggregate': max(deltas, default=0.0) < 1e-10}
    return results


def paired_bootstrap(scenes, methods, bootstrap_reps, seed):
    n = len(scenes)
    image_index = {scene['id']: index for index, scene in enumerate(scenes)}
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, np.full(n, 1.0 / n), size=bootstrap_reps)
    class_results = {
        name: bootstrap_method_aps(scenes, entry['predictions'], OBJECTS, draws, image_index)
        for name, entry in methods.items()
    }
    series = {}
    point_series = {}
    for name, outcomes in class_results.items():
        series[name] = {
            'core': aggregate_bootstrap(outcomes, CORE),
            'all8': aggregate_bootstrap(outcomes, OBJECTS),
        }
        point_series[name] = {
            'core': float(np.mean([outcomes[label]['point'] for label in CORE])),
            'all8': float(np.mean([outcomes[label]['point'] for label in OBJECTS
                                   if outcomes[label]['point'] is not None])),
        }
    pairs = (
        ('B0 detector + hard NMS', 'B1 detector + Soft-NMS'),
        ('B0 detector + hard NMS', 'B4 scene-context calibration'),
        ('B4 scene-context calibration', 'B6 scene + relation rescoring'),
        ('B0 detector + hard NMS', 'B6 scene + relation rescoring'),
        ('B0 detector + hard NMS', 'Residual Hard-NMS · object context'),
        ('B0 detector + hard NMS', 'Residual Hard-NMS · object + phrase context'),
        ('B6 scene + relation rescoring', 'Residual Hard-NMS · object context'),
        ('B6 scene + relation rescoring', 'Residual Hard-NMS · object + phrase context'),
        ('Residual Hard-NMS · object context', 'Residual Hard-NMS · object + phrase context'),
        ('B1 detector + Soft-NMS', 'Residual Soft-NMS · object context'),
        ('B1 detector + Soft-NMS', 'Residual Soft-NMS · object + phrase context'),
        ('Residual Soft-NMS · object context', 'Residual Soft-NMS · object + phrase context'),
    )
    intervals = []
    index = {}
    for first, second in pairs:
        for group in ('core', 'all8'):
            rec = ci_record(first, second, group, series[first][group], series[second][group],
                            100.0 * (point_series[second][group] - point_series[first][group]))
            intervals.append(rec)
            index[(first, second, group)] = rec
    return intervals, index, {'replicates': bootstrap_reps, 'seed': seed,
                              'conditional_on_fitted_models': True,
                              'unit': 'paired image-level bootstrap',
                              'method_note': 'Repeated images are represented with image multiplicity weights.'}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_fit_summary(run_dir):
    selection = read_json(run_dir / 'validation_selection.json')['selected']
    weights = read_json(run_dir / 'weights.json')['models']
    result = {}
    for variant, selected in selection.items():
        final_fit = weights[variant].get('training', {})
        result[variant] = {
            'selected_C': selected['c'],
            'selected_alpha': selected['alpha'],
            'validation_core_mAP50': selected['validation_core_object_mAP50'],
            'final_fit_success': final_fit.get('success'),
            'final_fit_iterations': final_fit.get('iterations'),
            'final_fit_message': final_fit.get('message'),
        }
    return result


def write_markdown(path, rows, sources, audit, fit_summaries, bootstrap_info, phrase_rows):
    lines = [
        '# B6 vs. paper-inspired residual decoder',
        '',
        'All mAP@0.5 values use the UIUC R50 test split (1,544 images). Results are ranked detections; the residual decoder’s training labels are binary, but this report does not threshold outputs at zero.',
        '',
        '| Step | Method | Candidate pool | Reference | Core 3 mAP@0.5 | All 8 mAP@0.5 | Δ core | Δ all 8 | Paired 95% CI, core | Paired 95% CI, all 8 |',
        '|---:|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        delta_core = '—' if row['delta_core_vs_reference_pp'] is None else f"{row['delta_core_vs_reference_pp']:+.2f} pp"
        delta_all = '—' if row['delta_all8_vs_reference_pp'] is None else f"{row['delta_all8_vs_reference_pp']:+.2f} pp"
        core_ci = ('—' if row['core_ci95_low_pp'] is None else
                   f"[{row['core_ci95_low_pp']:+.2f}, {row['core_ci95_high_pp']:+.2f}] pp")
        all_ci = ('—' if row['all8_ci95_low_pp'] is None else
                  f"[{row['all8_ci95_low_pp']:+.2f}, {row['all8_ci95_high_pp']:+.2f}] pp")
        lines.append(f"| {row['step']} | {row['method']} | {row['candidate_pool']} | {row['reference'] or '—'} | {row['core_mAP50']:.2%} | {row['all8_mAP50']:.2%} | {delta_core} | {delta_all} | {core_ci} | {all_ci} |")
    lines.extend([
        '',
        f"The intervals use {bootstrap_info['replicates']:,} paired image-level bootstrap replicates (seed {bootstrap_info['seed']}), with the fitted models held fixed. They quantify test-image sampling variation, not training or hyperparameter-selection uncertainty.",
        '',
        '## Algorithm steps and what differs',
        '',
        '| Method | Candidate generation | Score used for ranking | Context |',
        '|---|---|---|---|',
        '| B0 | Detector + hard NMS | Detector confidence | None |',
        '| B1 | Detector + Soft-NMS | Soft-decayed detector confidence | None |',
        '| B4 | B0 hard-NMS pool | Learned scene-context score | Scene-wide object scores and class co-occurrence |',
        '| B6 | B0 hard-NMS pool | Learned scene + relation score | B4 features plus phrase/layout-derived relation message |',
        '| Residual object-only | Hard or soft pre-decoding pool | Original candidate confidence + α × learned correction | Paper-style neighboring detections, objects only |',
        '| Residual phrase-context | Same as its paired residual object-only run | Same confidence-preserving score rule | Paper-style context includes phrase detections; phrases are context, not outputs |',
        '',
        'B6 learns a full logistic rescoring function. The residual decoder fixes the detector confidence coefficient at 1 and learns only a context correction, scaled by α chosen on validation. So the residual method keeps the paper-inspired local context representation while using frozen modern detector outputs; B6 is a distinct scene/relation rescoring baseline.',
        '',
        'Phrase-context minus object-only is the phrase contribution within each residual candidate pool. It is not a controlled estimate of a phrase detector’s standalone accuracy. Comparing hard residual against B6 is the closest same-candidate-pool comparison; soft residual versus B6 changes both candidate generation and scoring.',
        '',
        '## Phrase-context contribution by category',
        '',
        '| Candidate pool | Category | Object context AP@0.5 | Object + phrase context AP@0.5 | Phrase-context Δ |',
        '|---|---|---:|---:|---:|',
    ])
    for row in phrase_rows:
        delta = '—' if row['phrase_context_delta_pp'] is None else f"{row['phrase_context_delta_pp']:+.2f} pp"
        lines.append(f"| {row['candidate_pool']} | {row['category']} | {row['object_context_ap50']:.2%} | {row['object_plus_phrase_context_ap50']:.2%} | {delta} |")
    lines.extend([
        '',
        '## Candidate and saved-result checks',
        '',
        f"- Rebuilt B0/B1/B4/B6 APs match saved B-series per-class and aggregate APs: **{audit['b_series']['matches_saved_b_series_metrics']}** (maximum absolute AP difference {audit['b_series']['max_absolute_ap_difference']:.3g}).",
        f"- Residual hard-NMS baseline matches saved B0 at aggregate and per-class AP: **{audit['residual_baselines']['hard']['matches_per_class_and_aggregate']}**.",
        f"- Residual Soft-NMS baseline matches saved B1 at aggregate and per-class AP: **{audit['residual_baselines']['soft']['matches_per_class_and_aggregate']}**.",
        f"- Rebuilt object/phrase candidate IDs match the hard residual candidate construction: **{audit['candidate_pools']['object_candidate_pool_matches_hard_residual']} / {audit['candidate_pools']['phrase_candidate_pool_matches_hard_residual']}**.",
        '',
        'B-series metrics were reconstructed from the saved B6 fit parameters and the current frozen caches because the B-series run did not save its historical cache hashes or test image IDs. Exact reproduction of its saved per-class APs verifies the scoring reconstruction against those saved metrics. Residual runs record manifest/cache hashes; see `comparison.json` for the hash values.',
        '',
        '## Selected residual settings',
        '',
        '| Run | Variant | C | α | Validation core mAP@0.5 | Final fit converged | Iterations |',
        '|---|---|---:|---:|---:|---|---:|',
    ])
    for run_name, summary in fit_summaries.items():
        for variant, data in summary.items():
            lines.append(f"| {run_name} | {variant} | {data['selected_C']:g} | {data['selected_alpha']:g} | {data['validation_core_mAP50']:.2%} | {data['final_fit_success']} | {data['final_fit_iterations']} |")
    lines.extend(['', '## Source runs', ''])
    lines.extend(f"- {label}: `{value}`" for label, value in sources.items())
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--b6-metrics', type=Path)
    parser.add_argument('--hard-run', type=Path)
    parser.add_argument('--soft-run', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--detector', default='r50')
    parser.add_argument('--phrase-cache', default='phrase-mps.jsonl')
    parser.add_argument('--bootstrap-reps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=BOOTSTRAP_SEED)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    b6_path = (args.b6_metrics or root / 'results' / 'uiuc' / 'r50_analysis' / 'metrics.json').resolve()
    hard_run = (args.hard_run or latest_run(root, 'paper_decoder_residual_hard_nms')).resolve()
    soft_run = (args.soft_run or latest_run(root, 'paper_decoder_residual')).resolve()
    dataset = (args.dataset or root / 'data' / 'uiuc').resolve()
    cache = (args.cache or root / 'results' / 'uiuc').resolve()
    parameters_path = root / 'results' / 'uiuc' / 'r50_analysis' / 'fitted_parameters.json'
    if not parameters_path.exists():
        raise FileNotFoundError(f'Missing B-series fitted parameters: {parameters_path}')
    b6 = read_json(b6_path)
    manifest_path = dataset / 'manifest.json'
    manifest = read_json(manifest_path)
    eligible = [row for row in manifest['images'] if row.get('infer', True)]
    test_scenes = [row for row in eligible if row['split'] == 'test']
    split_ids = {split: [row['id'] for row in eligible if row['split'] == split]
                 for split in ('fit', 'val', 'test')}
    hard = {'metadata': read_json(hard_run / 'metadata.json'),
            'metrics': read_json(hard_run / 'metrics.json')}
    soft = {'metadata': read_json(soft_run / 'metadata.json'),
            'metrics': read_json(soft_run / 'metrics.json')}
    for label, run in (('hard residual', hard), ('soft residual', soft)):
        run['paths'] = {'manifest': str(manifest_path)}
        if set(run['metadata']['evaluation_images']) != set(split_ids['test']):
            raise ValueError(f'{label} evaluation image IDs do not match the current UIUC test split')
        if set(run['metadata']['fit_images']) != set(split_ids['fit']):
            raise ValueError(f'{label} fit image IDs do not match the current UIUC fit split')
        if set(run['metadata']['validation_images']) != set(split_ids['val']):
            raise ValueError(f'{label} validation image IDs do not match the current UIUC validation split')
        if run['metadata']['manifest_sha256'] != sha256(manifest_path):
            raise ValueError(f'{label} manifest hash does not match the current UIUC manifest')
        if run['metadata']['object_cache_sha256'] != sha256(cache / f"{run['metadata']['args']['detector']}.jsonl"):
            raise ValueError(f'{label} object cache hash does not match the current frozen cache')
        if run['metadata']['phrase_cache_sha256'] != sha256(cache / run['metadata']['args']['phrase_cache']):
            raise ValueError(f'{label} phrase cache hash does not match the current frozen cache')
    if hard['metadata']['args']['predecode_nms'] != 'hard':
        raise ValueError(f'Expected hard-NMS residual run, got {hard["metadata"]["args"]["predecode_nms"]}')
    soft_mode = soft['metadata'].get('args', {}).get('predecode_nms', 'soft')
    if soft_mode != 'soft':
        raise ValueError(f'Expected Soft-NMS residual run, got {soft_mode}')

    if args.bootstrap_reps < 100:
        raise ValueError('--bootstrap-reps must be at least 100')
    rebuilt, candidate_audit = reconstruct_b_series(
        test_scenes, manifest, cache, args.detector, args.phrase_cache, parameters_path)
    methods = {}
    for name, predictions in rebuilt.items():
        methods[name] = {'family': 'B-series',
                         'candidate_pool': 'soft NMS' if name == 'B1 detector + Soft-NMS' else 'hard NMS',
                         'predictions': predictions, 'metrics': full_object_metrics(test_scenes, predictions)}
    hard_predictions = read_residual_predictions(hard_run)
    soft_predictions = read_residual_predictions(soft_run)
    residual_names = {}
    for mode, predictions, run in (('hard', hard_predictions, hard), ('soft', soft_predictions, soft)):
        for variant, prediction_map in predictions.items():
            display = f"Residual {mode.title()}-NMS · {'object context' if variant == 'object_only' else 'object + phrase context'}"
            metric_key = f'{variant}_decoder_ranked'
            metrics = run['metrics'][metric_key]
            # The saved outputs are the ranked object rows; scores and candidate IDs stay intact.
            methods[display] = {'family': f'Residual {mode.title()}-NMS',
                                'candidate_pool': f'{mode} NMS', 'predictions': prediction_map,
                                'metrics': metrics}
            residual_names[(mode, variant)] = display
    references = {
        'B1 detector + Soft-NMS': 'B0 detector + hard NMS',
        'B4 scene-context calibration': 'B0 detector + hard NMS',
        'B6 scene + relation rescoring': 'B0 detector + hard NMS',
        residual_names[('hard', 'object_only')]: 'B0 detector + hard NMS',
        residual_names[('hard', 'phrase_context')]: 'B0 detector + hard NMS',
        residual_names[('soft', 'object_only')]: 'B1 detector + Soft-NMS',
        residual_names[('soft', 'phrase_context')]: 'B1 detector + Soft-NMS',
    }
    bootstrap_intervals, bootstrap_index, bootstrap_info = paired_bootstrap(
        test_scenes, methods, args.bootstrap_reps, args.seed)
    rows = collect_rows(methods, bootstrap_index, references)
    class_rows = collect_class_rows(methods, references)
    phrase_rows = phrase_contribution_rows(methods, residual_names)
    bseries_audit = baseline_agreement(b6, methods)
    residual_audit = residual_baseline_agreement(b6, hard['metrics'], soft['metrics'])
    if not bseries_audit['matches_saved_b_series_metrics']:
        raise ValueError('Reconstructed B-series results do not reproduce saved metrics')
    if not residual_audit['hard']['matches_per_class_and_aggregate'] or not residual_audit['soft']['matches_per_class_and_aggregate']:
        raise ValueError('Residual saved baselines do not match B0/B1')
    if not candidate_audit['object_candidate_pool_matches_hard_residual'] or not candidate_audit['phrase_candidate_pool_matches_hard_residual']:
        raise ValueError('B-series and hard residual candidate pools differ')
    fit_summaries = {'hard': selected_fit_summary(hard_run), 'soft': selected_fit_summary(soft_run)}
    out = args.output or root / 'results' / 'uiuc' / 'paper_decoder_comparison' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'per_class.csv', class_rows)
    write_csv(out / 'paired_bootstrap_intervals.csv', bootstrap_intervals)
    sources = {'b_series_metrics': str(b6_path), 'b_series_parameters': str(parameters_path),
               'hard_run': str(hard_run), 'soft_run': str(soft_run), 'manifest': str(manifest_path),
               'object_cache': str(cache / f'{args.detector}.jsonl'),
               'phrase_cache': str(cache / args.phrase_cache)}
    audit = {'b_series': bseries_audit, 'residual_baselines': residual_audit,
             'candidate_pools': candidate_audit,
             'residual_run_hashes': {name: {key: run['metadata'][key] for key in
                ('manifest_sha256', 'object_cache_sha256', 'phrase_cache_sha256')}
                for name, run in (('hard', hard), ('soft', soft))}}
    write_markdown(out / 'comparison.md', rows, sources, audit, fit_summaries,
                   bootstrap_info, phrase_rows)
    write_csv(out / 'phrase_contributions.csv', phrase_rows)
    (out / 'comparison.json').write_text(json.dumps({
        'sources': sources,
        'test_image_count': len(test_scenes),
        'rows': rows,
        'per_class': class_rows,
        'phrase_contributions': phrase_rows,
        'paired_bootstrap_intervals': bootstrap_intervals,
        'bootstrap': bootstrap_info,
        'audit': audit,
        'selected_fits': fit_summaries,
        'method_notes': {
            'B6': 'hard-NMS candidates, scene/object score features, relation message from phrase/layout evidence, learned standardized logistic rescoring',
            'paper_residual': 'base detector confidence fixed at 1 plus validation-scaled learned paper-context correction',
        },
        'inference_limit': 'Bootstrap intervals hold fitted weights and validation-selected hyperparameters fixed; they do not include training or model-selection uncertainty.',
    }, indent=2), encoding='utf-8')
    print(f'Wrote step-by-step comparison: {out}')
    for row in rows:
        print(f"{row['step']}. {row['method']}: core={row['core_mAP50']:.4f}, all8={row['all8_mAP50']:.4f}")


if __name__ == '__main__':
    main()

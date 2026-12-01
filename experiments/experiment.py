"""Run the main UIUC RQ1–RQ4, VOC control, and UnRel stress comparisons."""

import argparse
import contextlib
import csv
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

from data import CONTROLS, OBJECTS, PHRASES
from decode import (candidate_targets, features, fit_layout, fit_linear, linear, normalized_cooccurrence,
                    swap_phrase_source, with_scores)
from gate import apply_gate, fit_gate
from metrics import box_iou_one, error_flips, evaluate, flip_stats, match, pr_points, read_cache, suppression


OBJECT_CORE = ('person', 'horse', 'bicycle')
SCENE_COLS = list(range(17))
RAW_COLS = list(range(9))
NPMI_COLS = [*RAW_COLS, 17]
RELATION_COLS = [*SCENE_COLS, 18]


def full_cache(scenes, filename):
    result = read_cache(filename)
    missing = {r['id'] for r in scenes if r.get('infer', True)} - set(result)
    if missing:
        raise ValueError(f'{filename} missing {len(missing)} images')
    return result


def direct_candidates(rows):
    return suppression([[r[0], r[1], r[2], i, r[3], r[4]] for i, r in enumerate(rows)],
                       max_per_class=30, minimum=.05)


def design(scenes, objects, phrases, layout, prior, cca):
    output = {}
    for r in scenes:
        i = r['id']
        local = {row['candidate_id']: row for row in cca.get(i, ())}
        output[i] = features(r, objects[i], direct_candidates(phrases.get(i, ())), layout, prior, local)
    return output


def fit_decoders(fit, valid, designs):
    x = np.concatenate([designs[r['id']]['x'] for r in fit])
    y = np.concatenate([candidate_targets(designs[r['id']]['objects'], r['gt']) for r in fit])
    pq = np.concatenate([designs[r['id']]['phrase_x'] for r in fit])
    p_y = np.concatenate([candidate_targets(designs[r['id']]['direct'], r['gt']) for r in fit])
    model = {key: fit_linear(x[:, cols], y) for key, cols in
             [('calibrated', RAW_COLS), ('scene', SCENE_COLS), ('npmi', NPMI_COLS), ('bidirectional', RELATION_COLS)]}
    model['phrase'] = fit_linear(pq, p_y)

    def gate_input(pack, local_name, mask):
        rows = [designs[r['id']] for r in pack]
        data = np.concatenate([r['x'] for r in rows])[mask]
        q = np.concatenate([r['gate_x'] for r in rows])[mask]
        if local_name:
            q = np.c_[q, np.concatenate([r[local_name] for r in rows])[mask]]
        b = linear(model['scene'], data[:, SCENE_COLS])
        return q, b, linear(model['bidirectional'], data[:, RELATION_COLS]) - b

    vy = np.concatenate([candidate_targets(designs[r['id']]['objects'], r['gt']) for r in valid])
    for name, local_name in (('gate', None), ('gate_cca', 'local_x'), ('gate_mean', 'local_mean_x')):
        t = (*gate_input(fit, local_name, y >= 0), y[y >= 0])
        v = (*gate_input(valid, local_name, vy >= 0), vy[vy >= 0])
        model[name] = fit_gate(t, v, bool(local_name))
    return model


def decode_objects(scene, bundle, models):
    rows, x = bundle['objects'], bundle['x']
    calibrated = linear(models['calibrated'], x[:, RAW_COLS])
    scene_only = linear(models['scene'], x[:, SCENE_COLS])
    npmi = linear(models['npmi'], x[:, NPMI_COLS])
    full = linear(models['bidirectional'], x[:, RELATION_COLS])
    message = full - scene_only
    gate = apply_gate(models['gate'], bundle['gate_x'])
    gate_cca = apply_gate(models['gate_cca'], np.c_[bundle['gate_x'], bundle['local_x']])
    gate_mean = apply_gate(models['gate_mean'], np.c_[bundle['gate_x'], bundle['local_mean_x']])
    # If a candidate has no local probe, use the separately fitted no-CCA gate.
    gate_cca = np.where(bundle['local_x'][:, -1] > 0, gate_cca, gate)
    gate_mean = np.where(bundle['local_mean_x'][:, -1] > 0, gate_mean, gate)
    geometric = (bundle['gate_x'][:, 1] >= 0.4) & (bundle['gate_x'][:, 2] >= 0.15)
    scores = {'B0_calibrated': calibrated, 'B4_scene': scene_only, 'B5_npmi': npmi, 'B6_B7_always': full,
              'RQ4_layout_rule': scene_only + geometric * message, 'RQ4_gate_without_CCA': scene_only + gate * message,
              'RQ4_gate_with_CCA': scene_only + gate_cca * message, 'RQ4_gate_with_mean_CCA': scene_only + gate_mean * message}
    target = np.array(candidate_targets(rows, scene['gt']))
    optimistic = np.where(target == 1, np.maximum(scene_only, full), np.minimum(scene_only, full))
    scores['RQ4_candidate_oracle'] = optimistic
    return {'B0_nms': rows, 'B2_phrase_only': bundle['phrase_implied'],
            **{k: with_scores(rows, expit(score)) for k, score in scores.items()}}


def by_method(rows):
    methods = {}
    for image_id, result in rows.items():
        for key, item in result.items():
            methods.setdefault(key, {})[image_id] = item
    return methods


def phrase_diagnostics(test, raw):
    results = {}
    for p, negative in zip(PHRASES, CONTROLS, strict=True):
        groups = {'riding': [], 'next_to_no_riding': []}
        for scene in test:
            tag = 'riding' if scene['labels'][p] == 1 else 'next_to_no_riding' if scene['labels'][negative] == 1 else None
            if tag is None:
                continue
            top = max((row for row in raw[scene['id']] if row[0] == p), key=lambda r: r[2], default=None)
            partner = p.split('_')[-1]
            coverage = []
            for label in ('person', partner):
                scores = []
                for ann in scene['gt']:
                    if ann['label'] != label or ann['ignore'] or top is None:
                        continue
                    a, b = np.array(ann['box']), np.array(top[1])
                    area = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
                    scores.append(area / ((a[2:] - a[:2]).prod()))
                coverage.append(max(scores, default=0.0))
            groups[tag].append((top[2] if top else 0, bool(top and 'riding' in top[3].split()), min(coverage) >= 0.75))
        results[p] = {tag: {'n_images': len(items), 'median_top_score': float(np.median([r[0] for r in items])),
                            'top_text_contains_riding': sum(r[1] for r in items), 'top_covers_both': sum(r[2] for r in items)}
                      for tag, items in groups.items()}
    return results


def gt_recall_strata(scenes, results, exposure):
    accum = {}
    for method in ('B0_nms', 'B4_scene', 'B6_B7_always', 'RQ4_gate_with_CCA'):
        if method not in results:
            continue
        hits = set()
        for label in OBJECT_CORE:
            _, scores = match(scenes, results[method], label)
            hits.update((image, label, gt_idx) for score, image, tp, _, gt_idx in scores if tp and score >= .50)
        table = {}
        for scene in scenes:
            crowded = sum(a['label'] in OBJECT_CORE and not a['ignore'] for a in scene['gt']) >= 3
            congruence = 'other'
            if 'labels' in scene:
                if any(scene['labels'][p] == 1 for p in PHRASES):
                    congruence = 'riding_positive'
                elif any(scene['labels'][p] == 1 for p in CONTROLS):
                    congruence = 'next_to_hard_negative'
            for label in OBJECT_CORE:
                for idx, ann in enumerate(a for a in scene['gt'] if a['label'] == label):
                    if ann['ignore']:
                        continue
                    box = np.asarray(ann['box'])
                    area = np.prod(box[2:] - box[:2]) / (scene['width'] * scene['height'])
                    keys = [f'size/{"small" if area < .02 else "medium" if area < .15 else "large"}',
                            f'crowding/{"crowded" if crowded else "uncrowded"}',
                            'truncation/' + str(ann.get('truncated')), 'occlusion/' + str(ann.get('occluded')),
                            'congruence/' + congruence]
                    active = [probe['s_local_blur'] for probe in exposure.get(scene['id'], ()) if probe['label'] == label
                              and box_iou_one(probe['bbox_xyxy'], [box])[0] >= 0.5]
                    if active:
                        keys.append('local_roi_score/' + ('below_0.5' if max(active) < 0.5 else 'at_least_0.5'))
                    for key in keys:
                        tally = table.setdefault(key, [0, 0])
                        tally[0] += 1
                        tally[1] += int((scene['id'], label, idx) in hits)
        accum[method] = {k: {'n_gt': v[0], 'recovered': v[1], 'recall': v[1] / v[0]} for k, v in sorted(table.items())}
    return accum


def write_cca_stats(scenes, cca):
    result = {}
    for split in ('fit', 'val', 'test'):
        selected = [r for r in scenes if r['split'] == split and r['id'] in cca]
        probes = [probe for r in selected for probe in cca[r['id']]]
        metrics = {'n_images': len(selected), 'n_probes': len(probes)}
        for kind in ('local_blur', 'local_mean', 'partner_removed', 'background_control'):
            deltas = [p['s_full'] - p['s_' + kind] for p in probes if 's_' + kind in p]
            metrics[kind] = {'n': len(deltas), 'median_drop_pp': 100 * float(np.median(deltas)) if deltas else None}
        pairs = [p['s_background_control'] - p['s_partner_removed'] for p in probes
                 if 's_background_control' in p and 's_partner_removed' in p]
        metrics['matched_partner_minus_background'] = {'n': len(pairs), 'median_pp': 100 * float(np.median(pairs)) if pairs else None}
        result[split] = metrics
    return result


def save_json(path, row):
    def array(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    path.write_text(json.dumps(row, indent=2, default=array, allow_nan=False) + '\n')


def curves(output, scenes, methods):
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = ['DINO_outer_token', 'DINO_riding_token', 'B3_objects_then_relation', 'B6_objects_to_phrase']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.25), sharey=True, layout='constrained')
    for phrase, ax in zip(PHRASES, axes, strict=True):
        for method in names:
            n, hits = match(scenes, methods[method], phrase)
            recall, precision = pr_points(n, hits)
            ax.step(recall, precision, where='post', label=method)
        ax.set_title(phrase.replace('_', ' '))
        ax.set(xlabel='Recall', xlim=(0, 1), ylim=(0, 1), ylabel='Precision')
        ax.grid(alpha=.25)
    axes[1].legend(loc='upper right', fontsize=7)
    fig.savefig(output / 'phrase_pr.png', dpi=165)
    plt.close(fig)


def run_tide(output, scenes, methods):
    os.environ.setdefault('TIDE_PATH', str(output / '.tide'))
    from tidecv import TIDE
    from tidecv.data import Data

    targets = Data('UIUC test', max_dets=240)
    ids = {r['id']: i for i, r in enumerate(scenes, 1)}

    def xywh(box):
        a, b, c, d = box
        return [a, b, c - a, d - b]

    for scene in scenes:
        for a in scene['gt']:
            if a['label'] not in OBJECTS:
                continue
            fn = targets.add_ignore_region if a['ignore'] else targets.add_ground_truth
            fn(ids[scene['id']], OBJECTS.index(a['label']), xywh(a['box']))
    tide = TIDE()
    for name in ('B0_nms', 'B6_B7_always', 'RQ4_gate_with_CCA'):
        predictions = Data(name, max_dets=240)
        for image_id, rows in methods[name].items():
            if image_id not in ids:
                continue
            for label, bbox, score, *_ in rows:
                predictions.add_detection(ids[image_id], OBJECTS.index(label), float(score), xywh(bbox))
        tide.evaluate(targets, predictions, mode=TIDE.BOX)
    save_json(output / 'tide.json', tide.get_all_errors())


def run_coco_style(output, scenes, methods):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ids = {r['id']: i for i, r in enumerate(scenes, 1)}
    categories = {label: i + 1 for i, label in enumerate(OBJECTS)}

    def xywh(box):
        a, b, c, d = box
        return [a, b, c - a, d - b]

    gt = COCO()
    records = []
    for scene in scenes:
        for entry in scene['gt']:
            if entry['label'] in categories:
                box = xywh(entry['box'])
                records.append({'id': len(records) + 1, 'image_id': ids[scene['id']], 'category_id': categories[entry['label']],
                                'bbox': box, 'area': box[2] * box[3], 'iscrowd': int(entry['ignore'])})
    gt.dataset = {'info': {}, 'images': [{'id': ids[r['id']], 'width': r['width'], 'height': r['height']} for r in scenes],
                  'categories': [{'id': i, 'name': label} for label, i in categories.items()], 'annotations': records}
    metrics = {}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        for name in ('B0_nms', 'B4_scene', 'B6_B7_always', 'RQ4_gate_with_CCA'):
            boxes = [{'image_id': ids[id_], 'category_id': categories[r[0]], 'bbox': xywh(r[1]), 'score': r[2]}
                     for id_, rows in methods[name].items() if id_ in ids for r in rows]
            detections = COCOeval(gt, gt.loadRes(boxes), 'bbox')
            detections.evaluate()
            detections.accumulate()
            detections.summarize()
            metrics[name] = {k: float(v) if v >= 0 else None for k, v in zip(
                ('ap_50_to_95', 'ap50', 'ap75', 'ap_small', 'ap_medium', 'ap_large', 'ar1', 'ar10', 'ar100',
                 'ar_small', 'ar_medium', 'ar_large'), detections.stats, strict=True)}
    save_json(output / 'coco_style.json', metrics)


def main_uiuc(dataset, cache, output, detector, visualize, phrase_cache='phrase-mps.jsonl'):
    manifest = json.loads((dataset / 'manifest.json').read_text())
    eligible = [r for r in manifest['images'] if r['infer']]
    test, fit, val = [[r for r in eligible if r['split'] == split] for split in ('test', 'fit', 'val')]
    geometry_training = [r for r in manifest['images'] if r['split'] in ('train', 'fit')]
    raw = full_cache(eligible, cache / f'{detector}.jsonl')
    phrase = full_cache(eligible, cache / phrase_cache)
    cca_file = cache / 'cca.jsonl'
    cca = read_cache(cca_file) if cca_file.exists() and detector == 'r50' else {}
    layout, prior = fit_layout(geometry_training), normalized_cooccurrence(geometry_training)
    designs = design(eligible, raw, phrase, layout, prior, cca)
    model = fit_decoders(fit, val, designs)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'fitted_parameters.json', {'models': model, 'layout': layout, 'npmi': prior,
                                                 'fit_images': [r['id'] for r in fit], 'val_images': [r['id'] for r in val]})
    pred_objects = by_method({r['id']: decode_objects(r, designs[r['id']], model) for r in test})
    pred_objects['B1_soft_nms'] = {r['id']: suppression([[*row, j] for j, row in enumerate(raw[r['id']])], soft=True) for r in test}
    pred_phrases = by_method({r['id']: {'DINO_outer_token': designs[r['id']]['direct'],
                                       'DINO_riding_token': suppression([[q[0], q[1], q[4], k] for k, q in enumerate(phrase[r['id']])], minimum=.001),
                                       'B3_objects_then_relation': designs[r['id']]['pairs'],
                                       'B6_objects_to_phrase': with_scores(designs[r['id']]['direct'],
                                                                          expit(linear(model['phrase'], designs[r['id']]['phrase_x'])))}
                              for r in test})
    print(f'{detector}: scoring {len(test)} held-out images', flush=True)
    all_objects = {name: evaluate(test, pred, OBJECTS) for name, pred in pred_objects.items() if name != 'B2_phrase_only'}
    main_objects = {'B2_phrase_only': evaluate(test, pred_objects['B2_phrase_only'], OBJECT_CORE)}
    for name, metrics in all_objects.items():
        relevant = {k: metrics['per_class'][k] for k in OBJECT_CORE}
        main_objects[name] = {metric: float(np.mean([r[key] for r in relevant.values() if r[key] is not None]))
                              for metric, key in (('mAP50', 'ap'), ('macro_recall_at_80_precision', 'recall_at_80_precision'))}
        main_objects[name]['per_class'] = relevant
    print('object evaluation complete', flush=True)
    flips = error_flips(test, {method: pred_objects[method] for method in ('B4_scene', 'B6_B7_always')}, OBJECT_CORE)
    gate_flips = error_flips(test, {method: pred_objects[method] for method in ('B6_B7_always', 'RQ4_gate_with_CCA')}, OBJECT_CORE)
    with (output / 'error_flips.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['comparison', *flips[0]])
        writer.writeheader()
        for key, events in [('B4_to_B6', flips), ('B6_to_gate', gate_flips)]:
            writer.writerows({'comparison': key, **row} for row in events)
    result = {'counts': dict(Counter(r['split'] for r in eligible)), 'object_three_classes': main_objects,
              'object_eight_classes': all_objects, 'phrases': {k: evaluate(test, p, PHRASES) for k, p in pred_phrases.items()},
              'phrase_controls': phrase_diagnostics(test, phrase), 'cca': write_cca_stats(eligible, cca),
              'context_error_flips_B4_to_B6': flip_stats(flips), 'gate_error_flips_B6_to_gate': flip_stats(gate_flips),
              'gt_recall_strata_at_0.5': gt_recall_strata(test, pred_objects, cca)}
    if cca:
        known = [r for r in test if cca.get(r['id'])]
        result['gate_cca_subset'] = {m: evaluate(known, pred_objects[m], OBJECT_CORE)
                                     for m in ('B4_scene', 'B6_B7_always', 'RQ4_gate_without_CCA',
                                               'RQ4_gate_with_CCA', 'RQ4_gate_with_mean_CCA')}
    if visualize:
        alternate = {r['id']: swap_phrase_source(r, designs[r['id']], layout) for r in eligible}
        alternative_models = fit_decoders(fit, val, alternate)
        alternative_objects = by_method({r['id']: decode_objects(r, alternate[r['id']], alternative_models) for r in test})
        result['alternative_source_object_composition'] = {k: evaluate(test, alternative_objects[k], OBJECT_CORE) for k in
                                                          ('B6_B7_always', 'RQ4_gate_without_CCA', 'RQ4_gate_with_CCA')}
    save_json(output / 'metrics.json', result)
    if visualize:
        curves(output, test, pred_phrases)
        run_tide(output, test, pred_objects)
        run_coco_style(output, test, pred_objects)
    print(f'{detector}: wrote metrics to {output}', flush=True)


def stress(dataset, cache, output, fit_path, phrase_file):
    sources = json.loads((dataset / 'manifest.json').read_text())
    scenes = [r for r in sources['images'] if not r.get('uiuc_overlap_exact')]
    raw = full_cache(scenes, cache)
    conditional = {'B0_nms': {r['id']: suppression([[*v, i] for i, v in enumerate(raw[r['id']])]) for r in scenes}}
    if fit_path and phrase_file:
        fitted = json.loads(fit_path.read_text())
        layout, prior = fitted['layout'], np.asarray(fitted['npmi'])
        # JSON arrays need their numeric shape for the learned layout and calibrators.
        layout = {p: {key: (np.asarray(mean), np.asarray(std)) for key, (mean, std) in v.items()} for p, v in layout.items()}
        models = {k: {key: np.asarray(x) if isinstance(x, list) and key != 'weights' else x for key, x in model.items()}
                  for k, model in fitted['models'].items()}
        for key in ('gate', 'gate_cca', 'gate_mean'):
            models[key]['weights'] = [np.asarray(v) for v in models[key]['weights']]
        phrase = full_cache(scenes, phrase_file)
        designs = design(scenes, raw, phrase, layout, prior, {})
        conditional = by_method({r['id']: decode_objects(r, designs[r['id']], models) for r in scenes})
    result = {'dataset': sources['dataset'], 'n_images': len(scenes), 'excluded_exact_uiuc_overlap': len(sources['images']) - len(scenes),
              'object_metrics': {k: evaluate(scenes, v, OBJECTS) for k, v in conditional.items() if k != 'RQ4_candidate_oracle'},
              'gt_recall_strata_at_0.5': gt_recall_strata(scenes, conditional, {})}
    if 'B6_B7_always' in conditional:
        result['context_error_flips_B4_to_B6'] = flip_stats(error_flips(scenes, {m: conditional[m] for m in ('B4_scene', 'B6_B7_always')}, OBJECT_CORE))
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'metrics.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    uiuc = commands.add_parser('uiuc')
    for group in (uiuc, commands.add_parser('stress')):
        for name in ('dataset', 'cache', 'output'):
            group.add_argument(name, type=Path)
    uiuc.add_argument('--detector', default='r50', help='object cache name: reads CACHE/<detector>.jsonl')
    uiuc.add_argument('--phrase-cache', default='phrase-mps.jsonl', help='phrase cache file name inside CACHE')
    uiuc.add_argument('--visualize', action='store_true')
    commands.choices['stress'].add_argument('--fit', type=Path)
    commands.choices['stress'].add_argument('--phrase', type=Path)
    args = parser.parse_args()
    if args.mode == 'uiuc':
        main_uiuc(args.dataset, args.cache, args.output, args.detector, args.visualize, args.phrase_cache)
    else:
        stress(args.dataset, args.cache, args.output, args.fit, args.phrase)


if __name__ == '__main__':
    main()

"""Analyze native PViC triplets and misassignment in the fresh HICO subset."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data import PHRASES
from decode import composition, fit_layout, union
from experiment import save_json, write_cca_stats
from metrics import box_iou_one, evaluate, pr_summary, read_cache


def pair_eval(images, packed, classes):
    labels = defaultdict(dict)
    results = defaultdict(list)
    for row in images:
        id_ = row['image_id']
        for h, o, v in row['relations']:
            a, b = row['objects'][h], row['objects'][o]
            hoi = classes[(b['label'], v)]
            labels[hoi].setdefault(id_, []).append((a['box'], b['box']))
        frame = packed[id_]
        candidates = {r['id']: r for r in frame['candidates']}
        for h, o, v, score, _ in frame['pvic_relations']:
            a, b = candidates[h], candidates[o]
            hoi = classes[(b['label'], v)]
            results[hoi].append((score, id_, a['box'], b['box']))
    scores = {}
    for cls, observations in labels.items():
        count = sum(map(len, observations.values()))
        matched = defaultdict(set)
        outcomes = []
        for score, image, actor, obj in sorted(results[cls], key=lambda r: -r[0]):
            possible = observations.get(image, [])
            paired = np.minimum(box_iou_one(actor, [r[0] for r in possible]), box_iou_one(obj, [r[1] for r in possible]))
            ix = int(paired.argmax()) if len(possible) else -1
            correct = ix >= 0 and paired[ix] >= .50 and ix not in matched[image]
            if correct:
                matched[image].add(ix)
            outcomes.append((score, image, correct))
        scores[cls] = pr_summary(count, outcomes)
    return scores


def two_rides(images, packed, manifest, layout):
    names, verbs = manifest['object_labels'], manifest['verb_labels']
    truth = []
    direct, composed = {}, {}
    for r in images:
        key = r['image_id']
        gt = []
        for h, o, v in r['relations']:
            if verbs[v] == 'ride':
                label = f"person_riding_{names[r['objects'][o]['label']]}"
                if label in PHRASES:
                    gt.append({'label': label, 'box': union(r['objects'][h]['box'], r['objects'][o]['box']).tolist(), 'ignore': False})
        truth.append({'id': key, 'gt': gt})
        detections = sorted(packed[key]['candidates'], key=lambda r: -r['score'])
        index = {r['id']: r for r in detections}
        native = []
        for h, o, v, score, _ in packed[key]['pvic_relations']:
            label = f"person_riding_{names[index[o]['label']]}"
            if verbs[v] == 'ride' and label in PHRASES:
                native.append([label, union(index[h]['box'], index[o]['box']).tolist(), score, [h, o]])
        direct[key] = native
        composed[key] = composition([[names[r['label']], r['box'], r['score'], r['id']] for r in detections], layout)
    return {'PViC_pair_to_union': evaluate(truth, direct, PHRASES), 'DETR_boxes_then_UIUC_geometry': evaluate(truth, composed, PHRASES)}


def error_strata(images, interventions):
    result = defaultdict(lambda: defaultdict(Counter))
    for scene in images:
        item = interventions[scene['image_id']]
        keys = [scene['group'], 'contains_rare' if scene['contains_rare_triplet'] else 'common_only']
        if item['intervention']:
            keys.append('swapped_' + item['intervention']['swap_end'])
        for key in keys:
            result[key]['sample']['n_images'] += 1
            result[key]['sample']['n_interventions'] += int(item['intervention'] is not None)
            for arm, errors in item['outcomes'].items():
                result[key][arm].update({k: len(errors[k]) for k in ('fp', 'fn', 'tp')})
    return {key: dict(value) for key, value in result.items()}


def natural_signal(images, packed):
    counters = Counter()
    for scene in images:
        frame = packed[scene['image_id']]
        edges = {tuple(x) for x in scene['relations']}
        gt = scene['objects']
        labels = {d['id']: d for d in frame['candidates']}
        for h, o, v, score, _ in frame['pvic_relations']:
            if score < .2:
                continue
            observed = []
            for ix in (h, o):
                r = labels[ix]
                overlap = box_iou_one(r['box'], [a['box'] for a in gt])
                observed.append({i for i, a in enumerate(gt) if a['label'] == r['label'] and overlap[i] >= .5})
            a, b = observed
            if any((i, j, v) in edges for i in a for j in b):
                counters['annotation_matched'] += 1
            elif a and b and any(v == z and (i in a or j in b) and gt[j]['label'] == labels[o]['label'] for i, j, z in edges):
                counters['alternate_same_verb_annotated_suspected_misbinding'] += 1
            elif a and b:
                counters['annotated_endpoints_unlisted_verb'] += 1
            else:
                counters['unmatched_endpoint'] += 1
    return dict(counters)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('hico', 'results', 'uiuc'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    manifest = json.loads((args.hico / 'manifest.json').read_text())
    images = manifest['images']
    with (args.results / 'inference.jsonl').open() as stream:
        packed = {d['image_id']: d for d in map(json.loads, stream)}
    with (args.results / 'interventions.jsonl').open() as stream:
        interventions = {d['image_id']: d for d in map(json.loads, stream)}
    assert {r['image_id'] for r in images} == set(packed) == set(interventions)
    classes = {(o, v): c for c, o, v in manifest['correspondence']}
    no_interaction = manifest['verb_labels'].index('no_interaction')
    images = [{**row, 'relations': [r for r in row['relations'] if r[2] != no_interaction]} for row in images]
    score = pair_eval(images, packed, classes)
    no_interaction_ids = {c for (o, v), c in classes.items() if v == no_interaction}
    score = {k: v for k, v in score.items() if k not in no_interaction_ids}
    rare = set(manifest['rare_ids'])
    table = {}
    for key, items in [('all_positive_covered', list(score)), ('rare_covered', [x for x in score if x in rare]),
                       ('non_rare_covered', [x for x in score if x not in rare])]:
        table[key] = {'classes': len(items), 'n_gt': sum(score[k]['n_gt'] for k in items),
                      'mAP50': float(np.mean([score[k]['ap'] for k in items])) if items else None}
    uiuc = json.loads((args.uiuc / 'manifest.json').read_text())['images']
    layout = fit_layout([r for r in uiuc if r['split'] in ('train', 'fit')])
    cca_file = args.results / 'cca.jsonl'
    local = read_cache(cca_file) if cca_file.exists() else {}
    result = {'n_images': len(images), 'pair_AP_supported_subset_only': table, 'pair_per_class': score,
              'riding_union_AP': two_rides(images, packed, manifest, layout),
              'misassignment_strata': error_strata(images, interventions), 'natural_signal_at_0.20': natural_signal(images, packed),
              'cca': write_cca_stats([{'id': r['image_id'], 'split': 'test'} for r in images], local)['test']}
    save_json(args.results / 'extension_metrics.json', result)
    print('HICO extension evaluation complete', table, flush=True)


if __name__ == '__main__':
    main()

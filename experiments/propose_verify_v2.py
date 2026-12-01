"""Propose-then-verify, redone on every UIUC image.

The first version chose its threshold on only 28 validation
images from the CCA subset and picked "reject everything". This version:
  - builds phrase-implied proposals for all fit, val and test images,
  - scores each proposal with the same local ROI check (Faster R-CNN on the box
    plus a 15% margin, surroundings blurred),
  - chooses how to score an added box (phrase score, local score, or their
    geometric mean) and the local-score threshold on fit + val (200 images),
  - reports the chosen setting on the 1,544 test images, plus the whole test
    curve for transparency (the curve is not used for the choice).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFilter

from decode import fit_layout, inferred_boxes
from experiment import OBJECT_CORE, direct_candidates, save_json
from infer import load_object_model, open_benchmark_image
from metrics import box_iou_one, error_flips, evaluate, flip_stats, read_cache, suppression

from fixed_box import pixel_rect, score_fixed_box

THRESHOLDS = [round(t, 2) for t in np.arange(0, 1.0001, 0.05)] + [1.01]
SCORINGS = ('phrase', 'local', 'geomean')


def proposals(scene, objects, phrases, layout):
    baseline = suppression([[*r, i] for i, r in enumerate(objects)])
    choices = inferred_boxes(direct_candidates(phrases), layout, scene)
    choices = [r for r in choices if r[2] >= .30 and box_iou_one(
        r[1], [b[1] for b in baseline if b[0] == r[0] and b[2] >= .30]).max(initial=0) < .35]
    return baseline, sorted(choices, key=lambda r: -r[2])[:2]


def added_score(row, scoring):
    phrase, local = row[2], row[4]
    return {'phrase': phrase, 'local': local, 'geomean': float(np.sqrt(phrase * local))}[scoring]


def with_additions(pack, baselines, rows, scoring, threshold):
    return {s['id']: baselines[s['id']] + [[r[0], r[1], added_score(r, scoring), r[3]]
                                          for r in rows[s['id']] if r[4] >= threshold] for s in pack}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for attr in ('dataset', 'cache', 'weights', 'output'):
        cli.add_argument(attr, type=Path)
    cli.add_argument('--threads', type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.dataset / 'manifest.json').read_text())['images']
    eligible = [r for r in manifest if r['infer']]
    layout = fit_layout([r for r in manifest if r['split'] in ('train', 'fit')])
    objects, phrases = [read_cache(args.cache / name) for name in ('r50.jsonl', 'phrase-mps.jsonl')]
    args.output.mkdir(parents=True, exist_ok=True)
    cache_file = args.output / 'proposed_candidates_v2.jsonl'
    rows = read_cache(cache_file) if cache_file.exists() else {}
    baselines = {}
    detector, labels = load_object_model('r50', args.weights, 400)
    with torch.inference_mode(), cache_file.open('a') as stream:
        for n, scene in enumerate(eligible, 1):
            baseline, choices = proposals(scene, objects[scene['id']], phrases[scene['id']], layout)
            baselines[scene['id']] = baseline
            if scene['id'] in rows:
                continue
            found = []
            if choices:
                image, _ = open_benchmark_image(args.dataset / 'images' / scene['file'])
                blurred = image.filter(ImageFilter.GaussianBlur(radius=18))
                for j, (label, box, phrase_score, _) in enumerate(choices):
                    roi = pixel_rect(box, image, margin=.15)
                    local = blurred.copy()
                    local.paste(image.crop(roi), roi)
                    found.append([label, box, phrase_score, f'proposed:{j}',
                                  score_fixed_box(detector, local, box, labels[label], 'cpu')])
            rows[scene['id']] = found
            stream.write(json.dumps({'id': scene['id'], 'pred': found}, allow_nan=False) + '\n')
            stream.flush()
            if n % 100 == 0 or n == len(eligible):
                print(f'propose-and-verify {n}/{len(eligible)}', flush=True)

    select = [s for s in eligible if s['split'] in ('fit', 'val')]
    test = [s for s in eligible if s['split'] == 'test']
    selection_curve = {sc: {str(t): evaluate(select, with_additions(select, baselines, rows, sc, t),
                                             OBJECT_CORE)['mAP50'] for t in THRESHOLDS} for sc in SCORINGS}
    # Highest selection AP; ties go to the stricter threshold (fewer added boxes).
    scoring, threshold = max(((sc, t) for sc in SCORINGS for t in THRESHOLDS),
                             key=lambda k: (round(selection_curve[k[0]][str(k[1])], 10), k[1]))
    frozen = {s['id']: baselines[s['id']] for s in test}
    chosen = with_additions(test, baselines, rows, scoring, threshold)
    everything = with_additions(test, baselines, rows, 'phrase', 0)
    output = {
        'n_selection_images': len(select), 'n_test_images': len(test),
        'n_proposed': {split: sum(len(rows[s['id']]) for s in eligible if s['split'] == split)
                       for split in ('fit', 'val', 'test')},
        'chosen': {'scoring': scoring, 'local_threshold': threshold,
                   'selection_mAP50': selection_curve[scoring][str(threshold)],
                   'selection_mAP50_without_additions': selection_curve['phrase']['1.01'],
                   'n_added_test': sum(r[4] >= threshold for s in test for r in rows[s['id']])},
        'test': {'frozen_candidates': evaluate(test, frozen, OBJECT_CORE),
                 'add_all_proposals': evaluate(test, everything, OBJECT_CORE),
                 'add_after_verification': evaluate(test, chosen, OBJECT_CORE)},
        'flips_verified_vs_frozen': flip_stats(error_flips(test, {'frozen': frozen, 'verified': chosen}, OBJECT_CORE)),
        'selection_curve_mAP50': selection_curve,
        'test_curve_mAP50_not_used_for_choice': {
            sc: {str(t): evaluate(test, with_additions(test, baselines, rows, sc, t), OBJECT_CORE)['mAP50']
                 for t in THRESHOLDS} for sc in SCORINGS},
    }
    save_json(args.output / 'propose_verify_v2.json', output)
    c, t = output['chosen'], output['test']
    print(json.dumps({'chosen': c, 'test_mAP50': {k: v['mAP50'] for k, v in t.items()}}, indent=1))


if __name__ == '__main__':
    main()

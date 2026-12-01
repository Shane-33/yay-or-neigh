"""Check how much of the low phrase-detector AP comes from box shape rather than from the action.

UIUC phrase boxes cover the person AND the horse or bicycle. A phrase detector that
boxes only the person gets no credit even if it found the right rider. This script
scores the same phrase predictions against three versions of the ground truth:
  union    the official phrase box (person + partner)
  person   only the person in that riding pair
  partner  only the horse or bicycle in that pair
If AP jumps for `person`, the detector is finding riders but drawing the wrong box shape.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from data import PHRASES
from decode import union
from experiment import direct_candidates, full_cache
from metrics import box_iou_one, evaluate, suppression


def pair_for(phrase_box, label, gt):
    partner = label.split('_')[-1]
    people = [a for a in gt if a['label'] == 'person' and not a['ignore']]
    others = [a for a in gt if a['label'] == partner and not a['ignore']]
    pairs = [(h, o) for h in people for o in others]
    if not pairs:
        return None
    overlaps = box_iou_one(phrase_box, [union(np.array(h['box']), np.array(o['box'])) for h, o in pairs])
    best = int(overlaps.argmax())
    return pairs[best] if overlaps[best] >= 0.5 else None


def variant_scenes(scenes, mode):
    output, mapped, total = [], 0, 0
    for scene in scenes:
        gt = []
        for ann in scene['gt']:
            if ann['label'] in PHRASES:
                total += 1
                pair = pair_for(ann['box'], ann['label'], scene['gt'])
                if pair is not None:
                    mapped += 1
                if mode != 'union' and pair is not None:
                    ann = {**ann, 'box': pair[0 if mode == 'person' else 1]['box']}
            gt.append(ann)
        output.append({**scene, 'gt': gt})
    return output, mapped, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path, help='phrase cache .jsonl')
    parser.add_argument('output', type=Path, help='output .json')
    args = parser.parse_args()
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    test = [r for r in manifest['images'] if r['infer'] and r['split'] == 'test']
    raw = full_cache(test, args.cache)
    predictions = {
        'top_token_score': {r['id']: direct_candidates(raw[r['id']]) for r in test},
        'riding_token_score': {r['id']: suppression([[q[0], q[1], q[4], k] for k, q in enumerate(raw[r['id']])],
                                                    minimum=.001) for r in test},
    }
    result = {'cache': args.cache.name, 'n_test_images': len(test), 'ap50': {}}
    for mode in ('union', 'person', 'partner'):
        scenes, mapped, total = variant_scenes(test, mode)
        result['phrase_boxes_with_a_matched_pair'] = {'mapped': mapped, 'total': total}
        for score_name, pred in predictions.items():
            metrics = evaluate(scenes, pred, PHRASES)
            result['ap50'].setdefault(score_name, {})[mode] = {
                'mean': metrics['mAP50'], **{p: metrics['per_class'][p]['ap'] for p in PHRASES}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for score_name, modes in result['ap50'].items():
        print(score_name, {m: round(100 * v['mean'], 2) for m, v in modes.items()})


if __name__ == '__main__':
    main()

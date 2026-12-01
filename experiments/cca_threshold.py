"""Fixed-box context ablation on candidates near the decision threshold.

The first CCA run mostly probed people already scored near 0.999, so no edit could
move their score. Here every probe is a person, horse or bicycle candidate with raw
score between 0.2 and 0.8 that matches an annotated member of a riding or next-to
pair. For each probe the same fixed box is re-scored on:
  local_blur / local_mean      surroundings blurred / mean-filled (box + 15% margin kept)
  partner_mean / partner_lama  the pair partner removed with a mean fill / with LaMa
  background_mean / _lama      the same-shape patch moved to background, when it fits
The key question is how often removing the partner moves the score across 0.50.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cca import probe_variants, uiuc_mapped_pairs
from cca_inpaint import Inpainter, control_mask, partner_mask
from data import OBJECTS
from infer import load_object_model, open_benchmark_image
from metrics import box_iou_one, read_cache, suppression
from fixed_box import score_fixed_box

CORE = ('person', 'horse', 'bicycle')


def probes_for(scene, raw):
    pairs = uiuc_mapped_pairs(scene['gt'])
    output = []
    for candidate in suppression([[*r, i] for i, r in enumerate(raw)]):
        label, box, score, _ = candidate
        if label not in CORE or not .2 <= score <= .8:
            continue
        matches = [(box_iou_one(box, [t['box']])[0], other) for person, obj in pairs
                   for t, other in ((person, obj), (obj, person)) if t['label'] == label]
        overlap, partner = max(matches, key=lambda m: m[0], default=(0, None))
        if overlap >= .5:
            output.append((candidate, partner['box']))
    return output


def summarize(rows):
    def stats(chosen):
        out = {'n_probes': len(chosen)}
        for name in ('local_blur', 'local_mean', 'partner_mean', 'partner_lama', 'background_mean', 'background_lama'):
            have = [r for r in chosen if 's_' + name in r]
            drops = np.array([r['s_full'] - r['s_' + name] for r in have])
            out[name] = None if not have else {
                'n': len(have), 'median_drop_pp': 100 * float(np.median(drops)),
                'mean_drop_pp': 100 * float(drops.mean()),
                'crossed_below_0.5': sum(r['s_full'] >= .5 > r['s_' + name] for r in have),
                'crossed_above_0.5': sum(r['s_full'] < .5 <= r['s_' + name] for r in have)}
        for fill in ('mean', 'lama'):
            paired = [r for r in chosen if f's_background_{fill}' in r and f's_partner_{fill}' in r]
            diff = np.array([r[f's_background_{fill}'] - r[f's_partner_{fill}'] for r in paired])
            if len(diff):
                rng = np.random.default_rng(543)
                boot = diff[rng.integers(0, len(diff), size=(2000, len(diff)))].mean(axis=1)
                out[f'partner_minus_background_extra_drop_{fill}'] = {
                    'n': len(diff), 'mean_pp': 100 * float(diff.mean()), 'median_pp': 100 * float(np.median(diff)),
                    'mean_95ci_pp': [100 * float(x) for x in np.percentile(boot, [2.5, 97.5])]}
        return out

    result = {'all': stats(rows)}
    for split in ('test', 'fit+val'):
        result[split] = stats([r for r in rows if (r['split'] == 'test') == (split == 'test')])
    for label in CORE:
        result['test/' + label] = stats([r for r in rows if r['split'] == 'test' and r['label'] == label])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for attr in ('dataset', 'cache', 'weights', 'output'):
        cli.add_argument(attr, type=Path)
    cli.add_argument('--render', type=Path)
    cli.add_argument('--threads', type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    scenes = [r for r in manifest['images'] if r['infer']]
    raw = read_cache(args.cache / 'r50.jsonl')
    lama = Inpainter('cpu')
    model, labels = load_object_model('r50', args.weights, 400)
    if args.render:
        args.render.mkdir(parents=True, exist_ok=True)
    done = read_cache(args.output) if args.output.exists() else {}
    start, n = time.monotonic(), 0
    with args.output.open('a') as stream, torch.inference_mode():
        for scene in scenes:
            if scene['id'] in done:
                continue
            targets = probes_for(scene, raw[scene['id']])
            rows = []
            if targets:
                image, _ = open_benchmark_image(args.dataset / 'images' / scene['file'])
                for candidate, partner in targets:
                    label, box, score, index = candidate
                    variants, geometry, target, overlap = probe_variants(OBJECTS, image, candidate, scene['gt'], partner)
                    row = {'candidate_id': index, 'label': label, 'bbox_xyxy': box, 'raw_score': score,
                           'split': scene['split'], 's_full': score_fixed_box(model, image, box, labels[label], 'cpu'),
                           'partner_masked_fraction': geometry.get('partner_masked_fraction')}
                    for name in ('local_blur', 'local_mean', 'partner_removed', 'background_control'):
                        if name in variants:
                            key = {'partner_removed': 'partner_mean', 'background_control': 'background_mean'}.get(name, name)
                            row['s_' + key] = score_fixed_box(model, variants[name], box, labels[label], 'cpu')
                    if 'partner_removed' in variants:
                        gt_box = target['box'] if target is not None and overlap >= .5 else box
                        mask, partner_rect, _ = partner_mask(image, box, gt_box, partner)
                        filled = lama(image, mask)
                        row['s_partner_lama'] = score_fixed_box(model, filled, box, labels[label], 'cpu')
                        if args.render:
                            filled.save(args.render / f"{scene['id']}_{index}_partner_lama.png", compress_level=3)
                        control = geometry.get('background_control_xyxy')
                        if control:
                            filled = lama(image, control_mask(image, mask, partner_rect, control))
                            row['s_background_lama'] = score_fixed_box(model, filled, box, labels[label], 'cpu')
                    rows.append(row)
                    n += 1
                    if n % 10 == 0:
                        print(f'{n} probes | {(time.monotonic() - start) / n:.1f}s/probe', flush=True)
            stream.write(json.dumps({'id': scene['id'], 'pred': rows}, allow_nan=False) + '\n')
            stream.flush()
    rows = [p for probes in read_cache(args.output).values() for p in probes]
    summary = summarize(rows)
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['test'], indent=1))


if __name__ == '__main__':
    main()

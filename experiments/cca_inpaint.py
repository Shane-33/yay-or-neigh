"""Partner removal with LaMa inpainting instead of a flat mean-color fill.

For every cached CCA probe that has a partner mask, this script:
  1. rebuilds the exact partner mask (pixel count is checked against cca.jsonl),
  2. fills it with LaMa inpainting (only masked pixels change; the target box is untouched),
  3. re-scores the same fixed box with the same Faster R-CNN ROI head used by cca.py,
  4. does the same for the same-shape background control when one exists.
The inpainted images are saved, which gives the proposal's "partner-removed" image set.

Example:
  python cca_inpaint.py data/uiuc results/uiuc/r50.jsonl results/uiuc/cca.jsonl "$WEIGHTS" \
      results/uiuc/cca_lama.jsonl --render data/cca-rendered/uiuc-lama
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cca import load_scene, probe_targets, probe_variants
from data import OBJECTS
from infer import load_object_model
from metrics import read_cache

from fixed_box import mask_box, pixel_rect, score_fixed_box


class Inpainter:
    def __init__(self, device):
        from simple_lama_inpainting import SimpleLama

        self.model = SimpleLama(device=torch.device(device))

    def __call__(self, image, mask):
        filled = self.model(image, mask).convert('RGB')
        if filled.size != image.size:
            filled = filled.crop((0, 0, image.width, image.height))
        # Keep every pixel outside the mask exactly as in the original image.
        return Image.composite(filled, image, mask)


def partner_mask(image, box, target_gt, partner_gt):
    """Same mask as fixed_box.make_variants: partner rectangle minus both protected boxes."""
    protected = pixel_rect(box, image)
    gt_protected = pixel_rect(target_gt, image)
    partner = pixel_rect(partner_gt, image)
    mask = Image.new('L', image.size)
    mask_box(mask, partner, 255)
    mask_box(mask, protected, 0)
    mask_box(mask, gt_protected, 0)
    return mask, partner, protected


def control_mask(image, mask, partner, control):
    out = Image.new('L', image.size)
    out.paste(mask.crop(partner), tuple(control))
    return out


def summarize(rows, split_of):
    summary = {}
    for split in ('fit', 'val', 'test', 'all'):
        chosen = [r for r in rows if split == 'all' or split_of.get(r['id']) == split]
        entry = {'n_probes': len(chosen)}
        for name in ('partner_mean', 'partner_lama', 'background_mean', 'background_lama'):
            drops = [r['s_full'] - r['s_' + name] for r in chosen if 's_' + name in r]
            entry[f'median_drop_pp_{name}'] = 100 * float(np.median(drops)) if drops else None
            entry[f'n_{name}'] = len(drops)
        pairs = [(r['s_background_lama'] - r['s_partner_lama']) for r in chosen if 's_background_lama' in r]
        entry['median_partner_minus_background_extra_drop_pp_lama'] = 100 * float(np.median(pairs)) if pairs else None
        summary[split] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('dataset', 'predictions', 'cca', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--hico', action='store_true')
    parser.add_argument('--render', type=Path, help='folder for the inpainted PNGs')
    parser.add_argument('--lama-device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    key = 'image_id' if args.hico else 'id'
    scenes = {r[key]: r for r in manifest['images']}
    predictions = read_cache(args.predictions)
    cached = read_cache(args.cca)
    # Build LaMa first: load_object_model points torch.hub at the detector weights folder.
    lama = Inpainter(args.lama_device)
    model, labels = load_object_model('r50', args.weights, 400)
    if args.render:
        args.render.mkdir(parents=True, exist_ok=True)
    done = read_cache(args.output) if args.output.exists() else {}
    start, recheck = time.monotonic(), []
    with args.output.open('a') as stream, torch.inference_mode():
        for n, (image_id, probes) in enumerate(cached.items(), 1):
            if image_id in done:
                continue
            scene = scenes[image_id]
            image, truth, mapped = load_scene(args.dataset, manifest, scene, args.hico)
            saved = {p['candidate_id']: p for p in probes}
            rows = []
            for detection, partner in probe_targets(predictions[image_id], mapped):
                probe = saved[detection[3]]
                if 's_partner_removed' not in probe:
                    continue
                label, box = detection[0], detection[1]
                _, _, target, overlap = probe_variants(OBJECTS, image, detection, truth, partner)
                gt_box = target['box'] if target is not None and overlap >= 0.5 else box
                mask, partner_rect, protected = partner_mask(image, box, gt_box, partner)
                if mask.histogram()[255] != probe['partner_masked_pixels']:
                    raise ValueError(f'Rebuilt mask differs from cache for {image_id} / {detection[3]}')
                filled = lama(image, mask)
                if image.crop(protected).tobytes() != filled.crop(protected).tobytes():
                    raise AssertionError(f'Target pixels changed for {image_id}')
                s_full = score_fixed_box(model, image, box, labels[label], 'cpu')
                recheck.append(abs(s_full - probe['s_full']))
                row = {'candidate_id': detection[3], 'label': label, 'bbox_xyxy': box,
                       's_full': probe['s_full'], 's_partner_mean': probe['s_partner_removed'],
                       's_partner_lama': score_fixed_box(model, filled, box, labels[label], 'cpu')}
                if args.render:
                    filled.save(args.render / f'{image_id}_{detection[3]}_partner_lama.png', compress_level=3)
                control = probe.get('background_control_xyxy')
                if control:
                    filled_control = lama(image, control_mask(image, mask, partner_rect, control))
                    row['s_background_mean'] = probe['s_background_control']
                    row['s_background_lama'] = score_fixed_box(model, filled_control, box, labels[label], 'cpu')
                    if args.render:
                        filled_control.save(args.render / f'{image_id}_{detection[3]}_background_lama.png',
                                            compress_level=3)
                rows.append(row)
            stream.write(json.dumps({'id': image_id, 'pred': rows}, separators=(',', ':'), allow_nan=False) + '\n')
            stream.flush()
            if n == 1 or n % 20 == 0 or n == len(cached):
                print(f'LaMa CCA {n}/{len(cached)} | {(time.monotonic() - start) / n:.1f}s/image', flush=True)

    rows = [{'id': i, **p} for i, probes in read_cache(args.output).items() for p in probes]
    split_of = {i: s.get('split', 'test') for i, s in scenes.items()}
    summary = {'n_images': len(cached), 'max_abs_s_full_recheck': max(recheck, default=None),
               **summarize(rows, split_of)}
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['test' if not args.hico else 'all'], indent=1))


if __name__ == '__main__':
    main()

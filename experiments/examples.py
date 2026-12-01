"""Render held-out UIUC phrase failures and run paired target-occlusion checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from cca import probe_targets, uiuc_mapped_pairs
from data import CONTROLS, PHRASES
from decode import composition, fit_layout
from experiment import save_json
from infer import load_object_model, open_benchmark_image
from metrics import read_cache, suppression

from fixed_box import make_variants, pixel_rect, score_fixed_box


def draw_image(image, boxes, size):
    view = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', size, '#e8eef2')
    draw = ImageDraw.Draw(view)
    sx, sy = view.width / image.width, view.height / image.height
    for box, color in boxes:
        a, b, c, d = box
        draw.rectangle((a * sx, b * sy, c * sx, d * sy), outline=color, width=3)
    canvas.paste(view, ((size[0] - view.width) // 2, (size[1] - view.height) // 2))
    return canvas


def phrase_examples(dataset, test, raw, grounding, layout, output):
    page = Image.new('RGB', (1040, 674), '#f7f9fa')
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default
    draw.text((14, 8), 'UIUC held-out · High-scoring hard negatives', font=font(size=22), fill='#132b38')
    draw.text((14, 37), 'Pink: Grounding DINO    Green: objects then relation    Blue: annotated “next to” region',
              font=font(size=13), fill='#3c596a')
    for index, (phrase, control) in enumerate(zip(PHRASES, CONTROLS, strict=True)):
        eligible = [s for s in test if s['labels'][phrase] < 0 and s['labels'][control] > 0]
        positive = [(q[2], s['id'], q, s) for s in eligible for q in grounding[s['id']] if q[0] == phrase]
        confidence, _, pred, scene = max(positive, key=lambda t: t[:2])
        objects = suppression([[*r, i] for i, r in enumerate(raw[scene['id']])])
        pairs = [r for r in composition(objects, layout) if r[0] == phrase]
        pair = max(pairs, key=lambda r: r[2], default=None)
        gt = [a for a in scene['gt'] if a['label'] == control]
        image, _ = open_benchmark_image(dataset / 'images' / scene['file'])
        y = 65 + index * 302
        draw.text((14, y), f"{scene['id']}   {phrase.replace('_',' ')}", font=font(size=17), fill='#132b38')
        predictions = [(pred[1], '#ff78b1')] + [(a['box'], '#37c9ff') for a in gt]
        alternative = ([(pair[1], '#56ed9b')] if pair else []) + [(a['box'], '#37c9ff') for a in gt]
        draw.text((14, y+22), f"DINO score {confidence:.3f} · returned text {pred[3] or '(empty)'}", font=font(size=14), fill='#3c596a')
        draw.text((533, y+22), f"Composition score {pair[2]:.3f}" if pair else 'No composition recovered',
                  font=font(size=14), fill='#3c596a')
        page.paste(draw_image(image, predictions, (494, 248)), (14, y+43))
        page.paste(draw_image(image, alternative, (494, 248)), (533, y+43))
    page.save(output / 'phrase_failure_examples.jpg', quality=94)


def target_occlusion(dataset, test, cca, raw, weights, output):
    plans = []
    for scene in test:
        usable = [r for r in cca.get(scene['id'], []) if r['label'] == 'person' and 's_partner_removed' in r and r['target_gt_iou'] >= .50]
        if usable:
            plans.append((scene, max(usable, key=lambda r: r['original_score'])))
    model, labels = load_object_model('r50', weights, 400)
    inspect = []
    rows = []
    with torch.inference_mode():
        for scene, probe in plans:
            actor_id = probe['candidate_id']
            candidates = dict((r[3], (r, other)) for r, other in probe_targets(raw[scene['id']], uiuc_mapped_pairs(scene['gt'])))
            proposal, partner = candidates[actor_id]
            if not partner:
                continue
            image, _ = open_benchmark_image(dataset / 'images' / scene['file'])
            box = proposal[1]
            from metrics import box_iou_one
            own = max((a['box'] for a in scene['gt'] if a['label'] == 'person' and not a['ignore']),
                      key=lambda b: box_iou_one(box, [b])[0])
            variants, _ = make_variants(image, box, own, partner, [a['box'] for a in scene['gt'] if a['label'] in labels])
            if 'partner_removed' not in variants:
                raise AssertionError(scene['id'])
            left, top, right, bottom = pixel_rect(box, image)
            band = (left, top + (bottom - top) * 3 // 8, right, top + (bottom - top) * 5 // 8)
            fill = tuple(round(v) for v in ImageStat.Stat(image).mean)
            visible, masked = image.copy(), variants['partner_removed'].copy()
            visible.paste(fill, band)
            masked.paste(fill, band)
            a = score_fixed_box(model, visible, box, labels['person'], 'cpu')
            b = score_fixed_box(model, masked, box, labels['person'], 'cpu')
            rows.append({'image_id': scene['id'], 'candidate_id': actor_id, 'occluded_pixels_xyxy': band,
                         's_full': probe['s_full'], 's_partner_removed': probe['s_partner_removed'],
                         's_occluded_with_partner': a, 's_occluded_without_partner': b})
            inspect.append((abs(a - b), scene['id'], visible, masked, box, a, b))
    normal = np.array([r['s_full'] - r['s_partner_removed'] for r in rows])
    occluded = np.array([r['s_occluded_with_partner'] - r['s_occluded_without_partner'] for r in rows])
    save_json(output / 'target_occlusion.json', {'n_fixed_person_boxes': len(rows), 'median_partner_effect_clear_pp': 100 * float(np.median(normal)),
                                               'median_partner_effect_occluded_pp': 100 * float(np.median(occluded)),
                                               'paired_median_interaction_pp': 100 * float(np.median(occluded - normal)), 'rows': rows})
    if inspect:
        _, key, a, b, box, s1, s2 = max(inspect, key=lambda r: (r[0], r[1]))
        page = Image.new('RGB', (1040, 388), '#f7f9fa')
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default
        draw.text((14, 12), f'Fixed-box target occlusion · {key}', font=font(size=23), fill='#132b38')
        for dataset, x, title, score in ((a, 14, 'Partner present', s1), (b, 531, 'Partner masked outside target', s2)):
            draw.text((x, 45), f'{title}  |  ROI score {score:.4f}', font=font(size=16), fill='#3c596a')
            page.paste(draw_image(dataset, [(box, '#28c4fb')], (494, 305)), (x, 73))
        page.save(output / 'target_occlusion_example.jpg', quality=94)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('data', 'cache', 'weights', 'output'):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    scenes = json.loads((args.data / 'manifest.json').read_text())['images']
    raw, phrase, cca = [read_cache(args.cache / key) for key in ('r50.jsonl', 'phrase-mps.jsonl', 'cca.jsonl')]
    train = [r for r in scenes if r['split'] in ('train', 'fit')]
    test = [r for r in scenes if r['split'] == 'test']
    phrase_examples(args.data, test, raw, phrase, fit_layout(train), args.output)
    target_occlusion(args.data, test, cca, raw, args.weights, args.output)


if __name__ == '__main__':
    main()

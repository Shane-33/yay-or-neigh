"""Run fixed-candidate pixel ablation on a locked stratified subset."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageStat

from data import PHRASES, CONTROLS
from decode import union
from infer import load_object_model, open_benchmark_image
from metrics import box_iou_one, read_cache, suppression

from fixed_box import make_variants, pixel_rect, score_fixed_box


def select_uiuc(scenes):
    grouped = defaultdict(list)
    for scene in scenes:
        positive = next((label for label in (*PHRASES, *CONTROLS) if scene['labels'][label] == 1), None)
        if positive:
            grouped[scene['split'], positive].append(scene)
    rng = random.Random(543)
    selected = []
    quotas = {'test': 28, 'fit': 18, 'val': 7}
    for (split, _), group in sorted(grouped.items()):
        if split in quotas:
            selected.extend(rng.sample(group, min(quotas[split], len(group))))
    return selected


def select_hico(scenes):
    grouped = defaultdict(list)
    for scene in scenes:
        grouped[scene['group'], scene['contains_rare_triplet']].append(scene)
    rng = random.Random(543)
    return [r for group in grouped.values() for r in rng.sample(group, min(14, len(group)))]


def probe_variants(labels, image, candidate, truth, partner_gt):
    label, box, _, _ = candidate
    target = max((a for a in truth if a['label'] == label and not a['ignore']),
                 key=lambda a: box_iou_one(box, [a['box']])[0], default=None)
    overlap = float(box_iou_one(box, [target['box']])[0]) if target else 0.0
    # The grouping and fixed partner removal are evaluated against annotated instances.
    # Local-only variants depend only on the candidate box and the input image.
    objects = [a['box'] for a in truth if a['label'] in labels]
    variants, geometry = make_variants(image, box, target['box'] if overlap >= 0.5 else box,
                                       partner_gt or box, objects)
    fill = tuple(round(value) for value in ImageStat.Stat(image).mean)
    local_rect = geometry['local_keep_xyxy']
    mean_variant = Image.new('RGB', image.size, fill)
    mean_variant.paste(image.crop(local_rect), local_rect)
    variants['local_mean'] = mean_variant
    variants['local_blur'] = variants.pop('local')
    protected = pixel_rect(box, image)
    for name, variant in variants.items():
        if ImageChops.difference(image.crop(protected), variant.crop(protected)).getbbox():
            raise AssertionError(f'Edited fixed-box pixels in {name}')
    return variants, geometry, target, overlap


def ablate(model, labels, image, candidate, truth, partner_gt):
    label, box, score, index = candidate
    key = {'candidate_id': index, 'label': label, 'bbox_xyxy': box, 'original_score': score}
    variants, geometry, target, overlap = probe_variants(labels, image, candidate, truth, partner_gt)
    scores = {'s_' + name: score_fixed_box(model, variant, box, labels[label], 'cpu')
              for name, variant in variants.items()}
    return {**key, **scores, **geometry, 'target_gt_iou': overlap,
            'occluded': target.get('occluded') if target and overlap >= 0.5 else None,
            'truncated': target.get('truncated') if target and overlap >= 0.5 else None}


def probe_targets(raw, mapped_pairs):
    objects = suppression([[*r, i] for i, r in enumerate(raw)])
    eligible = [r for r in objects if r[0] in ('person', 'horse', 'bicycle')]
    if not eligible:
        return []
    # Source proposal score selects both probes before any annotation matching.
    primary = max((o for o in eligible if o[0] == 'person'), key=lambda r: r[2], default=eligible[0])
    borderline = min(eligible, key=lambda o: abs(o[2] - 0.5))
    output = []
    for candidate in {r[3]: r for r in (primary, borderline)}.values():
        partners = [(box_iou_one(candidate[1], [target['box']])[0], other['box'])
                    for person, obj in mapped_pairs for target, other in ((person, obj), (obj, person))
                    if target['label'] == candidate[0]]
        overlap, partner_gt = max(partners, default=(0, None))
        if overlap < 0.5:
            partner_gt = None
        output.append((candidate, partner_gt))
    return output


def hico_annotations(manifest, scene):
    names = manifest['object_labels']
    return [{'label': names[a['label']], 'box': a['box'], 'ignore': False} for a in scene['objects']]


def uiuc_mapped_pairs(annotations):
    positive = [r for r in annotations if not r['ignore']]
    people = [r for r in positive if r['label'] == 'person']
    result = []
    for phrase in [r for r in positive if r['label'] in (*PHRASES, *CONTROLS)]:
        partner = phrase['label'].split('_')[-1]
        pairs = [(h, o) for h in people for o in positive if o['label'] == partner]
        if pairs:
            overlaps = box_iou_one(phrase['box'], [union(h['box'], o['box']) for h, o in pairs])
            index = int(overlaps.argmax())
            if overlaps[index] >= 0.5:
                result.append(pairs[index])
    return result


def load_scene(dataset, manifest, scene, hico):
    image, _ = open_benchmark_image(dataset / 'images' / scene['filename' if hico else 'file'])
    if not hico:
        return image, scene['gt'], uiuc_mapped_pairs(scene['gt'])
    truth = hico_annotations(manifest, scene)
    mapped = [(truth[h], truth[o]) for h, o, v in scene['relations']
              if manifest['verb_labels'][v] != 'no_interaction']
    return image, truth, mapped


def export_variants(args, manifest, predictions):
    from data import OBJECTS

    cached = read_cache(args.output)
    output = args.export_variants
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'index.jsonl').open('w') as index:
        for scene in manifest['images']:
            image_id = scene['image_id' if args.hico else 'id']
            if image_id not in cached:
                continue
            image, truth, mapped = load_scene(args.dataset, manifest, scene, args.hico)
            saved = {r['candidate_id']: r for r in cached[image_id]}
            for detection, partner in probe_targets(predictions[image_id], mapped):
                probe = saved[detection[3]]
                variants, geometry, _, _ = probe_variants(OBJECTS, image, detection, truth, partner)
                stable_geometry = {k: list(v) if isinstance(v, tuple) else v for k, v in geometry.items()}
                if any(probe[k] != v for k, v in stable_geometry.items()):
                    raise ValueError(f'Cached geometry changed for {image_id}')
                for key, variant in variants.items():
                    if 's_' + key not in probe:
                        raise ValueError(f'No cached score for {image_id} / {key}')
                    if key == 'full':
                        filename = scene['filename' if args.hico else 'file']
                        path = (args.dataset / 'images' / filename).resolve().relative_to(output.parents[1].resolve())
                    else:
                        filename = f'{image_id}_{detection[3]}_{key}.png'
                        variant.save(output / filename, compress_level=3)
                        path = (output / filename).resolve().relative_to(output.parents[1].resolve())
                    index.write(json.dumps({'image_id': image_id, 'candidate_id': detection[3], 'condition': key,
                                            'path_from_data': str(path), 'score': probe['s_' + key]}) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'cache', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--hico', action='store_true')
    parser.add_argument('--export-variants', type=Path, help='Render scored variants under data/cca-rendered/<dataset>')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    manifest_source = (args.dataset / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_source)
    predictions = read_cache(args.cache)
    if args.export_variants:
        export_variants(args, manifest, predictions)
        return
    selected = (select_hico if args.hico else select_uiuc)(manifest['images'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plan_path = args.output.with_suffix('.plan.json')
    plan = {'source_manifest_sha256': hashlib.sha256(manifest_source).hexdigest(), 'seed': 543,
            'selected': [r['image_id' if args.hico else 'id'] for r in selected],
            'splits': dict(Counter(r.get('split', 'test') for r in selected))}
    done = read_cache(args.output) if args.output.exists() else {}
    if done and json.loads(plan_path.read_text()) != plan:
        raise ValueError('CCA selection changed. Use a fresh output file')
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    model, labels = load_object_model('r50', args.weights, 400)
    with args.output.open('a') as result, torch.inference_mode():
        for i, scene in enumerate(selected, 1):
            image_id = scene['image_id' if args.hico else 'id']
            if image_id in done or image_id not in predictions:
                continue
            image, true_boxes, mapped = load_scene(args.dataset, manifest, scene, args.hico)
            prepared = [ablate(model, labels, image, candidate, true_boxes, partner)
                        for candidate, partner in probe_targets(predictions[image_id], mapped)]
            result.write(json.dumps({'id': image_id, 'pred': prepared}, separators=(',', ':'), allow_nan=False) + '\n')
            result.flush()
            if i % 10 == 0 or i == len(selected):
                print(f'CCA {i}/{len(selected)}', flush=True)


if __name__ == '__main__':
    main()

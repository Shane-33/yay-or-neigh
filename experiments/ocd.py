"""Run a balanced diagnostic on the released OCD synthetic gravity images."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from data import write_manifest
from experiment import full_cache, save_json
from external import gt_coco, write_image
from metrics import box_iou_one, suppression


ARCHIVES = {'original': 'stimulus_gravity_ori', 'altered': 'stimulus_gravity'}


def source_scene(filename):
    return filename.rsplit('_cam_', 1)[0]


def prepare(annotation, archives, output):
    raw = json.loads(annotation.read_text())
    label = {r['id']: r['name'] for r in raw['categories'] if r['name'] not in ('pillow', 'towel')}
    gold = {r['image_id']: r for r in raw['annotations'] if r['category_id'] in label}
    groups = defaultdict(list)
    for frame in raw['images']:
        if frame['id'] in gold:
            condition = 'original' if '_gravity_original_' in frame['file_name'] else 'altered'
            groups[condition, label[gold[frame['id']]['category_id']]].append(frame)
    rng = random.Random(549)
    selected = defaultdict(list)
    classes = sorted(set(label.values()))
    for name in classes:
        unique = {}
        for condition in ARCHIVES:
            views = groups[condition, name].copy()
            rng.shuffle(views)
            unique[condition] = {source_scene(r['file_name']): r for r in views}
        quantity = min(5, *(len(v) for v in unique.values()))
        for condition in ARCHIVES:
            selected[condition].extend(rng.sample(list(unique[condition].values()), quantity))
    if not selected:
        raise ValueError('No common COCO categories in the two OCD conditions')
    image_dir = output / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition, archive_name in ARCHIVES.items():
        with ZipFile(archives / (archive_name + '.zip')) as archive:
            members = set(archive.namelist())
            for frame in selected[condition]:
                filename = frame['file_name']
                if filename not in members:
                    raise FileNotFoundError(filename)
                data = archive.read(filename)
                name = f"ocd_{frame['id']}.png"
                w, h = write_image(image_dir, name, data)
                if (w, h) != (frame['width'], frame['height']):
                    raise ValueError(f'Size disagreement for {filename}')
                ann = gold[frame['id']]
                focal = gt_coco(label[ann['category_id']], ann['bbox'])
                rows.append({'id': Path(name).stem, 'file': name, 'source_file': filename, 'condition': condition,
                             'width': w, 'height': h, 'split': 'test', 'infer': True, 'focal': focal, 'gt': [focal],
                             'sha256': hashlib.sha256(data).hexdigest()})
    write_manifest(output, rows, dataset='OCD VirtualHome gravity diagnostic', seed=549,
                   detector_labels=sorted({r['focal']['label'] for r in rows}),
                   source='https://github.com/kreimanlab/WhenPigsFlyContext')


def evaluate(dataset, cache, output):
    frames = json.loads((dataset / 'manifest.json').read_text())['images']
    predictions = full_cache(frames, cache)
    counts = defaultdict(list)
    for frame in frames:
        target = frame['focal']
        candidates = suppression([[*d, i] for i, d in enumerate(predictions[frame['id']])])
        score = max((d[2] for d in candidates if d[0] == target['label'] and
                     box_iou_one(d[1], [target['box']])[0] >= 0.50), default=0.0)
        counts[frame['condition'], target['label']].append(score)
    result = {}
    for condition in ARCHIVES:
        per_class = {name: {'n': len(scores), 'recovered': sum(score >= .50 for score in scores)}
                     for (arm, name), scores in counts.items() if arm == condition}
        n = sum(x['n'] for x in per_class.values())
        recovered = sum(x['recovered'] for x in per_class.values())
        result[condition] = {'n': n, 'recovered': recovered, 'recall_at_0.5': recovered / n, 'per_class': per_class}
    save_json(output, {'n_images': len(frames), 'conditions': result,
                       'scope': 'category-balanced unpaired sample, one view per source scene within condition'})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='mode', required=True)
    prepare_args = commands.add_parser('prepare')
    evaluate_args = commands.add_parser('eval')
    for name in ('annotation', 'archives', 'output'):
        prepare_args.add_argument(name, type=Path)
    for name in ('dataset', 'cache', 'output'):
        evaluate_args.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.mode == 'prepare':
        prepare(args.annotation, args.archives, args.output)
    else:
        evaluate(args.dataset, args.cache, args.output)


if __name__ == '__main__':
    main()

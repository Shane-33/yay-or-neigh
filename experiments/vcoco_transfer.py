"""Run HICO-trained PViC on aligned V-COCO riding roles as a transfer diagnostic."""

import argparse
import concurrent.futures
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import requests
from PIL import Image

from decode import fit_layout
from experiment import save_json
from hico_extension import two_rides


def prepare(args):
    with ZipFile(args.coco) as archive:
        coco = json.loads(archive.read('annotations/instances_val2014.json'))
    source = next(r for r in json.loads(args.roles.read_text()) if r['action_name'] == 'ride')
    names = {r['id']: r['name'] for r in coco['categories']}
    hico = json.loads(args.hico.read_text())
    ids = {v: i for i, v in enumerate(hico['object_labels'])}
    role_verb = hico['verb_labels'].index('ride')
    boxes = {e['id']: e for e in coco['annotations']}
    images = {r['id']: r for r in coco['images']}
    n = len(source['ann_id'])
    partners = source['role_object_id'][n:]
    positives = defaultdict(list)
    group = defaultdict(set)
    for i, ref in enumerate(source['image_id']):
        person = boxes.get(source['ann_id'][i])
        partner = boxes.get(partners[i])
        if not source['label'][i] or not person or not partner or person['image_id'] != ref or partner['image_id'] != ref:
            continue
        label = names[partner['category_id']]
        if label in ('horse', 'bicycle'):
            positives[ref].append((person, partner))
            group[label].add(ref)
    rng = random.Random(549)
    selected_pos = set().union(*(rng.sample(sorted(group[k]), min(30, len(group[k]))) for k in ('horse', 'bicycle')))
    present = defaultdict(set)
    for entry in coco['annotations']:
        label = names[entry['category_id']]
        if label in ('horse', 'bicycle', 'person'):
            present[entry['image_id']].add(label)
    controls = [r for r in set(source['image_id']) if r in images and r not in positives
                and 'person' in present[r] and bool(present[r] & {'horse', 'bicycle'})]
    sampled = sorted(selected_pos | set(rng.sample(sorted(controls), min(36, len(controls)))))
    image_dir = args.output / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)

    def get_image(index):
        ref = images[index]
        filename = ref['file_name']
        url = f'https://s3.amazonaws.com/images.cocodataset.org/val2014/{filename}'
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.content
        with Image.open(io.BytesIO(data)) as img:
            assert img.size == (ref['width'], ref['height'])
            img.verify()
        (image_dir / filename).write_bytes(data)
        objects, links, object_ids = [], [], {}
        for h, o in positives[index]:
            ids_in_frame = []
            for box in (h, o):
                if box['id'] not in object_ids:
                    a, b, w, d = box['bbox']
                    object_ids[box['id']] = len(objects)
                    objects.append({'label': ids[names[box['category_id']]], 'box': [a, b, a + w, b + d]})
                ids_in_frame.append(object_ids[box['id']])
            links.append([*ids_in_frame, role_verb])
        return {'image_id': f'VCOCO_{index:012}', 'filename': filename, 'width': ref['width'], 'height': ref['height'],
                'objects': objects, 'relations': links, 'image_sha256': hashlib.sha256(data).hexdigest()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        selected = list(pool.map(get_image, sampled))
    result = {k: hico[k] for k in ('annotation_sha256', 'object_labels', 'verb_labels', 'correspondence')}
    result.update(split='V-COCO test ride role transfer diagnostic', seed=549, images=selected,
                  source='https://github.com/s-gupta/v-coco', sampled_positive_images=len(selected_pos))
    save_json(args.output / 'manifest.json', result)
    print(len(selected), 'V-COCO images', len(selected_pos), 'with matched riding roles')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for mode, names in [('prepare', ('coco', 'roles', 'hico', 'output')), ('eval', ('dataset', 'inference', 'uiuc', 'output'))]:
        command = sub.add_parser(mode)
        for name in names:
            command.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.mode == 'prepare':
        prepare(args)
    else:
        manifest = json.loads((args.dataset / 'manifest.json').read_text())
        cache = {r['image_id']: r for r in map(json.loads, args.inference.read_text().splitlines())}
        assert len(cache) == len(manifest['images'])
        layout = fit_layout([r for r in json.loads(args.uiuc.read_text())['images'] if r['split'] in ('train', 'fit')])
        metrics = two_rides(manifest['images'], cache, manifest, layout)
        counts = Counter('ride_positive' if r['relations'] else 'no_riding_role' for r in manifest['images'])
        save_json(args.output, {'n_images': len(cache), 'counts': dict(counts), 'riding_union_AP': metrics,
                                'scope': 'HICO-trained zero-finetuning transfer, aligned union-box AP only'})


if __name__ == '__main__':
    main()

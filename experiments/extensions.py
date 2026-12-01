"""Prepare the fresh HICO-DET and vocabulary-aligned UnRel evaluation sets."""

import argparse
import hashlib
import io
import json
import random
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from data import ALIASES, OBJECTS, write_manifest


def hico(annotations, parquet, output, previous):
    module_dir = Path(__file__).resolve().parents[1] / 'hico_misbinding'
    sys.path.insert(0, str(module_dir))
    from prepare import build_scene, extract_images, iou

    old = json.loads(previous.read_text())
    excluded = {r['image_id'] for r in old['images']} | set(old['review_exclusions'])
    data = json.loads(annotations.read_text())
    triplet = {(obj, verb): hoi for hoi, obj, verb in data['correspondence']}
    rare = set(data['rare'])
    pools = defaultdict(list)
    for index, file in enumerate(data['filenames']):
        if Path(file).stem in excluded:
            continue
        scene = build_scene(data, index)
        if scene is None:
            continue
        positive = [r for r in scene['relations'] if data['verbs'][r[2]] != 'no_interaction']
        actors = {h for h, _, _ in positive}
        size_pixels = scene['width'] * scene['height']
        visible = [scene['objects'][h]['box'] for h in actors]
        visible = [b for b in visible if (b[2] - b[0]) * (b[3] - b[1]) >= size_pixels * 0.003]
        # Require a visible, spatially distinct actor pair to avoid nested fragments.
        if not any(iou(a, b) < 0.10 and (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
                   for i, a in enumerate(visible) for b in visible[i + 1:]):
            continue
        scene['contains_rare_triplet'] = any(triplet[(scene['objects'][obj]['label'], verb)] in rare
                                              for _, obj, verb in positive)
        pools[scene['group'], scene['contains_rare_triplet']].append(scene)
    rng = random.Random(549)
    chosen = []
    for arrangement in ('shared_partner', 'separate_partners'):
        uncommon = pools[arrangement, True]
        common = pools[arrangement, False]
        uncommon_count = min(40, len(uncommon))
        for pool, count in ((uncommon, uncommon_count), (common, 80 - uncommon_count)):
            chosen.extend(sorted(rng.sample(pool, count), key=lambda row: row['image_id']))
    extract_images(parquet, chosen, output)
    saved = {key: old[key] for key in ('split', 'annotation_source', 'image_source', 'object_labels',
                                      'verb_labels', 'correspondence')}
    saved.update(annotation_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(), rare_ids=sorted(rare),
                 selection_seed=549, excluded_pilot_ids=sorted(excluded), images=chosen,
                 pool_counts={str(k): len(v) for k, v in pools.items()})
    (output / 'manifest.json').write_text(json.dumps(saved, separators=(',', ':')) + '\n')
    print('HICO held-out scenes', Counter((r['group'], r['contains_rare_triplet']) for r in chosen))


def items(value):
    return [value] if isinstance(value, dict) else list(value)


def unrel(archive, output):
    from scipy.io import loadmat

    images = output / 'images'
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(archive) as source:
        content = source.extractfile('annotations.mat').read()
        annotations = loadmat(io.BytesIO(content), simplify_cells=True)['annotations']
        for frame in annotations:
            relations = items(frame['relationships'])
            compatible = [r for r in relations if ALIASES.get(r['sub'], r['sub']) in OBJECTS
                          and ALIASES.get(r['obj'], r['obj']) in OBJECTS]
            if not compatible:
                continue
            filename = frame['filename']
            raw = source.extractfile(f'images/{filename}').read()
            with Image.open(io.BytesIO(raw)) as image:
                w, h = image.size
                image.verify()
            (images / filename).write_bytes(raw)

            def box(values):
                a, b, c, d = map(float, values)
                return [max(0, a - 1), max(0, b - 1), min(w, c), min(h, d)]

            gt = [{'label': ALIASES.get(o['category'], o['category']), 'box': box(o['box']), 'ignore': False}
                  for o in items(frame['objects']) if ALIASES.get(o['category'], o['category']) in OBJECTS]
            gt = [r for r in gt if r['box'][0] < r['box'][2] and r['box'][1] < r['box'][3]]
            rows.append({'id': f"unrel_{frame['im_id']}", 'file': filename, 'width': w, 'height': h, 'split': 'test',
                         'gt': gt, 'sha256': hashlib.sha256(raw).hexdigest(), 'infer': True,
                         'relations': [[ALIASES.get(r['sub'], r['sub']), str(r['rels']), ALIASES.get(r['obj'], r['obj'])]
                                       for r in compatible]})
    write_manifest(output, rows, dataset='UnRel supported nouns', source='https://www.di.ens.fr/willow/research/unrel/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='dataset', required=True)
    hoi = sub.add_parser('hico')
    for name in ('annotations', 'parquet', 'output', 'previous'):
        hoi.add_argument(name, type=Path)
    unusual = sub.add_parser('unrel')
    unusual.add_argument('archive', type=Path)
    unusual.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.dataset == 'hico':
        hico(args.annotations, args.parquet, args.output, args.previous)
    else:
        unrel(args.archive, args.output)


if __name__ == '__main__':
    main()

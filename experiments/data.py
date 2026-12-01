"""Build frozen UIUC and VOC experiment manifests from benchmark archives."""

import argparse
import hashlib
import json
import random
import tarfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

OBJECTS = ('person', 'bicycle', 'car', 'dog', 'horse', 'bottle', 'couch', 'chair')
PHRASES = ('person_riding_horse', 'person_riding_bicycle')
CONTROLS = ('person_nextto_horse', 'person_nextto_bicycle')
ALIASES = {'sofa': 'couch', 'bike': 'bicycle'}


def parse_xml(content):
    xml = ElementTree.fromstring(content)
    w, h = (int(xml.findtext(f'size/{key}')) for key in ('width', 'height'))
    annotations = []
    for elem in xml.findall('object'):
        name = elem.findtext('name')
        label = ALIASES.get(name, name)
        if label not in (*OBJECTS, *PHRASES, *CONTROLS):
            continue
        b = elem.find('bndbox')
        a, c, d, e = (float(b.findtext(key)) for key in ('xmin', 'ymin', 'xmax', 'ymax'))
        box = [max(a - 1, 0), max(c - 1, 0), min(d, w), min(e, h)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        annotations.append({'label': label, 'box': box, 'ignore': elem.findtext('difficult') == '1',
                            'truncated': parse_flag(elem, 'truncated'), 'occluded': parse_flag(elem, 'occluded')})
    return w, h, annotations


def parse_flag(elem, name):
    value = elem.findtext(name)
    return bool(int(value)) if value in ('0', '1') else None


def write_manifest(out, rows, **metadata):
    out.mkdir(parents=True, exist_ok=True)
    groups = Counter(row['split'] for row in rows)
    result = {'images': rows, 'counts': dict(groups), 'coordinates': 'zero-based xyxy original pixels', **metadata}
    (out / 'manifest.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(out, dict(groups), flush=True)


def uiuc(archive, out):
    rng = random.Random(543)
    rows = []
    image_dir = out / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for split in ('test', 'train'):
            labels = {}
            for name in (*PHRASES, *CONTROLS):
                contents = source.read(f'VOC3000/ImageSets/Main/{name}_{split}.txt').decode()
                labels[name] = {x[0]: int(x[1]) for line in contents.splitlines() if (x := line.split())}
            assert all(set(group) == set(labels[PHRASES[0]]) for group in labels.values())
            for image_id in sorted(labels[PHRASES[0]]):
                name = image_id + '.jpg'
                img = source.read(f'VOC3000/JPEGImages/{name}')
                w, h, gt = parse_xml(source.read(f'VOC3000/Annotations/{image_id}.xml'))
                (image_dir / name).write_bytes(img)
                rows.append({'id': image_id, 'file': name, 'width': w, 'height': h, 'split': split, 'gt': gt,
                             'labels': {key: values[image_id] for key, values in labels.items()},
                             'sha256': hashlib.sha256(img).hexdigest(), 'infer': split == 'test'})
    # Keep any exact duplicate of a test image out of fit/validation.
    test_hashes = {r['sha256'] for r in rows if r['split'] == 'test'}
    fit_rows = [r for r in rows if r['split'] == 'train' and r['sha256'] not in test_hashes]
    excluded_count = sum(r['split'] == 'train' for r in rows) - len(fit_rows)
    used = set()
    groups = [[r for r in fit_rows if r['labels'][p] == 1] for p in (*PHRASES, *CONTROLS)]
    groups.append([r for r in fit_rows if all(v != 1 for v in r['labels'].values())])
    for group in groups:
        rng.shuffle(group)
        group = [r for r in group if r['sha256'] not in used]
        for idx, r in enumerate(group[:40]):
            if r['sha256'] in used:
                continue
            r['split'] = 'val' if idx < 12 else 'fit'
            r['infer'] = True
            used.add(r['sha256'])
    for r in rows:
        if r['split'] == 'train' and r['sha256'] in test_hashes:
            r['split'] = 'duplicate_of_test'
    write_manifest(out, rows, dataset='UIUC Phrasal VOC3000', archive=str(archive.resolve()), seed=543,
                   exact_train_test_duplicates=excluded_count, prompts=PHRASES,
                   source='https://vision.cs.uiuc.edu/phrasal/')


def voc(archive, out, split, uiuc_manifest):
    image_dir = out / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(uiuc_manifest.read_text())
    uiuc_hashes = {r['sha256'] for r in raw['images']}
    rows = []
    with tarfile.open(archive) as source:
        members = {m.name.removeprefix('./'): m for m in source if m.isfile()}
        prefix = next(key.split('/ImageSets/')[0] for key in members if key.endswith(f'/ImageSets/Main/{split}.txt'))

        def read(name):
            return source.extractfile(members[f'{prefix}/{name}']).read()

        for image_id in read(f'ImageSets/Main/{split}.txt').decode().split():
            name = image_id + '.jpg'
            img = read(f'JPEGImages/{name}')
            w, h, gt = parse_xml(read(f'Annotations/{image_id}.xml'))
            (image_dir / name).write_bytes(img)
            digest = hashlib.sha256(img).hexdigest()
            rows.append({'id': f'voc{image_id}', 'file': name, 'width': w, 'height': h, 'split': split,
                         'gt': gt, 'sha256': digest, 'uiuc_overlap_exact': digest in uiuc_hashes, 'infer': split == 'test'})
    write_manifest(out, rows, dataset='PASCAL VOC 2007', source='https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=('trainval', 'test'))
    parser.add_argument('--uiuc-manifest', type=Path)
    args = parser.parse_args()
    if args.split:
        voc(args.archive, args.output, args.split, args.uiuc_manifest)
    else:
        uiuc(args.archive, args.output)


if __name__ == '__main__':
    main()

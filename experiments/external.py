"""Prepare and evaluate small, annotated ContextShift and COCO-OOC samples."""

import argparse
import hashlib
import io
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from data import OBJECTS, write_manifest
from metrics import box_iou_one, evaluate, read_cache, suppression
from range_zip import RemoteZip


CS_URL = 'https://huggingface.co/datasets/contextshift/manipulation/resolve/main/contextshift.zip'
OOC_URL = 'https://zenodo.org/records/10913707/files/coco_ooc.zip?download=1'


def gt_coco(label, xywh, ignore=False):
    a, b, w, h = map(float, xywh)
    return {'label': label, 'box': [a, b, a + w, b + h], 'ignore': bool(ignore)}


def write_image(directory, filename, content):
    with Image.open(io.BytesIO(content)) as image:
        width, height = image.size
        image.verify()
    (directory / filename).write_bytes(content)
    return width, height


def contextshift(original, edited, dest):
    original = json.loads(original.read_text())
    edited = json.loads(edited.read_text())
    names = {a['id']: a['name'] for a in original['categories']}
    annotations = defaultdict(list)
    for r in original['annotations']:
        label = names[r['category_id']]
        if label in OBJECTS and r['bbox'][2] > 0 and r['bbox'][3] > 0:
            annotations[r['image_id']].append(gt_coco(label, r['bbox'], r['iscrowd']))
    changed = {r['id'] for r in edited['images']}
    images = {r['id']: r for r in original['images'] if r['id'] in changed}
    sampling = random.Random(549)
    output = dest / 'images'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    root = 'background/solid_color'
    with RemoteZip(CS_URL) as source, ZipFile(source) as archive:
        archive_names = set(archive.namelist())
        eligible = [r for r in images.values() if any(not g['ignore'] for g in annotations[r['id']])
                    and all(f"{root}/{k}/{r['file_name']}" in archive_names for k in ('original_images', 'solid_color_gray_images'))]
        for i, ref in enumerate(sampling.sample(sorted(eligible, key=lambda r: r['id']), 64), 1):
            for arm, folder in (('original', 'original_images'), ('gray', 'solid_color_gray_images')):
                name = f'{arm}_{ref["file_name"]}'
                data = archive.read(f"{root}/{folder}/{ref['file_name']}")
                w, h = write_image(output, name, data)
                assert (w, h) == (ref['width'], ref['height'])
                rows.append({'id': f'cs_{ref["id"]}_{arm}', 'base_id': ref['id'], 'file': name, 'width': w, 'height': h,
                             'split': 'test', 'condition': arm, 'infer': True, 'gt': annotations[ref['id']],
                             'sha256': hashlib.sha256(data).hexdigest()})
            if i % 16 == 0:
                print(f'ContextShift paired images {i}/64', flush=True)
    write_manifest(dest, rows, dataset='ContextShift solid gray paired 64', seed=549,
                   source='https://huggingface.co/datasets/contextshift/manipulation')


class AnnotationUnpickler(pickle.Unpickler):
    """The release stores scalar dicts wrapped in NumPy arrays. Permit those types only."""

    def find_class(self, module, name):
        if module == 'numpy' and name in ('dtype', 'ndarray'):
            return getattr(np, name)
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name in ('_reconstruct', 'scalar'):
            return getattr(np._core.multiarray, name)
        raise pickle.UnpicklingError(f'Unexpected annotation type: {module}.{name}')


def read_ooc_annot(content):
    if len(content) > 32768:
        raise ValueError('Unexpectedly large annotation record')
    stream = io.BytesIO(content)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError('Unexpected annotation NPY version')
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != () or not dtype.hasobject:
        raise ValueError('Expected scalar object annotation')
    payload = AnnotationUnpickler(stream).load().item()
    if not isinstance(payload, dict) or not isinstance(payload.get('ooc_annotation'), dict):
        return None
    return payload


def coco_ooc(coco_archive, output):
    with ZipFile(coco_archive) as archive:
        raw = json.loads(archive.read('annotations/instances_val2014.json'))
    categories = {a['id']: a['name'] for a in raw['categories']}
    gold = {r['id']: r for r in raw['annotations']}
    image_dir = output / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, counts, bases = [], defaultdict(int), set()
    with RemoteZip(OOC_URL) as source, ZipFile(source) as archive:
        names = [p for p in archive.infolist() if p.filename.endswith('.npy')]
        names.sort(key=lambda r: r.header_offset)
        for member in names[:4000]:
            frame = read_ooc_annot(archive.read(member))
            if not frame:
                continue
            new = frame['ooc_annotation']
            focal = gold.get(new['coco_ann_id'])
            if focal is None or focal['image_id'] != new['image_id'] or frame['image_id'] in bases:
                continue
            label = categories[focal['category_id']]
            if label not in OBJECTS or counts[label] == 8 or new['bbox'][2] <= 0 or new['bbox'][3] <= 0:
                continue
            filename = Path(member.filename).stem + '.jpg'
            data = archive.read(f'coco_ooc_dataset/images/{filename}')
            w, h = write_image(image_dir, filename, data)
            scene = []
            for gt_id in frame['original_ann_ids']:
                known = gold.get(gt_id)
                if known and known['image_id'] == frame['image_id'] and categories[known['category_id']] in OBJECTS:
                    scene.append(gt_coco(categories[known['category_id']], known['bbox'], known['iscrowd']))
            insertion = gt_coco(label, new['bbox'])
            rows.append({'id': Path(filename).stem, 'file': filename, 'width': w, 'height': h, 'split': 'test',
                         'infer': True, 'gt': [*scene, insertion], 'focal': insertion,
                         'sha256': hashlib.sha256(data).hexdigest()})
            bases.add(frame['image_id'])
            counts[label] += 1
            if len(rows) % 16 == 0:
                print('COCO-OOC sampled', len(rows), dict(counts), flush=True)
            if len(rows) == 64:
                break
    if not rows:
        raise ValueError('No annotation matched released COCO IDs')
    write_manifest(output, rows, dataset='COCO-OOC distinct-source insertion sample', per_class=dict(counts),
                   source='https://zenodo.org/records/10913707')


def evaluate_external(dataset, cache, output):
    from experiment import full_cache, save_json
    from metrics import error_flips, flip_stats

    scenes = json.loads((dataset / 'manifest.json').read_text())['images']
    frozen = full_cache(scenes, cache)
    candidates = {s['id']: suppression([[*d, i] for i, d in enumerate(frozen[s['id']])]) for s in scenes}
    if 'condition' in scenes[0]:
        arms = {key: [r for r in scenes if r['condition'] == key] for key in ('original', 'gray')}
        reference = [{'id': str(r['base_id']), 'gt': r['gt']} for r in arms['original']]
        paired = {key: {str(r['base_id']): candidates[r['id']] for r in rows} for key, rows in arms.items()}
        changes = flip_stats(error_flips(reference, paired, OBJECTS))
        # Detector candidates are regenerated across pixel conditions and lack a shared identity.
        del changes['added_fp'], changes['removed_fp']
        result = {'n_pairs': len(reference), 'mAP_and_recall': {key: evaluate(rows, candidates, OBJECTS) for key, rows in arms.items()},
                  'paired_errors_at_0.5': changes}
    else:
        scores = defaultdict(list)
        for scene in scenes:
            focus = scene['focal']
            best = max((d[2] for d in candidates[scene['id']] if d[0] == focus['label']
                        and box_iou_one(d[1], [focus['box']])[0] >= 0.5), default=0.0)
            scores[focus['label']].append(best)
        result = {'n_images': len(scenes), 'object_detection': evaluate(scenes, candidates, OBJECTS),
                  'focal_recall_at_0.5': {k: {'n': len(v), 'recall': sum(x >= .50 for x in v) / len(v)} for k, v in scores.items()}}
    save_json(output, result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    parser = cli.add_subparsers(dest='mode', required=True)
    for mode, positional in [('contextshift', ('original', 'edited', 'output')), ('ooc', ('coco', 'output')),
                             ('eval', ('dataset', 'cache', 'output'))]:
        cmd = parser.add_parser(mode)
        for key in positional:
            cmd.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.mode == 'contextshift':
        contextshift(args.original, args.edited, args.output)
    elif args.mode == 'ooc':
        coco_ooc(args.coco, args.output)
    else:
        evaluate_external(args.dataset, args.cache, args.output)


if __name__ == '__main__':
    main()

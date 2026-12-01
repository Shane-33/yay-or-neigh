"""Rebuild and verify the benchmark images used in this project.

The repository does not include benchmark images (their licenses do not allow
re-publishing them). Every manifest stores the SHA-256 of each image it uses, so
the exact files can be recovered from the official downloads by content, whatever
the archive layout or file names:

  python fetch_data.py download uiuc              # fetches the official archive, then extracts
  python fetch_data.py extract vcoco ~/Downloads/val2014.zip ~/Downloads/train2014.zip
  python fetch_data.py extract hico ~/Downloads/hico-parquet/      # folder of test-*.parquet shards
  python fetch_data.py verify                     # checks every dataset that is present
  python fetch_data.py sources                    # prints where each dataset comes from

A source can be a .zip, a .tar / .tar.gz, a folder of images, a .parquet shard or a
folder of shards. Only files whose SHA-256 is listed in the manifest are written.
"""

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png', '.bmp')
HICO_SOURCE = ('Hugging Face mirror https://huggingface.co/datasets/maelic/HICO-DET-coco-format '
               '(the four test-*-of-00004.parquet shards)')
DATASETS = {
    'uiuc': {'dir': ROOT / 'data/uiuc', 'source': 'https://vision.cs.uiuc.edu/phrasal/',
             'urls': ['https://vision.cs.uiuc.edu/phrasal/UIUC_PhrasalRecognitionDataset.zip']},
    'voc2007-trainval': {'dir': ROOT / 'data/voc2007-trainval',
                         'source': 'https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/',
                         'urls': ['http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar']},
    'voc2007-test': {'dir': ROOT / 'data/voc2007-test',
                     'source': 'https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/',
                     'urls': ['http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar']},
    'hico': {'dir': ROOT / 'data/hico', 'source': HICO_SOURCE},
    'hico-pilot': {'dir': ROOT.parent / 'hico_misbinding/data', 'source': HICO_SOURCE},
    'vcoco': {'dir': ROOT / 'data/vcoco',
              'source': 'COCO 2014 images (train2014.zip and val2014.zip from https://cocodataset.org/#download)'},
    'unrel': {'dir': ROOT / 'data/unrel', 'source': 'https://www.di.ens.fr/willow/research/unrel/'},
    'coco_ooc': {'dir': ROOT / 'data/coco_ooc', 'source': 'https://zenodo.org/records/10913707'},
    'contextshift': {'dir': ROOT / 'data/contextshift',
                     'source': 'https://huggingface.co/datasets/contextshift/manipulation'},
    'ocd': {'dir': ROOT / 'data/ocd', 'source': 'https://github.com/kreimanlab/WhenPigsFlyContext'},
}


def wanted(name):
    """Map SHA-256 -> file name for every image the dataset's manifest lists."""
    manifest = json.loads((DATASETS[name]['dir'] / 'manifest.json').read_text())
    table = {}
    for row in manifest['images']:
        file = row.get('file') or row.get('filename')
        digest = row.get('sha256') or row.get('image_sha256')
        table[digest] = file
    return table


def members(source):
    """Yield (name, bytes) for every image inside a zip, tar, folder or parquet source."""
    source = Path(source).expanduser()
    if source.is_dir():
        shards = sorted(source.glob('*.parquet'))
        if shards:
            for shard in shards:
                yield from members(shard)
            return
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                yield path.name, path.read_bytes()
    elif source.suffix == '.parquet':
        from pyarrow.parquet import ParquetFile
        shard = ParquetFile(source)
        for group in range(shard.num_row_groups):
            table = shard.read_row_group(group, ['file_name', 'image'])
            for file, image in zip(table['file_name'].to_pylist(), table['image'].to_pylist(), strict=True):
                yield file, image['bytes']
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                if not info.is_dir() and Path(info.filename).suffix.lower() in IMAGE_SUFFIXES:
                    yield Path(info.filename).name, archive.read(info)
    elif tarfile.is_tarfile(source):
        with tarfile.open(source) as archive:
            for info in archive:
                if info.isfile() and Path(info.name).suffix.lower() in IMAGE_SUFFIXES:
                    yield Path(info.name).name, archive.extractfile(info).read()
    else:
        raise ValueError(f'Cannot read {source}: expected a zip, tar, parquet or folder')


def extract(name, sources):
    table = wanted(name)
    images = DATASETS[name]['dir'] / 'images'
    images.mkdir(parents=True, exist_ok=True)
    present = {d for d, f in table.items() if (images / f).is_file()
               and hashlib.sha256((images / f).read_bytes()).hexdigest() == d}
    for source in sources:
        for _, content in members(source):
            digest = hashlib.sha256(content).hexdigest()
            if digest in table and digest not in present:
                (images / table[digest]).write_bytes(content)
                present.add(digest)
            if len(present) == len(table):
                break
    missing = len(table) - len(present)
    print(f'{name}: {len(present)}/{len(table)} images in place' + (f', {missing} still missing' if missing else ''))
    return missing == 0


def download(name):
    urls = DATASETS[name].get('urls')
    if not urls:
        print(f'{name}: download it by hand from {DATASETS[name]["source"]}, then run '
              f'"python fetch_data.py extract {name} <downloaded file or folder>"')
        return False
    folder = ROOT / 'downloads'
    folder.mkdir(exist_ok=True)
    paths = []
    for url in urls:
        path = folder / url.rsplit('/', 1)[-1]
        if not path.exists():
            print(f'downloading {url}', flush=True)
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return extract(name, paths)


def verify(names):
    complete = True
    for name in names:
        if not (DATASETS[name]['dir'] / 'manifest.json').exists():
            continue
        table = wanted(name)
        images = DATASETS[name]['dir'] / 'images'
        ok = sum((images / f).is_file() and hashlib.sha256((images / f).read_bytes()).hexdigest() == d
                 for d, f in table.items())
        complete &= ok == len(table)
        print(f'{name}: {ok}/{len(table)} images verified')
    return complete


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest='mode', required=True)
    sub.add_parser('sources')
    get = sub.add_parser('download')
    get.add_argument('names', nargs='+', choices=sorted(DATASETS))
    take = sub.add_parser('extract')
    take.add_argument('name', choices=sorted(DATASETS))
    take.add_argument('sources', nargs='+', type=Path)
    check = sub.add_parser('verify')
    check.add_argument('names', nargs='*', choices=sorted(DATASETS))
    args = cli.parse_args()
    if args.mode == 'sources':
        for name, spec in DATASETS.items():
            print(f'{name:18s} {spec["source"]}')
    elif args.mode == 'download':
        sys.exit(0 if all([download(n) for n in args.names]) else 1)
    elif args.mode == 'extract':
        sys.exit(0 if extract(args.name, args.sources) else 1)
    else:
        sys.exit(0 if verify(args.names or list(DATASETS)) else 1)


if __name__ == '__main__':
    main()

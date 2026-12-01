"""Check UIUC/VOC image overlap using exact hashes and conservative thumbnail matches."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from infer import open_benchmark_image


def signatures(dataset):
    manifest = json.loads((dataset / 'manifest.json').read_text())['images']
    images, ratios, signatures_ = [], [], []
    for row in manifest:
        im, _ = open_benchmark_image(dataset / 'images' / row['file'])
        ratios.append(im.width / im.height)
        thumb = np.array(im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.uint8)
        images.append(thumb)
        grey = np.asarray(im.convert('L').resize((17, 16), Image.Resampling.LANCZOS), dtype=np.uint8)
        signatures_.append(np.packbits((grey[:, 1:] > grey[:, :-1]).ravel()))
    return manifest, np.array(images), np.asarray(ratios), np.array(signatures_)


def audit(first, second):
    fa, ai, ar, ah = first
    fb, bi, br, bh = second
    byte_hashes = {}
    for row in fa:
        byte_hashes.setdefault(row['sha256'], []).append(row['id'])
    matches = []
    for j in range(0, len(fb), 64):
        distances = np.bitwise_count(np.bitwise_xor(bh[j:j+64, None, :], ah[None, :, :])).sum(2)
        for ix, iy in zip(*np.where(distances <= 12), strict=True):
            right = j + ix
            aspect = abs(np.log(br[right] / ar[iy]))
            error = np.abs(bi[right].astype(float) - ai[iy]).mean() / 255
            if aspect <= 0.04 and error <= 0.035:
                matches.append({'uiuc_id': fa[iy]['id'], 'other_id': fb[right]['id'], 'hamming': int(distances[ix, iy]),
                                'normalized_mean_rgb_difference': float(error), 'log_aspect_ratio_difference': float(aspect)})
    exact = [{'other_id': row['id'], 'uiuc_ids': byte_hashes[row['sha256']]} for row in fb if row['sha256'] in byte_hashes]
    return {'uiuc_images': len(fa), 'other_images': len(fb), 'exact_matches': exact,
            'conservative_near_duplicate_matches': matches}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('uiuc', 'voc_trainval', 'voc_test', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    first = signatures(args.uiuc)
    audit_result = {'algorithm': 'SHA-256 and 256-bit dHash, then aspect ratio and thumbnail RGB difference checks',
                    'VOC2007_trainval': audit(first, signatures(args.voc_trainval)),
                    'VOC2007_test': audit(first, signatures(args.voc_test))}
    args.output.write_text(json.dumps(audit_result, indent=2) + '\n')
    print({k: [len(v['exact_matches']), len(v['conservative_near_duplicate_matches'])]
           for k, v in audit_result.items() if isinstance(v, dict)})


if __name__ == '__main__':
    main()

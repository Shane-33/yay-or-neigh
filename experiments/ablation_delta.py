"""Ablation: does the gate need the context-reliance feature Delta = s_full - s_local?

The CCA gate sees three local features per probed candidate: s_local, Delta and a
"has probe" flag. This refits the decoders with Delta set to zero (and, as a check,
with s_local set to zero instead) and compares the gates on the CCA test subset,
the only images where those features are non-zero.
"""

import argparse
import copy
import json
from pathlib import Path

from decode import fit_layout, normalized_cooccurrence
from experiment import OBJECT_CORE, by_method, decode_objects, design, fit_decoders, full_cache
from metrics import evaluate, read_cache

GATES = ('B4_scene', 'B6_B7_always', 'RQ4_gate_without_CCA', 'RQ4_gate_with_CCA', 'RQ4_gate_with_mean_CCA')


def zero_column(designs, column):
    out = copy.deepcopy(designs)
    for bundle in out.values():
        bundle['local_x'][:, column] = 0
        bundle['local_mean_x'][:, column] = 0
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for attr in ('dataset', 'cache', 'output'):
        cli.add_argument(attr, type=Path)
    args = cli.parse_args()
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    eligible = [r for r in manifest['images'] if r['infer']]
    test, fit, val = [[r for r in eligible if r['split'] == s] for s in ('test', 'fit', 'val')]
    geometry = [r for r in manifest['images'] if r['split'] in ('train', 'fit')]
    raw = full_cache(eligible, args.cache / 'r50.jsonl')
    phrase = full_cache(eligible, args.cache / 'phrase-mps.jsonl')
    cca = read_cache(args.cache / 'cca.jsonl')
    designs = design(eligible, raw, phrase, fit_layout(geometry), normalized_cooccurrence(geometry), cca)
    probed = [r for r in test if cca.get(r['id'])]
    result = {'n_test_images': len(test), 'n_cca_test_images': len(probed), 'variants': {}}
    for name, variant in (('full_features', designs), ('no_delta', zero_column(designs, 1)),
                          ('no_local_score', zero_column(designs, 0))):
        models = fit_decoders(fit, val, variant)
        pred = by_method({r['id']: decode_objects(r, variant[r['id']], models) for r in test})
        result['variants'][name] = {
            'cca_test_subset': {m: evaluate(probed, pred[m], OBJECT_CORE)['mAP50'] for m in GATES},
            'full_test': {m: evaluate(test, pred[m], OBJECT_CORE)['mAP50'] for m in GATES}}
        print(name, {m: round(100 * v, 2) for m, v in result['variants'][name]['cca_test_subset'].items()}, flush=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

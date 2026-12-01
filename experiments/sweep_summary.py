"""Collect every UIUC analysis folder into one detector-strength table.

Reads results/uiuc/<name>_analysis/{metrics.json, context_flips.json} and writes
detector_sweep.json and detector_sweep.md next to them. Detectors are ordered by their
published COCO box AP (model cards). The figure is drawn by make_figures.py (Figure 2).
"""

import argparse
import json
from pathlib import Path

# Published COCO val2017 box AP from the model cards (torchvision, Ultralytics, D-FINE).
COCO_AP = {'mobile': 22.8, 'r50': 37.0, 'r50-native': 37.0, 'yolo11n': 39.5, 'yolo11s': 47.0, 'yolo11m': 51.5,
           'yolo11l': 53.4, 'yolo11x': 54.7, 'rtdetr-l': 53.0, 'rtdetr-x': 54.8, 'dfine-x': 55.8}
LABELS = {'mobile': 'Faster R-CNN MobileNetV3 (400px)', 'r50': 'Faster R-CNN R50 (400px)',
          'r50-native': 'Faster R-CNN R50 (800px)', 'yolo11n': 'YOLO11n', 'yolo11s': 'YOLO11s',
          'yolo11m': 'YOLO11m', 'yolo11l': 'YOLO11l', 'yolo11x': 'YOLO11x', 'rtdetr-l': 'RT-DETR-L',
          'rtdetr-x': 'RT-DETR-X', 'dfine-x': 'D-FINE-X'}
METHODS = ('B0_calibrated', 'B4_scene', 'B5_npmi', 'B6_B7_always', 'RQ4_gate_without_CCA', 'RQ4_candidate_oracle')


def collect(root):
    rows = []
    for folder in sorted(root.glob('*_analysis')):
        name = folder.name[:-len('_analysis')]
        metrics, flips = folder / 'metrics.json', folder / 'context_flips.json'
        if not metrics.exists() or name not in COCO_AP:
            continue
        m = json.loads(metrics.read_text())['object_three_classes']
        row = {'detector': name, 'label': LABELS[name], 'coco_ap': COCO_AP[name],
               **{k: 100 * m[k]['mAP50'] for k in METHODS}}
        row['B0_raw'] = 100 * m['B0_nms']['mAP50']
        row['delta_relation_vs_B0'] = row['B6_B7_always'] - row['B0_calibrated']
        row['delta_gate_vs_B0'] = row['RQ4_gate_without_CCA'] - row['B0_calibrated']
        row['delta_cooccurrence_vs_B0'] = row['B5_npmi'] - row['B0_calibrated']
        if flips.exists():
            c = json.loads(flips.read_text())['comparisons']
            for key, short in (('B0_calibrated_to_B6_B7_always', 'ncb_B0_to_B6'),
                               ('B4_scene_to_B6_B7_always', 'ncb_B4_to_B6'),
                               ('B6_B7_always_to_RQ4_gate_without_CCA', 'ncb_B6_to_gate')):
                o = c[key]['overall']
                row[short] = o['net_context_benefit']
                row[short + '_ci'] = o['ncb_95ci']
            ap = json.loads(flips.read_text()).get('ap_change_with_95ci', {})
            for key, short in (('B0_calibrated_to_B6_B7_always', 'delta_relation_vs_B0'),
                               ('B0_calibrated_to_RQ4_gate_without_CCA', 'delta_gate_vs_B0'),
                               ('B0_calibrated_to_B5_npmi', 'delta_cooccurrence_vs_B0')):
                if key in ap:
                    row[short + '_ci'] = ap[key]['ci95']
        rows.append(row)
    return sorted(rows, key=lambda r: (r['coco_ap'], r['detector']))


def markdown(rows):
    head = ('| Detector | COCO AP | B0 | B5 co-occur. | B6 relation | Gate | Oracle | B6−B0 [95% CI] | Gate−B0 [95% CI] | '
            'Net benefit B0→B6 [95% CI] | Net benefit B4→B6 [95% CI] |')
    lines = [head, '|' + '---|' * 11]
    def delta(r, key):
        if key + '_ci' not in r:
            return f"{r[key]:+.2f}"
        lo, hi = r[key + '_ci']
        return f"{r[key]:+.2f} [{lo:+.2f}, {hi:+.2f}]"

    for r in rows:
        def ncb(key):
            if key not in r:
                return '—'
            lo, hi = r[key + '_ci']
            return f"{r[key]:+d} [{lo:+.0f}, {hi:+.0f}]"
        lines.append(f"| {r['label']} | {r['coco_ap']:.1f} | {r['B0_calibrated']:.2f} | {r['B5_npmi']:.2f} | "
                     f"{r['B6_B7_always']:.2f} | {r['RQ4_gate_without_CCA']:.2f} | {r['RQ4_candidate_oracle']:.2f} | "
                     f"{delta(r, 'delta_relation_vs_B0')} | {delta(r, 'delta_gate_vs_B0')} | {ncb('ncb_B0_to_B6')} | "
                     f"{ncb('ncb_B4_to_B6')} |")
    return '\n'.join(lines) + '\n'


def chart(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    ink, muted = '#191919', '#666666'
    series = [('delta_relation_vs_B0', 'Relation rescoring, always on (B6)', '#257de0', 'o'),
              ('delta_gate_vs_B0', 'Learned gate (RQ4)', '#f47230', 's')]
    for key, name, color, marker in series:
        xs = [r['coco_ap'] for r in rows]
        ys = [r[key] for r in rows]
        offset = -0.35 if marker == 'o' else 0.35
        errs = [[r[key] - r[key + '_ci'][0] for r in rows], [r[key + '_ci'][1] - r[key] for r in rows]] \
            if all(key + '_ci' in r for r in rows) else None
        if errs:
            ax.errorbar([x + offset for x in xs], ys, yerr=errs, fmt='none', ecolor=color, elinewidth=1.2,
                        capsize=0, alpha=0.55, zorder=2)
        ax.scatter([x + offset for x in xs], ys, s=46, color=color, marker=marker, edgecolors='white',
                   linewidths=1.5, zorder=3, label=name)
    ax.set_xticks([r['coco_ap'] for r in rows])
    ax.set_xticklabels([f"{r['label'].replace('Faster R-CNN ', 'FRCNN ')}  {r['coco_ap']:.1f}" for r in rows],
                       rotation=40, ha='right', fontsize=7)
    ax.axhline(0, color='#bbbbbb', linewidth=1, zorder=1)
    ax.set_xlabel('Detector (published COCO box AP)', color=ink, fontsize=9)
    ax.set_ylabel('AP@0.5 change vs. calibrated B0 (points, 95% CI)', color=ink, fontsize=9)
    ax.grid(axis='y', color='#eeeeee', linewidth=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=muted, labelsize=7.5)
    ax.legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('results/uiuc'))
    args = parser.parse_args()
    rows = collect(args.root)
    (args.root / 'detector_sweep.json').write_text(json.dumps(rows, indent=2) + '\n')
    (args.root / 'detector_sweep.md').write_text(markdown(rows))
    print(markdown(rows))


if __name__ == '__main__':
    main()

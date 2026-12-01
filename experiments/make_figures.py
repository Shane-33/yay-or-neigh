"""Paper figures for Yay or Neigh? Writes vector PDF + 300 dpi PNG to ../figures/.

Style (journal figure conventions):
  - no titles, captions or numeric annotations inside the figures; captions live in RESULTS.md
  - one sans-serif font, 9 pt everywhere, bold lowercase panel letters
  - Morandi colors with one fixed meaning in every figure:
      clay   relation context applied always on (B6)
      slate  learned gate (RQ4)
      sage   the horse / bicycle (partner) box, and the local-check score
      warm grays  references and baselines
    Color pairs are also told apart by marker shape or fill, so nothing relies on hue alone.
  - thin marks, no top/right spines, zero lines and thresholds as faint rules

Usage (from experiments/):  python make_figures.py results ../figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

CLAY, SLATE, SAGE = '#C08C72', '#5E7A93', '#A3B18F'
INK, MUTED, RULE = '#3B3835', '#7A746E', '#DDD7D0'
DARK_WARM, LIGHT_WARM = '#7D766F', '#CFC8BF'

DETECTOR_NAMES = {
    'mobile': 'Faster R-CNN MobileNetV3, 400 px', 'r50': 'Faster R-CNN R50, 400 px',
    'r50-native': 'Faster R-CNN R50, 800 px', 'yolo11n': 'YOLO11n', 'yolo11s': 'YOLO11s', 'yolo11m': 'YOLO11m',
    'rtdetr-l': 'RT-DETR-L', 'yolo11x': 'YOLO11x', 'dfine-x': 'D-FINE-X'}


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Arial', 'Helvetica', 'Inter', 'Liberation Sans') if f in names), 'DejaVu Sans')
    plt.rcParams.update({
        'font.family': family, 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7,
        'ytick.major.width': 0.7, 'xtick.major.size': 2.5, 'ytick.major.size': 0, 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 1.2,
        'legend.handletextpad': 0.4, 'legend.columnspacing': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04, 'axes.labelpad': 4})


def letters(fig, axes, tags):
    """Bold panel letters on one row above every panel (and its legend), at each panel's left edge."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()) for ax in axes]
    top = max(b.y1 for b in boxes)
    for box, tag in zip(boxes, tags):
        fig.text(box.x0, top + 0.015, tag, fontsize=11, fontweight='bold', ha='left', va='bottom')


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png')
    plt.close(fig)


def load(path):
    return json.loads(Path(path).read_text())


def forest(ax, labels, series):
    """series: list of (values, lows, highs, color, marker, filled, legend label)."""
    y = np.arange(len(labels))[::-1]
    offsets = np.linspace(-0.17, 0.17, len(series)) if len(series) > 1 else [0]
    ax.axvline(0, color=RULE, linewidth=0.9, zorder=0)
    for (values, lows, highs, color, marker, filled, name), dy in zip(series, offsets[::-1]):
        yy = y + dy
        ax.hlines(yy, lows, highs, color=color, linewidth=1.3, zorder=2)
        ax.scatter(values, yy, s=30, marker=marker, color=color if filled else 'white',
                   edgecolors=color, linewidths=1.3, zorder=3, label=name)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.spines['left'].set_visible(False)


def fig1_phrase_detection(results, out):
    sources = [('G-DINO\n400 px', 'phrase_box_check_gdino.json'),
               ('G-DINO\n800 px', 'phrase_box_check_gdino_native.json'),
               ('OWLv2', 'phrase_box_check_owlv2.json')]
    kinds = [('union', 'Phrase box', DARK_WARM), ('person', 'Person box', LIGHT_WARM),
             ('partner', 'Horse / bicycle box', SAGE)]
    composed = load(results / 'uiuc/r50_analysis/metrics.json')['phrases']['B3_objects_then_relation']
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'width_ratios': [1.1, 1], 'wspace': 0.75})
    width = 0.26
    for k, (key, name, color) in enumerate(kinds):
        values = [100 * load(results / 'uiuc' / f)['ap50']['top_token_score'][key]['mean'] for _, f in sources]
        a.bar(np.arange(len(sources)) + (k - 1) * width, values, width * 0.9, color=color, label=name, zorder=2)
    a.axhline(100 * composed['mAP50'], color=CLAY, linewidth=1.4, linestyle=(0, (4, 2)), zorder=1,
              label='Objects, then pairing')
    a.set_xticks(np.arange(len(sources)))
    a.set_xticklabels([s for s, _ in sources])
    a.tick_params(axis='x', length=0)
    a.set_ylabel('Phrase AP@0.5 (%)')
    a.set_ylim(0, 80)
    a.set_yticks([0, 20, 40, 60, 80])
    a.tick_params(axis='y', length=2.5)
    a.legend(loc='lower left', ncol=2, bbox_to_anchor=(-0.02, 1.02))

    metrics = {'gdino': load(results / 'uiuc/r50_analysis/metrics.json')['phrases']['DINO_outer_token'],
               'gdino800': load(results / 'uiuc/r50-native_phrase-native_analysis/metrics.json')['phrases'][
                   'DINO_outer_token'],
               'owl': load(results / 'uiuc/r50_owlv2_analysis/metrics.json')['phrases']['DINO_outer_token']}
    rows = [('G-DINO, 400 px', metrics['gdino']), ('G-DINO, 800 px', metrics['gdino800']),
            ('OWLv2', metrics['owl']), ('Objects, then pairing', composed)]
    y = np.arange(len(rows))[::-1]
    horse = [100 * r['per_class']['person_riding_horse']['ap'] for _, r in rows]
    bike = [100 * r['per_class']['person_riding_bicycle']['ap'] for _, r in rows]
    b.hlines(y, bike, horse, color=RULE, linewidth=2.4, zorder=1)
    b.scatter(horse, y, s=34, color=INK, zorder=3, label='Riding a horse')
    b.scatter(bike, y, s=34, color='white', edgecolors=INK, linewidths=1.2, zorder=3, label='Riding a bicycle')
    b.set_yticks(y)
    b.set_yticklabels([r for r, _ in rows])
    b.set_xlim(0, 100)
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlabel('Phrase AP@0.5 (%)')
    b.spines['left'].set_visible(False)
    b.legend(loc='lower left', ncol=2, bbox_to_anchor=(-0.02, 1.02))
    letters(fig, (a, b), 'ab')
    save(fig, out, 'fig1_phrase_detection')


def fig2_detector_sweep(results, out):
    rows = load(results / 'uiuc/detector_sweep.json')
    names = [DETECTOR_NAMES[r['detector']] for r in rows]
    flips = {r['detector']: load(results / f"uiuc/{r['detector']}_analysis/context_flips.json") for r in rows}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={'wspace': 0.1})
    forest(a, names, [
        ([r['delta_relation_vs_B0'] for r in rows], [r['delta_relation_vs_B0_ci'][0] for r in rows],
         [r['delta_relation_vs_B0_ci'][1] for r in rows], CLAY, 'o', True, 'Relation context, always on'),
        ([r['delta_gate_vs_B0'] for r in rows], [r['delta_gate_vs_B0_ci'][0] for r in rows],
         [r['delta_gate_vs_B0_ci'][1] for r in rows], SLATE, 's', True, 'Learned gate')])
    a.set_xlabel('Object AP@0.5 change vs. no context (points)')
    a.legend(loc='lower left', ncol=2, bbox_to_anchor=(-0.02, 1.0))

    def ncb(det, key):
        o = flips[det]['comparisons'][key]['overall']
        return o['net_context_benefit'], o['ncb_95ci'][0], o['ncb_95ci'][1]

    series = []
    for key, color, marker, name in (('B0_calibrated_to_B6_B7_always', CLAY, 'o', 'Relation context, always on'),
                                     ('B0_calibrated_to_RQ4_gate_without_CCA', SLATE, 's', 'Learned gate')):
        values = [ncb(r['detector'], key) for r in rows]
        series.append(([v[0] for v in values], [v[1] for v in values], [v[2] for v in values], color, marker, True,
                       name))
    forest(b, names, series)
    b.tick_params(axis='y', labelleft=False)
    b.set_xlabel('Detections helped − hurt at score 0.5')
    letters(fig, (a, b), 'ab')
    save(fig, out, 'fig2_detector_sweep')


def fig3_context_flips(results, out):
    flips = load(results / 'uiuc/r50_analysis/context_flips.json')['comparisons']
    groups = [[('class', 'person', 'Person'), ('class', 'horse', 'Horse'), ('class', 'bicycle', 'Bicycle')],
              [('size', 'small', 'Small object'), ('size', 'medium', 'Medium object'),
               ('size', 'large', 'Large object')],
              [('crowding', 'crowded', 'Crowded image'), ('crowding', 'uncrowded', 'Uncrowded image')],
              [('congruence', 'riding_positive', 'Riding pair'), ('congruence', 'next_to_hard_negative', 'Next-to pair'),
               ('congruence', 'other', 'Neither')]]
    y, labels, keys, rules, pos = [], [], [], [], 0.0
    for group in groups:
        for axis, key, name in group:
            y.append(-pos)
            labels.append(name)
            keys.append((axis, key))
            pos += 1
        rules.append(-(pos - 0.5 + 0.35))
        pos += 0.7
    y = np.array(y)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.axvline(0, color=RULE, linewidth=0.9, zorder=0)
    for r in rules[:-1]:
        ax.axhline(r, color=RULE, linewidth=0.5, zorder=0)
    for comp, filled, dy, name in (('B0_calibrated_to_B6_B7_always', True, 0.15, 'Scene + relation context vs. none'),
                                   ('B4_scene_to_B6_B7_always', False, -0.15, 'Relation message alone')):
        table = flips[comp]['by_stratum']
        vals = [table[a][k] for a, k in keys]
        ax.hlines(y + dy, [r['ncb_95ci'][0] for r in vals], [r['ncb_95ci'][1] for r in vals], color=CLAY,
                  linewidth=1.3, zorder=2)
        ax.scatter([r['net_context_benefit'] for r in vals], y + dy, s=30, color=CLAY if filled else 'white',
                   edgecolors=CLAY, linewidths=1.3, zorder=3, label=name)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(y.min() - 0.6, 0.6)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Detections helped − hurt at score 0.5')
    ax.legend(loc='lower left', ncol=1, bbox_to_anchor=(-0.02, 1.0))
    save(fig, out, 'fig3_context_flips')


def fig4_near_threshold(results, out):
    rows = [p for line in (results / 'uiuc/cca_threshold.jsonl').read_text().splitlines()
            for p in json.loads(line)['pred'] if p['split'] == 'test']
    fig = plt.figure(figsize=(7.2, 2.55))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.75, 1.35], wspace=0.12)

    def scatter(ax, key):
        have = [r for r in rows if key in r]
        x = np.array([r['s_full'] for r in have])
        yv = np.array([r[key] for r in have])
        down = (x >= .5) & (yv < .5)
        up = (x < .5) & (yv >= .5)
        stay = ~(down | up)
        ax.plot([0, 1], [0, 1], color=RULE, linewidth=0.9, zorder=0)
        ax.axhline(.5, color=RULE, linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
        ax.axvline(.5, color=RULE, linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
        ax.scatter(x[stay], yv[stay], s=14, color=LIGHT_WARM, edgecolors=DARK_WARM, linewidths=0.4, zorder=2)
        ax.scatter(x[down], yv[down], s=28, marker='v', color=INK, zorder=3, label='Fell below 0.5')
        ax.scatter(x[up], yv[up], s=28, marker='^', color='white', edgecolors=INK, linewidths=1.0, zorder=3,
                   label='Rose above 0.5')
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect('equal')
        ax.set_xticks([0, .5, 1])
        ax.set_yticks([0, .5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.tick_params(axis='y', length=2.5)
        ax.set_xlabel('Score, original')

    a = fig.add_subplot(grid[0])
    scatter(a, 's_partner_lama')
    a.set_ylabel('Score, edited')
    a.legend(loc='lower left', ncol=2, bbox_to_anchor=(-0.05, 1.02), columnspacing=0.8)
    b = fig.add_subplot(grid[1])
    scatter(b, 's_local_blur')
    b.tick_params(axis='y', labelleft=False)

    c = fig.add_subplot(grid[3])
    edits = [('s_local_blur', 'Blurred surround'), ('s_local_mean', 'Gray surround'),
             ('s_partner_mean', 'Partner, gray'), ('s_partner_lama', 'Partner, LaMa'),
             ('s_background_lama', 'Background, LaMa')]
    rng = np.random.default_rng(543)
    yy = np.arange(len(edits))[::-1]
    c.axvline(0, color=RULE, linewidth=0.9, zorder=0)
    for yi, (key, _) in zip(yy, edits):
        change = 100 * np.array([r[key] - r['s_full'] for r in rows if key in r])
        jitter = rng.uniform(-0.22, 0.22, len(change))
        c.scatter(change, yi + jitter, s=8, color=LIGHT_WARM, edgecolors='none', zorder=2)
        c.vlines(np.median(change), yi - 0.32, yi + 0.32, color=INK, linewidth=2.0, zorder=3)
    c.set_yticks(yy)
    c.set_yticklabels([n for _, n in edits])
    c.spines['left'].set_visible(False)
    c.set_xlim(-60, 60)
    c.set_xticks([-50, 0, 50])
    c.set_xlabel('Score change (points)')
    letters(fig, (a, b, c), 'abc')
    save(fig, out, 'fig4_near_threshold_ablation')


def fig5_misbinding_and_verification(results, out):
    runs = load(results / 'hico/metrics.json')['runs']
    gate = load(results / 'hico/gate_metrics.json')['totals']

    def find(threshold, budget=False, evidence='verb_probability'):
        return next(r['totals'] for r in runs if r['threshold'] == threshold and r['fixed_label_budget'] == budget
                    and r['evidence'] == evidence)

    protocols = [('Threshold 0.25', find(.25)), ('Threshold 0.50', find(.5)), ('Threshold 0.75', find(.75)),
                 ('0.50, triplet score', find(.5, evidence='pvic_score')),
                 ('0.50, fixed output count', find(.5, budget=True)),
                 ('0.50, with gate', {'correct': gate['correct_gated'], 'wrong': gate['wrong_gated']})]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.85})
    y = np.arange(len(protocols))[::-1]
    dfp = [t['wrong']['fp'] - t['correct']['fp'] for _, t in protocols]
    dfn = [t['wrong']['fn'] - t['correct']['fn'] for _, t in protocols]
    a.axvline(0, color=RULE, linewidth=0.9, zorder=0)
    a.hlines(y + .15, 0, dfp, color=DARK_WARM, linewidth=1.4, zorder=1)
    a.hlines(y - .15, 0, dfn, color=DARK_WARM, linewidth=1.4, zorder=1)
    a.scatter(dfp, y + .15, s=30, color=DARK_WARM, zorder=3, label='Unmatched predictions')
    a.scatter(dfn, y - .15, s=30, color='white', edgecolors=DARK_WARM, linewidths=1.2, zorder=3,
              label='Missed objects')
    a.set_yticks(y)
    a.set_yticklabels([p for p, _ in protocols])
    a.set_ylim(-0.6, len(protocols) - 0.4)
    a.spines['left'].set_visible(False)
    a.set_xlim(-4, 11)
    a.set_xlabel('Wrong minus correct pairing (count)')
    a.legend(loc='lower left', ncol=1, bbox_to_anchor=(-0.02, 1.0))

    pv = load(results / 'uiuc/r50_analysis/propose_verify_v2.json')
    curve = pv['test_curve_mAP50_not_used_for_choice']
    base = 100 * pv['test']['frozen_candidates']['mAP50']
    b.axhline(base, color=INK, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=0, label='No added boxes')
    for key, color, ls, marker, name in (('phrase', DARK_WARM, '-', 'o', 'Phrase score'),
                                         ('local', SAGE, '-', 's', 'Local check score'),
                                         ('geomean', SLATE, (0, (3, 1.5)), 'D', 'Geometric mean')):
        pts = sorted((float(t), 100 * v) for t, v in curve[key].items() if float(t) <= 1.0)
        xs, ys = zip(*pts)
        b.plot(xs, ys, color=color, linestyle=ls, linewidth=1.4, marker=marker, markersize=3.5, markevery=4,
               label=name)
    b.set_xlim(0, 1)
    b.set_xticks([0, .25, .5, .75, 1])
    b.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
    b.tick_params(axis='y', length=2.5)
    b.set_xlabel('Local check threshold')
    b.set_ylabel('Object AP@0.5 (%)')
    b.legend(loc='lower left', ncol=2, bbox_to_anchor=(-0.02, 1.0))
    letters(fig, (a, b), 'ab')
    save(fig, out, 'fig5_misbinding_and_verification')


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('results', type=Path, nargs='?', default=Path('results'))
    cli.add_argument('output', type=Path, nargs='?', default=Path('../figures'))
    args = cli.parse_args()
    style()
    for make in (fig1_phrase_detection, fig2_detector_sweep, fig3_context_flips, fig4_near_threshold,
                 fig5_misbinding_and_verification):
        make(args.results, args.output)
        print(f'wrote {make.__name__}')


if __name__ == '__main__':
    main()

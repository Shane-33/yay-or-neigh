"""Fit and apply the frozen-candidate relation and context baselines."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from data import OBJECTS, PHRASES
from metrics import box_iou_one, suppression


def probability_logit(values):
    return logit(np.clip(values, 1e-4, 1 - 1e-4))


def extent(box):
    box = np.array(box)
    return np.tile(np.maximum(1.0, box[2:] - box[:2]), 2)


def union(a, b):
    return np.r_[np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])]


def fit_layout(scenes):
    stats = {}
    for phrase in PHRASES:
        partner = phrase.split('_')[-1]
        examples = {v: [] for v in ('riding', 'nextto')}
        for scene in scenes:
            gts = [a for a in scene['gt'] if not a['ignore']]
            pairs = [(np.array(h['box']), np.array(o['box'])) for h in gts if h['label'] == 'person'
                     for o in gts if o['label'] == partner]
            if not pairs:
                continue
            unions = np.array([union(a, b) for a, b in pairs])
            for relation, matched in examples.items():
                gold = [a['box'] for a in gts if a['label'] == f'person_{relation}_{partner}']
                for box in gold:
                    scores = box_iou_one(box, unions)
                    j = int(np.argmax(scores))
                    if scores[j] >= 0.4:
                        matched.append(layout_vector(*pairs[j], np.array(box)))
        if not examples['riding'] or not examples['nextto']:
            raise ValueError(f'No labeled geometry for {phrase}')
        stats[phrase] = {k: (np.median(xs, axis=0), np.maximum(np.std(xs, axis=0), 0.09))
                         for k, xs in examples.items()}
    return stats


def layout_vector(person, partner, frame):
    corner = np.tile(frame[:2], 2)
    scale = extent(frame)
    return np.r_[(person - corner) / scale, (partner - corner) / scale]


def composition(objects, layout):
    people = [row for row in objects if row[0] == 'person'][:6]
    predictions = []
    for phrase in PHRASES:
        partner = phrase.split('_')[-1]
        others = [row for row in objects if row[0] == partner][:6]
        mean, scale = layout[phrase]['riding']
        negative, negative_scale = layout[phrase]['nextto']
        for h in people:
            for o in others:
                pair_box = union(h[1], o[1])
                geometry = layout_vector(np.array(h[1]), np.array(o[1]), pair_box)
                pos = np.mean(((geometry - mean) / scale) ** 2)
                neg = np.mean(((geometry - negative) / negative_scale) ** 2)
                confidence = np.sqrt(h[2] * o[2]) * np.exp(-0.25 * pos) * expit(neg - pos)
                predictions.append([phrase, pair_box.tolist(), float(confidence), [h[3], o[3]]])
    return suppression(predictions, max_per_class=15, minimum=0.001)


def inferred_boxes(phrase_rows, layout, image):
    predictions = []
    for name, values in index_by_phrase(phrase_rows).items():
        offsets = layout[name]['riding'][0].reshape(2, 4)
        for phrase in values[:8]:
            box = np.array(phrase[1])
            parts = offsets * extent(box) + np.tile(box[:2], 2)
            parts = np.clip(parts, 0, np.array([image['width'], image['height']] * 2))
            for label, prediction in zip(('person', name.split('_')[-1]), parts, strict=True):
                if np.all(prediction[2:] > prediction[:2]):
                    predictions.append([label, prediction.tolist(), phrase[2], len(predictions)])
    return suppression(predictions)


def index_by_phrase(rows):
    return {p: [row for row in rows if row[0] == p] for p in PHRASES}


def normalized_cooccurrence(scenes):
    flags = np.array([[any(a['label'] == name and not a['ignore'] for a in r['gt']) for name in OBJECTS]
                      for r in scenes], dtype=float)
    marginal = (flags.sum(axis=0) + 1) / (len(flags) + 2)
    joint = (flags.T @ flags + 1) / (len(flags) + 2)
    result = np.log(joint / (marginal[:, None] * marginal[None, :])) / -np.log(joint)
    np.fill_diagonal(result, 0)
    return result


def candidate_targets(rows, gt):
    grouped = {label: np.array([ann['box'] for ann in gt if ann['label'] == label and not ann['ignore']])
               for label in (*OBJECTS, *PHRASES)}
    difficult = {label: np.array([ann['box'] for ann in gt if ann['label'] == label and ann['ignore']])
                 for label in (*OBJECTS, *PHRASES)}
    ys = []
    for label, box, *_ in rows:
        positive = box_iou_one(box, grouped[label]).max(initial=0.0)
        ignored = box_iou_one(box, difficult[label]).max(initial=0.0)
        ys.append(-1 if ignored >= 0.5 and ignored > positive else int(positive >= 0.5))
    return ys


def features(scene, raw, direct, layout, prior, cca=None):
    candidates = suppression([[*r, i] for i, r in enumerate(raw)])
    pairs = composition(candidates, layout)
    reference = inferred_boxes(direct, layout, scene)
    scene_scores = np.array([max((r[2] for r in candidates if r[0] == name), default=0) for name in OBJECTS])
    x, gates, local, mean_local = [], [], [], []
    for label, box, score, idx in candidates:
        lid = OBJECTS.index(label)
        comp = [r for r in reference if r[0] == label]
        geom = box_iou_one(box, [r[1] for r in comp])
        message = float(np.max(geom ** 2 * np.array([r[2] for r in comp]), initial=0))
        agreement = float(geom.max(initial=0))
        relative_area = (box[2] - box[0]) * (box[3] - box[1]) / (scene['width'] * scene['height'])
        known = (cca or {}).get(idx)
        hit = np.array([float(k == lid) for k in range(len(OBJECTS))])
        relation_class = float(label in ('person', 'horse', 'bicycle'))
        cooccur = float(np.dot(prior[lid], scene_scores) / max(1, np.count_nonzero(scene_scores > 0.1)))
        x.append([probability_logit(score), *hit, *scene_scores, cooccur, message, message * relation_class])
        gates.append([score, agreement, message, np.log1p(100 * relative_area),
                      np.count_nonzero(scene_scores > .3) / len(OBJECTS), relation_class])
        local.append([0, 0, 0] if known is None else [known['s_local_blur'], known['s_full'] - known['s_local_blur'], 1])
        mean_local.append([0, 0, 0] if known is None else [known['s_local_mean'], known['s_full'] - known['s_local_mean'], 1])
    phrase_x = []
    for name, box, score, *_ in direct:
        related = [r for r in pairs if r[0] == name]
        msg = box_iou_one(box, [r[1] for r in related])
        msg = float(np.max(msg ** 2 * np.array([r[2] for r in related]), initial=0))
        phrase_x.append([probability_logit(score), float(name == PHRASES[0]), msg])
    return {'objects': candidates, 'pairs': pairs, 'phrase_implied': reference,
            'x': np.array(x).reshape(-1, 20), 'gate_x': np.array(gates).reshape(-1, 6),
            'local_x': np.array(local).reshape(-1, 3), 'local_mean_x': np.array(mean_local).reshape(-1, 3), 'direct': direct,
            'phrase_x': np.array(phrase_x).reshape(-1, 3)}


def swap_phrase_source(scene, bundle, layout):
    inferred = inferred_boxes(bundle['pairs'], layout, scene)
    x, gate = bundle['x'].copy(), bundle['gate_x'].copy()
    for i, (label, bbox, *_) in enumerate(bundle['objects']):
        candidates = [r for r in inferred if r[0] == label]
        overlap = box_iou_one(bbox, [r[1] for r in candidates])
        message = float(np.max(overlap ** 2 * np.array([r[2] for r in candidates]), initial=0))
        x[i, 18] = message
        gate[i, 1:3] = [overlap.max(initial=0), message]
    return {**bundle, 'x': x, 'gate_x': gate}


def fit_linear(raw, target):
    target = np.array(target)
    raw = raw[target >= 0]
    target = target[target >= 0]
    if len(set(target.tolist())) < 2:
        raise ValueError('A score fit requires positive and negative examples')
    mean, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), 0.02)
    data = np.c_[np.ones(len(raw)), (raw - mean) / scale]

    def loss(w):
        prediction = data @ w
        penalty = np.r_[0, w[1:]]
        error = np.mean(np.logaddexp(0, prediction) - prediction * target) + 0.002 * (penalty @ penalty)
        diff = data.T @ (expit(prediction) - target) / len(raw) + 0.004 * penalty
        return error, diff

    fit = minimize(loss, np.zeros(data.shape[1]), jac=True, method='L-BFGS-B')
    if not fit.success:
        raise RuntimeError(f'Score calibration failed: {fit.message}')
    parameters = {'mean': mean, 'scale': scale, 'w': fit.x}
    return parameters


def linear(parameters, data):
    return parameters['w'][0] + (data - parameters['mean']) / parameters['scale'] @ parameters['w'][1:]


def with_scores(rows, scores):
    return [[*r[:2], float(s), *r[3:]] for r, s in zip(rows, scores, strict=True)]

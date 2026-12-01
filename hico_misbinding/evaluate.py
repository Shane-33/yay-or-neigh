"""Compare matched PViC evidence with an identical one-endpoint misassignment."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from prepare import iou


ARMS = ("none", "correct", "wrong")
THRESHOLDS = (0.25, 0.50, 0.75)
PRIMARY_THRESHOLD = 0.50
STRENGTH = 2.0
MATCH_IOU = 0.50
MIN_SOURCE_SCORE = 0.02


def possibly_same_instance(box, source):
    # IoU alone treats a small box inside a full box as a distinct instance.
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (source[2] - source[0]) * (source[3] - source[1])
    overlap = max(0, min(box[2], source[2]) - max(box[0], source[0])) * max(0, min(box[3], source[3]) - max(box[1], source[1]))
    return iou(box, source) >= 0.30 or overlap / min(area_a, area_b) >= 0.80


def pick_intervention(scene, record, no_interaction):
    candidates = {d["id"]: d for d in record["candidates"]}
    targets = scene["objects"]
    matches = {i: sorted(((iou(d["box"], gt["box"]), gid) for gid, gt in enumerate(targets)
                          if gt["label"] == d["label"] and iou(d["box"], gt["box"]) >= MATCH_IOU), reverse=True)
               for i, d in candidates.items()}
    annotated = {tuple(r) for r in scene["relations"]}
    recorded = {(h, o, verb): score for h, o, verb, score, _ in record["pvic_relations"]}
    for human, obj, verb, score, verb_prob in sorted(record["pvic_relations"], key=lambda r: (-r[3], r[:3])):
        if verb == no_interaction or score < MIN_SOURCE_SCORE or not matches[human] or not matches[obj]:
            continue
        gold_h, gold_o = matches[human][0][1], matches[obj][0][1]
        if (gold_h, gold_o, verb) not in annotated:
            continue
        replacement_options = []
        for end, truth in ((0, gold_h), (1, gold_o)):
            original = candidates[(human, obj)[end]]
            for alternate, detection in candidates.items():
                if (alternate in (human, obj) or detection["label"] != original["label"]
                        or not detection["pvic_region"] or detection["score"] < 0.05
                        or possibly_same_instance(detection["box"], targets[truth]["box"])):
                    continue
                wrong_h, wrong_o = (alternate, obj) if end == 0 else (human, alternate)
                overlaps = [(h, o) for _, h in matches[wrong_h] for _, o in matches[wrong_o]]
                if any((h, o, verb) in annotated for h, o in overlaps):
                    continue
                prior = recorded.get((wrong_h, wrong_o, verb), 0.0)
                rank = (prior, -abs(detection["score"] - original["score"]), detection["score"], -alternate, -end)
                replacement_options.append((rank, wrong_h, wrong_o, end, overlaps, alternate))
        if replacement_options:
            rank, wrong_h, wrong_o, end, overlaps, alternate = max(replacement_options)
            label = ("explicit_no_interaction" if any((h, o, no_interaction) in annotated for h, o in overlaps)
                     else "unlisted_for_annotated_instances" if overlaps else "unmatched_endpoint")
            return {"correct": [human, obj], "wrong": [wrong_h, wrong_o], "source_gt": [gold_h, gold_o],
                    "verb_id": verb, "pvic_score": score, "verb_probability": verb_prob,
                    "swap_end": "actor" if end == 0 else "object", "wrong_evidence": label,
                    "alternate_original_pvic_score": rank[0], "alternate_candidate_id": alternate,
                    "correct_pair_gt_ious": [matches[human][0][0], matches[obj][0][0]]}
    return None


def boosted(score, message):
    if not message:
        return score
    # Algebraic form of sigmoid(logit(score) + strength * message).
    return score / (score + (1.0 - score) * math.exp(-STRENGTH * message))


def rank_scores(candidates, intervention, arm, evidence):
    recipients = set(intervention[arm]) if intervention and arm != "none" else set()
    message = intervention[evidence] if recipients else 0.0
    return {d["id"]: boosted(d["score"], message) if d["id"] in recipients else d["score"] for d in candidates}


def match_predictions(candidates, truth):
    by_gt, by_pred = defaultdict(list), defaultdict(list)
    for index, gt in enumerate(truth):
        by_gt[gt["label"]].append((index, gt))
    for box in candidates:
        by_pred[box["label"]].append(box)
    result = {"tp": [], "fp": [], "fn": []}
    for label, reference in by_gt.items():
        proposals = by_pred[label]
        matched_rows, matched_cols = set(), set()
        if proposals:
            overlaps = np.array([[iou(d["box"], gt["box"]) for _, gt in reference] for d in proposals])
            weights = np.where(overlaps >= MATCH_IOU, overlaps + max(len(reference), len(proposals)) + 1, 0)
            rows, cols = linear_sum_assignment(weights, maximize=True)
            for row, col in zip(rows, cols, strict=True):
                if weights[row, col] > 0:
                    matched_rows.add(row)
                    matched_cols.add(col)
                    result["tp"].append([proposals[row]["id"], reference[col][0]])
        result["fp"].extend(d["id"] for k, d in enumerate(proposals) if k not in matched_rows)
        result["fn"].extend(gid for k, (gid, _) in enumerate(reference) if k not in matched_cols)
    return result


def compare(scene, record, intervention, evidence, threshold, fixed_budget=False):
    ground_truth = scene["objects"]
    annotated_classes = {gt["label"] for gt in ground_truth}
    candidates = [d for d in record["candidates"] if d["label"] in annotated_classes]
    budget = Counter(d["label"] for d in candidates if d["score"] >= threshold)
    outcomes = {}
    for arm in ARMS:
        scores = rank_scores(candidates, intervention, arm, evidence)
        if fixed_budget:
            by_label = defaultdict(list)
            for d in sorted(candidates, key=lambda d: (-scores[d["id"]], d["id"])):
                by_label[d["label"]].append(d)
            selected = [d for label, pool in by_label.items() for d in pool[:budget[label]]]
        else:
            selected = [d for d in candidates if scores[d["id"]] >= threshold]
        outcomes[arm] = match_predictions(selected, ground_truth)
        outcomes[arm]["selected"] = sorted(d["id"] for d in selected)
    return outcomes


def aggregate(outcomes):
    return {arm: {k: sum(len(scene[arm][k]) for scene in outcomes) for k in ("tp", "fp", "fn")} for arm in ARMS}


def paired_changes(outcomes, other):
    return {key: {"new": sum(len(set(row["wrong"][key]) - set(row[other][key])) for row in outcomes),
                  "removed": sum(len(set(row[other][key]) - set(row["wrong"][key])) for row in outcomes)}
            for key in ("fp", "fn")}


def bootstrap_ci(outcomes, other, key):
    diffs = np.array([len(row["wrong"][key]) - len(row[other][key]) for row in outcomes])
    rng = np.random.default_rng(543)
    means = rng.choice(diffs, size=(2000, len(diffs)), replace=True).mean(axis=1) * 100
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def validate_cache(manifest, rows):
    if len(rows) != len(manifest["images"]) or {r["image_id"] for r in rows} != {r["image_id"] for r in manifest["images"]}:
        raise ValueError("Expected exactly one inference record for every manifest scene")
    for row in rows:
        candidates = {d["id"]: d for d in row["candidates"]}
        assert len(candidates) == len(row["candidates"])
        for h, o, _, score, prob in row["pvic_relations"]:
            assert h != o and candidates[h]["label"] == 0 and 0 <= score <= prob <= 1
            assert candidates[h]["pvic_region"] and candidates[o]["pvic_region"]


def write_evaluation(output, manifest, scenes, records, interventions):
    rows = []
    for threshold in THRESHOLDS:
        for fixed in ((False, True) if threshold == PRIMARY_THRESHOLD else (False,)):
            for evidence in (("verb_probability", "pvic_score") if threshold == PRIMARY_THRESHOLD and not fixed else ("verb_probability",)):
                outcomes = [compare(scene, records[image_id], interventions[image_id], evidence, threshold, fixed)
                            for image_id, scene in scenes.items()]
                totals = aggregate(outcomes)
                rows.append({"threshold": threshold, "fixed_label_budget": fixed, "evidence": evidence, "totals": totals,
                             "wrong_vs_none": paired_changes(outcomes, "none"),
                             "wrong_vs_correct": paired_changes(outcomes, "correct")})
    primary = [(image_id, compare(scene, records[image_id], interventions[image_id], "verb_probability", PRIMARY_THRESHOLD))
               for image_id, scene in scenes.items()]
    names = manifest["object_labels"]
    with (output / "interventions.jsonl").open("w") as stream:
        for image_id, outcomes in primary:
            stream.write(json.dumps({"image_id": image_id, "intervention": interventions[image_id], "outcomes": outcomes},
                                    allow_nan=False, separators=(",", ":")) + "\n")
    with (output / "changed_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "comparison", "error_type", "change", "instance_id", "object_class", "bbox_xyxy"])
        for image_id, outcome in primary:
            candidates = {d["id"]: d for d in records[image_id]["candidates"]}
            for reference in ("none", "correct"):
                for kind, instances in (("fp", candidates), ("fn", scenes[image_id]["objects"])):
                    wrong, control = (set(outcome[arm][kind]) for arm in ("wrong", reference))
                    for change, changed in (("new", wrong - control), ("removed", control - wrong)):
                        for k in sorted(changed):
                            instance = instances[k]
                            writer.writerow([image_id, f"wrong_vs_{reference}", kind, change, k,
                                             names[instance["label"]], json.dumps(instance["box"])])
    selected = [v for v in interventions.values() if v]
    outcome_rows = [row for _, row in primary]
    metrics = {"n_images": len(scenes), "n_annotated_objects": sum(len(s["objects"]) for s in scenes.values()),
               "n_interventions": len(selected), "images_by_group": dict(Counter(s["group"] for s in scenes.values())),
               "interventions_by_group": dict(Counter(scenes[k]["group"] for k, v in interventions.items() if v)),
               "swapped_endpoint": dict(Counter(x["swap_end"] for x in selected)),
               "wrong_evidence": dict(Counter(x["wrong_evidence"] for x in selected)),
               "median_pvic_score": median(x["pvic_score"] for x in selected) if selected else None,
               "median_verb_probability": median(x["verb_probability"] for x in selected) if selected else None,
               "primary_threshold": PRIMARY_THRESHOLD, "logit_weight": STRENGTH,
               "bootstrap_95ci_net_errors_per_100_images": {reference: {k: bootstrap_ci(outcome_rows, reference, k) for k in ("fp", "fn")}
                                                           for reference in ("none", "correct")},
               "runs": rows}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path, help="Directory containing the frozen inference cache")
    args = cli.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    metadata = json.loads((args.output / "inference_meta.json").read_text())
    if hashlib.sha256(raw).hexdigest() != metadata["manifest_sha256"]:
        raise ValueError("Manifest and inference cache have different hashes")
    rows = [json.loads(line) for line in (args.output / "inference.jsonl").read_text().splitlines()]
    validate_cache(manifest, rows)
    scenes = {s["image_id"]: s for s in manifest["images"]}
    records = {r["image_id"]: r for r in rows}
    no_interaction = manifest["verb_labels"].index("no_interaction")
    interventions = {image_id: pick_intervention(scene, records[image_id], no_interaction) for image_id, scene in scenes.items()}
    write_evaluation(args.output, manifest, scenes, records, interventions)


if __name__ == "__main__":
    main()

from dataclasses import dataclass
import numpy as np
from config import (
    CLASSES,
    OBJECT_CLASSES,
    PHRASE_CLASSES,
    IOU_THRESHOLD,
)
from dataset import PhrasalDataset

# Detection data structure
@dataclass(frozen=True)
class Detection:
    image_id: str
    category: str
    bbox: tuple
    score: float

# Intersection over Union
def compute_iou(box1, box2):
    box1 = np.asarray(
        box1, dtype=np.float64
    )

    box2 = np.asarray(
        box2, dtype=np.float64
    )

    # Intersection coordinates
    xmin = max(box1[0], box2[0])
    ymin = max(box1[1], box2[1])
    xmax = min(box1[2], box2[2])
    ymax = min(box1[3], box2[3])

    # One-based inclusive VOC coordinates
    intersection_width = max(
        0.0, xmax - xmin + 1
    )

    intersection_height = max(
        0.0, ymax - ymin + 1
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area1 = (
        max(0.0, box1[2] - box1[0] + 1)
        * max(0.0, box1[3] - box1[1] + 1)
    )

    area2 = (
        max(0.0, box2[2] - box2[0] + 1)
        * max(0.0, box2[3] - box2[1] + 1)
    )

    union = (
        area1 + area2 - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union

# IoU between one box and multiple boxes
def compute_ious(box, boxes):
    return np.array(
        [
            compute_iou(box, other_box)
            for other_box in boxes
        ],
        dtype=np.float64,
    )

# Average precision
def compute_ap(
    recall,
    precision,
    method="voc2007",
):
    recall = np.asarray(
        recall, dtype=np.float64
    )

    precision = np.asarray(
        precision, dtype=np.float64
    )

    if method == "voc2007":
        # VOC 2007:
        # Interpolated precision at 11 recall levels.

        ap = 0.0

        for threshold in np.linspace(
            0.0, 1.0, 11
        ):
            valid = recall >= threshold

            if np.any(valid):
                p = np.max(
                    precision[valid]
                )

            else:
                p = 0.0

            ap += p / 11.0

        return float(ap)

    elif method == "voc2010":
        # All-point interpolated AP
        mrec = np.concatenate(
            ([0.0], recall, [1.0])
        )

        mpre = np.concatenate(
            ([0.0], precision, [0.0])
        )

        # Construct precision envelope
        for i in range(
            len(mpre) - 2,
            -1,
            -1,
        ):
            mpre[i] = max(
                mpre[i],
                mpre[i + 1],
            )

        # Find recall changes
        indices = np.where(
            mrec[1:] != mrec[:-1]
        )[0]

        ap = np.sum(
            (
                mrec[indices + 1]
                - mrec[indices]
            )
            * mpre[indices + 1]
        )

        return float(ap)

    else:
        raise ValueError(f"Unknown AP method: {method}")
    
# Evaluate one category
def evaluate_category(
    dataset,
    detections,
    category,
    split="test",
    image_ids=None,
    iou_threshold=IOU_THRESHOLD,
    ap_method="voc2007",
    clip_groundtruth=False,
):
    if category not in CLASSES:
        raise ValueError(f"Unknown category: {category}")

    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1].")

    # Select evaluation images
    split_ids = set(
        dataset.get_image_ids(split)
    )

    if image_ids is None:
        image_ids = list(
            dataset.get_category_labels(
                category,
                split,
            )
        )

    else:
        image_ids = list(image_ids)

    if not set(image_ids).issubset(split_ids):
        raise ValueError("Evaluation images outside requested split.")

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate evaluation image IDs.")

    evaluation_ids = set(image_ids)

    # Collect ground truth
    groundtruth = {}
    num_groundtruth = 0

    for image_id in image_ids:
        boxes = dataset.get_boxes(
            image_id,
            categories=category,
            clip=clip_groundtruth,
            include_difficult=True,
        )

        coordinates = np.array(
            [box.bbox for box in boxes],
            dtype=np.float64,
        ).reshape(-1, 4)

        difficult = np.array(
            [box.difficult for box in boxes],
            dtype=bool,
        )

        matched = np.zeros(
            len(boxes),
            dtype=bool,
        )

        groundtruth[image_id] = {
            "boxes": coordinates,
            "difficult": difficult,
            "matched": matched,
        }

        num_groundtruth += int(
            np.sum(~difficult)
        )

    # Select predictions
    predictions = [
        detection
        for detection in detections
        if (
            detection.category == category
            and detection.image_id in evaluation_ids
        )
    ]

    for detection in predictions:
        box = np.asarray(
            detection.bbox,
            dtype=np.float64,
        )

        if (
            box.shape != (4,)
            or not np.all(np.isfinite(box))
            or box[2] < box[0]
            or box[3] < box[1]
        ):
            raise ValueError(f"Invalid detection box: {detection}")

        if not np.isfinite(detection.score):
            raise ValueError(f"Invalid detection score: {detection}")

    # Sort from highest to lowest confidence
    predictions.sort(
        key=lambda detection: detection.score,
        reverse=True,
    )

    num_predictions = len(predictions)

    tp = np.zeros(
        num_predictions,
        dtype=np.float64,
    )

    fp = np.zeros(
        num_predictions,
        dtype=np.float64,
    )

    ignored = np.zeros(
        num_predictions,
        dtype=bool,
    )

    best_ious = np.zeros(
        num_predictions,
        dtype=np.float64,
    )

    # Match predictions to ground truth
    for i, prediction in enumerate(predictions):
        record = groundtruth[
            prediction.image_id
        ]

        gt_boxes = record["boxes"]

        # No ground-truth instance in this image
        if len(gt_boxes) == 0:
            fp[i] = 1.0
            continue

        # Find the highest-overlap instance
        ious = compute_ious(
            prediction.bbox,
            gt_boxes,
        )

        best_index = int(
            np.argmax(ious)
        )

        best_iou = ious[best_index]

        best_ious[i] = best_iou

        if best_iou < iou_threshold:
            # Insufficient localization overlap
            fp[i] = 1.0

        elif record["difficult"][best_index]:
            # VOC difficult-instance convention.
            ignored[i] = True

        elif not record["matched"][best_index]:
            # First correct detection of this object
            tp[i] = 1.0

            record["matched"][best_index] = True

        else:
            # Duplicate detection
            fp[i] = 1.0

    # Precision and recall
    valid = ~ignored

    cumulative_tp = np.cumsum(
        tp[valid]
    )

    cumulative_fp = np.cumsum(
        fp[valid]
    )

    if num_groundtruth > 0:
        recall = (
            cumulative_tp
            / num_groundtruth
        )

    else:
        recall = np.zeros_like(
            cumulative_tp
        )

    precision = (
        cumulative_tp
        / np.maximum(
            cumulative_tp + cumulative_fp,
            np.finfo(np.float64).eps,
        )
    )

    # Average precision
    if num_groundtruth > 0:
        ap = compute_ap(
            recall,
            precision,
            method=ap_method,
        )

    else:
        # AP is undefined if there are no positives
        ap = float("nan")

    total_tp = int(np.sum(tp))
    total_fp = int(np.sum(fp))

    total_fn = (
        num_groundtruth - total_tp
    )

    return {
        "category": category,
        "split": split,
        "num_images": len(image_ids),
        "num_groundtruth": num_groundtruth,
        "num_predictions": num_predictions,
        "num_ignored": int(np.sum(ignored)),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "scores": np.array(
            [
                prediction.score
                for prediction in predictions
            ],
            dtype=np.float64,
        )[valid],
        "best_ious": best_ious,
        "tp_flags": tp,
        "fp_flags": fp,
        "ignored_flags": ignored,
        "predictions": predictions,
    }

# Evaluate multiple categories

def evaluate_detections(
    dataset,
    detections,
    categories=None,
    split="test",
    image_ids=None,
    iou_threshold=IOU_THRESHOLD,
    ap_method="voc2007",
    clip_groundtruth=False,
):

    detections = list(detections)

    if categories is None:
        categories = CLASSES

    elif isinstance(categories, str):
        categories = [categories]

    categories = list(categories)

    if image_ids is not None:
        image_ids = list(image_ids)

    results = {}

    for category in categories:
        result = evaluate_category(
            dataset=dataset,
            detections=detections,
            category=category,
            split=split,
            image_ids=image_ids,
            iou_threshold=iou_threshold,
            ap_method=ap_method,
            clip_groundtruth=clip_groundtruth,
        )

        results[category] = result

    return results

# Mean average precision
def compute_map(
    results,
    categories=None,
):
    if categories is None:
        categories = list(results)

    values = [
        results[category]["ap"]
        for category in categories
        if (
            category in results
            and np.isfinite(
                results[category]["ap"]
            )
        )
    ]

    if not values:
        return float("nan")

    return float(np.mean(values))


# Print evaluation results
def print_results(results):
    print()
    print(
        f"{'Category':32s}"
        f"{'GT':>7s}"
        f"{'Pred':>7s}"
        f"{'TP':>7s}"
        f"{'FP':>7s}"
        f"{'FN':>7s}"
        f"{'AP':>10s}"
    )
    print()

    for category, result in results.items():
        print(
            f"{category:32s}"
            f"{result['num_groundtruth']:7d}"
            f"{result['num_predictions']:7d}"
            f"{result['tp']:7d}"
            f"{result['fp']:7d}"
            f"{result['fn']:7d}"
            f"{result['ap']:10.4f}"
        )

    print()

    print(
        f"Overall mAP: "
        f"{compute_map(results):.4f}"
    )

    print(
        f"Object mAP: "
        f"{compute_map(results, OBJECT_CLASSES):.4f}"
    )

    print(
        f"Phrase mAP: "
        f"{compute_map(results, PHRASE_CLASSES):.4f}"
    )

# Synthetic perfect predictions
def make_perfect_detections(
    dataset,
    split="test",
):
    '''
    It is ONLY for testing the evaluator.
    '''
    detections = []

    for image_id in dataset.get_image_ids(split):
        boxes = dataset.get_boxes(
            image_id,
            target_only=True,
            include_difficult=False,
            clip=False,
        )

        for box in boxes:
            detections.append(
                Detection(
                    image_id=image_id,
                    category=box.category,
                    bbox=tuple(box.bbox),
                    score=1.0,
                )
            )

    return detections


# Test IoU implementation
def test_iou():
    print("\nIOU TEST")
    box1 = (1, 1, 100, 100)
    identical = (1, 1, 100, 100)
    disjoint = (200, 200, 300, 300)
    partial = (51, 1, 150, 100)

    iou_identical = compute_iou(
        box1, identical
    )

    iou_disjoint = compute_iou(
        box1, disjoint
    )

    iou_partial = compute_iou(
        box1, partial
    )

    print(
        f"Identical boxes: "
        f"{iou_identical:.6f}"
    )

    print(
        f"Disjoint boxes:  "
        f"{iou_disjoint:.6f}"
    )

    print(
        f"Partial overlap: "
        f"{iou_partial:.6f}"
    )

    assert np.isclose(
        iou_identical, 1.0
    )

    assert np.isclose(
        iou_disjoint, 0.0
    )

    assert np.isclose(
        iou_partial, 1.0 / 3.0
    )

    print("IoU tests passed.")

# Test AP implementation
def test_ap():
    print("\nAVERAGE PRECISION TEST")

    recall = np.array(
        [0.5, 1.0]
    )

    precision = np.array(
        [1.0, 1.0]
    )

    ap07 = compute_ap(
        recall,
        precision,
        method="voc2007",
    )

    ap10 = compute_ap(
        recall,
        precision,
        method="voc2010",
    )

    print(f"Perfect VOC 2007 AP: {ap07:.6f}")
    print(f"Perfect VOC 2010 AP: {ap10:.6f}")

    assert np.isclose(ap07, 1.0)
    assert np.isclose(ap10, 1.0)

    # One false positive before two true positives
    recall = np.array(
        [0.0, 0.5, 1.0]
    )

    precision = np.array(
        [0.0, 0.5, 2.0 / 3.0]
    )

    imperfect_ap = compute_ap(
        recall,
        precision,
        method="voc2010",
    )

    print(
        f"Imperfect VOC 2010 AP: "
        f"{imperfect_ap:.6f}"
    )

    assert np.isclose(
        imperfect_ap,
        2.0 / 3.0,
    )

    print("AP tests passed.")


# Test actual dataset evaluation
def test_dataset_evaluation(dataset):
    print("\nPERFECT PREDICTION TEST")

    detections = make_perfect_detections(
        dataset,
        split="test",
    )

    print(
        f"Synthetic predictions: "
        f"{len(detections)}"
    )

    results = evaluate_detections(
        dataset=dataset,
        detections=detections,
        categories=CLASSES,
        split="test",
        ap_method="voc2007",
    )

    print_results(results)

    mean_ap = compute_map(results)

    if not np.isclose(mean_ap, 1.0):
        print(
            "\nWARNING: Perfect predictions did not "
            "produce mAP = 1."
        )
        print(
            "Inspect duplicate or identical "
            "ground-truth annotations."
        )

    else:
        print(
            "\nPerfect prediction test passed."
        )

    # Empty prediction test
    print("\nEMPTY PREDICTION TEST")

    result = evaluate_category(
        dataset=dataset,
        detections=[],
        category="person_riding_horse",
        split="test",
    )

    print(
        f"Ground truth: {result['num_groundtruth']}"
    )

    print(f"Predictions:  {result['num_predictions']}")
    print(f"TP:           {result['tp']}")
    print(f"FP:           {result['fp']}")
    print(f"FN:           {result['fn']}")
    print(f"AP:           {result['ap']:.6f}")

    assert result["tp"] == 0
    assert result["fp"] == 0

    assert (
        result["fn"]
        == result["num_groundtruth"]
    )

    assert np.isclose(
        result["ap"], 0.0
    )

    print("Empty prediction test passed.")

    # Duplicate prediction test 
    print("\nDUPLICATE PREDICTION TEST")

    category = "person_riding_horse"

    image_id = dataset.get_positive_ids(
        category,
        split="test",
    )[0]

    boxes = dataset.get_boxes(
        image_id,
        categories=category,
        include_difficult=False,
    )

    if not boxes:
        print("No eligible box for duplicate test.")
        return

    box = tuple(boxes[0].bbox)

    duplicate_predictions = [
        Detection(
            image_id=image_id,
            category=category,
            bbox=box,
            score=0.95,
        ),
        Detection(
            image_id=image_id,
            category=category,
            bbox=box,
            score=0.80,
        ),
    ]

    result = evaluate_category(
        dataset=dataset,
        detections=duplicate_predictions,
        category=category,
        split="test",
        image_ids=[image_id],
    )

    print(f"Image ID:    {image_id}")
    print(f"Predictions: {result['num_predictions']}")
    print(f"TP:          {result['tp']}")
    print(f"FP:          {result['fp']}")
    print(f"FN:          {result['fn']}")

    assert result["tp"] == 1
    assert result["fp"] == 1

    print("Duplicate prediction test passed.")


# Main
def main():
    print()
    print("DETECTION EVALUATION TEST")

    dataset = PhrasalDataset()
    test_iou()
    test_ap()
    test_dataset_evaluation(dataset)

    print("\n")
    print("EVALUATION TESTS COMPLETE")

if __name__ == "__main__":
    main()

from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from config import RESULTS_DIR
from dataset import PhrasalDataset
from evaluation import compute_iou
from dpm_inference import (
    DPMInference,
    DPMDetection,
)
from visualize import (
    draw_box,
    draw_groundtruth,
)

# Configuration
NMS_THRESHOLD = 0.5

TEST_IMAGE_ID = "3000_000061"

TEST_CATEGORIES = [
    "person",
    "horse",
    "person_riding_horse",
]

# modified: Non-maximum suppression for one category
def compute_dpm_overlap(
    selected_bbox,
    candidate_bbox,
):
    """
    Original DPM asymmetric overlap.
    Measures the fraction of the lower-scoring candidate box covered by the selected box.
    This reproduces the overlap calculation in the original MATLAB nms.m.
    """
    x1, y1, x2, y2 = map(
        float,
        selected_bbox,
    )

    cx1, cy1, cx2, cy2 = map(
        float,
        candidate_bbox,
    )

    # Inclusive bounding-box coordinates
    candidate_width = cx2 - cx1 + 1.0
    candidate_height = cy2 - cy1 + 1.0

    if (
        candidate_width <= 0
        or candidate_height <= 0
    ):
        return 0.0

    candidate_area = (
        candidate_width
        * candidate_height
    )

    # Intersection rectangle
    xx1 = max(x1, cx1)
    yy1 = max(y1, cy1)

    xx2 = min(x2, cx2)
    yy2 = min(y2, cy2)

    w = xx2 - xx1 + 1.0
    h = yy2 - yy1 + 1.0

    if w <= 0 or h <= 0:
        return 0.0

    intersection = w * h

    return intersection / candidate_area


def nms_single_category(
    detections,
    iou_threshold=0.5,
    method="iou",
):
    """
    Apply greedy NMS to one image and category.

    Parameters
    ----------
    detections:
        Sequence of detection objects.

    iou_threshold:
        Suppression threshold. The original
        parameter name is retained for compatibility.

        For method="dpm", this is an asymmetric
        overlap threshold rather than an IoU threshold.

    method:
        "dpm": original MATLAB DPM overlap.
        "iou": standard intersection over union.
    """

    if not 0 <= iou_threshold <= 1:
        raise ValueError("NMS threshold must be between 0 and 1.")

    if method not in {"dpm", "iou"}:
        raise ValueError(f"Unknown NMS method: {method}")

    detections = list(detections)

    if not detections:
        return []

    # NMS must operate within one image and category
    groups = {
        (d.image_id, d.category)
        for d in detections
    }

    if len(groups) != 1:
        raise ValueError("NMS requires one image and category.")

    # Match the original MATLAB sorting convention when using the DPM method.
    # MATLAB sorts scores in ascending order and selects the last remaining detection.
    # For equal scores, this prioritizes the later input detection under stable sorting.

    if method == "dpm":
        remaining = sorted(
            detections,
            key=lambda d: d.score,
        )

        remaining.reverse()

    else:
        # Preserve existing IoU sorting behavior
        remaining = sorted(
            detections,
            key=lambda d: d.score,
            reverse=True,
        )

    kept = []

    while remaining:
        best = remaining[0]
        kept.append(best)
        survivors = []

        for detection in remaining[1:]:
            if method == "dpm":
                overlap = compute_dpm_overlap(
                    best.bbox,
                    detection.bbox,
                )

            else:
                overlap = compute_iou(
                    best.bbox,
                    detection.bbox,
                )

            # Original MATLAB suppresses only when overlap is strictly above threshold.
            # Equal overlap is retained.
            if overlap <= iou_threshold:
                survivors.append(detection)

        remaining = survivors

    return kept

# Modified: NMS for multiple images and categories
def apply_nms(
    detections,
    iou_threshold=0.5,
    method="iou",
):
    """
    Apply NMS independently to each image/category.
    """

    if method not in {"dpm", "iou"}:
        raise ValueError(
            f"Unknown NMS method: {method}"
        )

    if not 0 <= iou_threshold <= 1:
        raise ValueError(
            "NMS threshold must be between 0 and 1."
        )

    groups = defaultdict(list)

    for detection in detections:
        key = (
            detection.image_id,
            detection.category,
        )

        groups[key].append(detection)

    kept = []

    for group in groups.values():
        selected = nms_single_category(
            group,
            iou_threshold=iou_threshold,
            method=method,
        )

        kept.extend(selected)

    kept.sort(
        key=lambda d: d.score,
        reverse=True,
    )

    return kept

# Synthetic detection helper
def make_detection(
    bbox,
    score,
    category="person",
    image_id="synthetic",
):
    return DPMDetection(
        image_id=image_id,
        category=category,
        bbox=tuple(bbox),
        score=float(score),
        component=1,
        level=10,
    )

# Synthetic tests
def test_nms():
    print("\nSYNTHETIC NMS TEST")
    detections = [
        # First person
        make_detection(
            [10, 10, 100, 100],
            0.95,
        ),

        # Duplicate of first person
        make_detection(
            [12, 12, 102, 102],
            0.80,
        ),

        # Another duplicate
        make_detection(
            [15, 15, 105, 105],
            0.70,
        ),

        # Second person, far away
        make_detection(
            [200, 200, 290, 290],
            0.85,
        ),
    ]

    kept = apply_nms(
        detections,
        iou_threshold=0.5,
    )

    print(
        f"Before NMS: {len(detections)}"
    )

    print(
        f"After NMS:  {len(kept)}"
    )

    assert len(kept) == 2

    assert np.isclose(
        kept[0].score,
        0.95,
    )

    assert np.isclose(
        kept[1].score,
        0.85,
    )

    print("Duplicate suppression test passed.")

    # Different categories must not suppress each other.
    detections = [
        make_detection(
            [10, 10, 100, 100],
            0.95,
            category="person",
        ),

        make_detection(
            [10, 10, 100, 100],
            0.80,
            category="person_riding_horse",
        ),
    ]

    kept = apply_nms(
        detections,
        iou_threshold=0.5,
    )

    assert len(kept) == 2

    print("Cross-category independence test passed.")

    # Different images must not suppress each other.
    detections = [
        make_detection(
            [10, 10, 100, 100],
            0.95,
            image_id="image_1",
        ),

        make_detection(
            [10, 10, 100, 100],
            0.80,
            image_id="image_2",
        ),
    ]

    kept = apply_nms(
        detections,
        iou_threshold=0.5,
    )

    assert len(kept) == 2

    print("Cross-image independence test passed.")

    # Empty input
    assert apply_nms([]) == []
    print("Empty-input test passed.")

# Run original pretrained DPM detectors
def generate_test_detections(
    dataset,
    image_id,
    categories,
):
    image = dataset.load_image(image_id)

    all_detections = []

    for category in categories:
        print(f"Running {category} detector...")

        detector = DPMInference(category)

        detections = detector.detect(
            image=image,
            image_id=image_id,
            threshold=None,
            max_detections=None,
            clip=True,
            verbose=False,
        )

        all_detections.extend(detections)

        print(f"Raw detections: {len(detections)}")

    return all_detections


# Print detection counts
def print_nms_summary(
    raw_detections,
    kept_detections,
    categories,
):

    print("\nNMS SUMMARY")

    print(
        f"{'Category':30s}"
        f"{'Before':>10s}"
        f"{'After':>10s}"
        f"{'Removed':>10s}"
    )

    print()

    for category in categories:
        before = sum(
            d.category == category
            for d in raw_detections
        )

        after = sum(
            d.category == category
            for d in kept_detections
        )

        removed = before - after

        print(
            f"{category:30s}"
            f"{before:10d}"
            f"{after:10d}"
            f"{removed:10d}"
        )

    print()

    print(
        f"{'TOTAL':30s}"
        f"{len(raw_detections):10d}"
        f"{len(kept_detections):10d}"
        f"{len(raw_detections) - len(kept_detections):10d}"
    )

# Print remaining detections and IoU
def print_detection_matches(
    dataset,
    image_id,
    detections,
    categories,
):

    print("\nDETECTIONS AFTER NMS")
    for category in categories:
        print(f"\n{category}")

        groundtruth = dataset.get_boxes(
            image_id,
            categories=[category],
        )

        selected = [
            d for d in detections
            if d.category == category
        ]

        print(f"Ground-truth boxes: {len(groundtruth)}")
        print(f"Predicted boxes: {len(selected)}")

        # Limit terminal output to five detections
        for i, detection in enumerate(
            selected[:5],
            start=1,
        ):
            overlaps = [
                compute_iou(
                    detection.bbox,
                    gt.bbox,
                )
                for gt in groundtruth
            ]

            best_iou = (
                max(overlaps)
                if overlaps
                else 0.0
            )

            bbox = tuple(
                round(v, 1)
                for v in detection.bbox
            )

            print(
                f"  {i}. "
                f"score={detection.score:.4f}, "
                f"IoU={best_iou:.3f}, "
                f"bbox={bbox}"
            )

        if len(selected) > 5:
            print(
                f"  ... {len(selected) - 5} "
                f"additional detections"
            )

# Draw predictions
def draw_predictions(
    ax,
    image,
    detections,
    title,
    show_labels=True,
    linewidth=2,
):
    ax.imshow(image)

    for detection in detections:
        draw_box(
            ax=ax,
            bbox=detection.bbox,
            category=detection.category,
            score=detection.score,
            linewidth=linewidth,
            show_label=show_labels,
        )

    ax.set_title(title)
    ax.axis("off")

# Visualize raw, NMS and ground truth
def visualize_nms_comparison(
    dataset,
    image_id,
    raw_detections,
    kept_detections,
):
    image = dataset.load_image(image_id)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(20, 6),
    )

    # Panel 1: raw predictions
    draw_predictions(
        ax=axes[0],
        image=image,
        detections=raw_detections,
        title=(
            f"Raw DPM predictions "
            f"(n={len(raw_detections)})"
        ),
        show_labels=False,
        linewidth=0.7,
    )

    # Panel 2: predictions after NMS
    draw_predictions(
        ax=axes[1],
        image=image,
        detections=kept_detections,
        title=(
            f"After NMS "
            f"(n={len(kept_detections)})"
        ),
        show_labels=True,
        linewidth=2,
    )

    # Panel 3: ground truth
    axes[2].imshow(image)

    draw_groundtruth(
        ax=axes[2],
        dataset=dataset,
        image_id=image_id,
        mode="all",
        clip=False,
        show_labels=True,
    )

    axes[2].set_title(
        "Ground truth"
    )

    axes[2].axis("off")

    fig.suptitle(
        f"Original pretrained DPM: {image_id}",
        fontsize=15,
    )

    fig.tight_layout()

    output_dir = (
        RESULTS_DIR / "visualizations"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{image_id}_dpm_nms_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    print(
        f"\nVisualization saved to:\n"
        f"{output_path}"
    )

    plt.show()

    plt.close(fig)

# Test actual DPM predictions
def test_real_nms():

    print("\nREAL IMAGE NMS TEST")
    dataset = PhrasalDataset()
    image_id = TEST_IMAGE_ID
    print(f"Image ID: {image_id}")
    print(f"NMS IoU threshold: {NMS_THRESHOLD}")

    raw_detections = generate_test_detections(
        dataset=dataset,
        image_id=image_id,
        categories=TEST_CATEGORIES,
    )

    kept_detections = apply_nms(
        raw_detections,
        iou_threshold=NMS_THRESHOLD,
    )

    print_nms_summary(
        raw_detections=raw_detections,
        kept_detections=kept_detections,
        categories=TEST_CATEGORIES,
    )

    print_detection_matches(
        dataset=dataset,
        image_id=image_id,
        detections=kept_detections,
        categories=TEST_CATEGORIES,
    )

    visualize_nms_comparison(
        dataset=dataset,
        image_id=image_id,
        raw_detections=raw_detections,
        kept_detections=kept_detections,
    )

    assert (
        len(kept_detections)
        <= len(raw_detections)
    )

# Main
def main():
    print()
    print("NON-MAXIMUM SUPPRESSION TEST")

    test_nms()
    test_real_nms()

    print("\n")
    print("ALL NMS TESTS PASSED")

if __name__ == "__main__":
    main()

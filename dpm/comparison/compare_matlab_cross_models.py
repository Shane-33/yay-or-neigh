import time
from pathlib import Path

import numpy as np

from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from dpm_inference import DPMInference

from nms import apply_nms

from detector import postprocess_detections


# ==================================================
# 1. Configuration
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

REFERENCE_FILE = (
    PROJECT_DIR
    / "results"
    / "matlab_reference"
    / "cross_model_validation.mat"
)

BBOX_TOLERANCE = 1e-6

SCORE_TOLERANCE = 1e-6

THRESHOLD_TOLERANCE = 1e-12


# ==================================================
# 2. MATLAB conversion helpers
# ==================================================

def matlab_string(value):
    """
    Convert a MATLAB cell containing a string
    into a Python string.
    """

    array = np.asarray(value)

    if array.dtype.kind in {"U", "S"}:

        return "".join(
            array.astype(str).ravel()
        ).strip()

    if array.size == 1:

        return matlab_string(
            array.item()
        )

    raise ValueError(
        f"Cannot convert MATLAB string: {value}"
    )


def normalize_matrix(matrix):
    """
    Normalize MATLAB detection matrices,
    including empty matrices, to shape (N, 6).
    """

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if matrix.size == 0:

        return np.empty(
            (0, 6),
            dtype=np.float64,
        )

    return matrix.reshape(-1, 6)


def detections_to_matrix(detections):

    return normalize_matrix([
        [
            *d.bbox,
            d.component,
            d.score,
        ]
        for d in detections
    ])


# ==================================================
# 3. Compare detection matrices
# ==================================================

def compare_detections(
    actual,
    expected,
):
    """
    Compare detection sets independently of
    their ordering.

    Also report whether the original ordering
    matches exactly within tolerance.
    """

    actual = normalize_matrix(actual)

    expected = normalize_matrix(expected)

    n_actual = len(actual)

    n_expected = len(expected)

    result = {
        "passed": False,
        "ordered_match": False,
        "actual_count": n_actual,
        "expected_count": n_expected,
        "matched": 0,
        "missing": n_expected,
        "extra": n_actual,
        "max_bbox_error": 0.0,
        "max_score_error": 0.0,
        "score_mae": 0.0,
    }

    # Both detection sets are empty.

    if n_actual == 0 and n_expected == 0:

        result["passed"] = True

        result["ordered_match"] = True

        return result

    # Only one detection set is empty.

    if n_actual == 0 or n_expected == 0:

        return result

    # Pairwise bounding-box errors.

    bbox_errors = np.max(
        np.abs(
            expected[:, None, :4]
            - actual[None, :, :4]
        ),
        axis=2,
    )

    # Pairwise confidence-score errors.

    score_errors = np.abs(
        expected[:, None, 5]
        - actual[None, :, 5]
    )

    # Components must match exactly.

    component_matches = (
        expected[:, None, 4]
        == actual[None, :, 4]
    )

    valid_pairs = (
        (bbox_errors <= BBOX_TOLERANCE)
        & (score_errors <= SCORE_TOLERANCE)
        & component_matches
    )

    # Valid matches have cost between 0 and 2.
    # Invalid matches receive a large penalty.

    penalty = (
        10.0
        * (min(n_actual, n_expected) + 1)
    )

    costs = np.full(
        (n_expected, n_actual),
        penalty,
        dtype=np.float64,
    )

    costs[valid_pairs] = (
        bbox_errors[valid_pairs]
        / BBOX_TOLERANCE
        + score_errors[valid_pairs]
        / SCORE_TOLERANCE
    )

    expected_indices, actual_indices = (
        linear_sum_assignment(costs)
    )

    valid_assignment = valid_pairs[
        expected_indices,
        actual_indices,
    ]

    matched_expected = expected_indices[
        valid_assignment
    ]

    matched_actual = actual_indices[
        valid_assignment
    ]

    n_matched = len(matched_expected)

    result["matched"] = n_matched

    result["missing"] = (
        n_expected - n_matched
    )

    result["extra"] = (
        n_actual - n_matched
    )

    if n_matched > 0:

        matched_bbox_errors = bbox_errors[
            matched_expected,
            matched_actual,
        ]

        matched_score_errors = score_errors[
            matched_expected,
            matched_actual,
        ]

        result["max_bbox_error"] = float(
            np.max(matched_bbox_errors)
        )

        result["max_score_error"] = float(
            np.max(matched_score_errors)
        )

        result["score_mae"] = float(
            np.mean(matched_score_errors)
        )

    result["passed"] = (
        n_actual == n_expected
        and n_matched == n_expected
    )

    # Separately check the original ordering.

    if n_actual == n_expected:

        ordered_bbox_match = np.allclose(
            actual[:, :4],
            expected[:, :4],
            atol=BBOX_TOLERANCE,
            rtol=0.0,
        )

        ordered_score_match = np.allclose(
            actual[:, 5],
            expected[:, 5],
            atol=SCORE_TOLERANCE,
            rtol=0.0,
        )

        ordered_component_match = (
            np.array_equal(
                actual[:, 4],
                expected[:, 4],
            )
        )

        result["ordered_match"] = bool(
            ordered_bbox_match
            and ordered_score_match
            and ordered_component_match
        )

    return result


# ==================================================
# 4. Print individual comparison results
# ==================================================

def print_comparison(
    name,
    result,
):

    status = (
        "PASS"
        if result["passed"]
        else "FAIL"
    )

    print(
        f"  {name:12s} | "
        f"MATLAB={result['expected_count']:4d} | "
        f"Python={result['actual_count']:4d} | "
        f"Matched={result['matched']:4d} | "
        f"{status}"
    )

    print(
        f"    Ordered match: "
        f"{result['ordered_match']}"
    )

    print(
        f"    Maximum bbox error: "
        f"{result['max_bbox_error']:.12e}"
    )

    print(
        f"    Maximum matched score error: "
        f"{result['max_score_error']:.12e}"
    )

    if not result["passed"]:

        print(
            f"    Missing detections: "
            f"{result['missing']}"
        )

        print(
            f"    Extra detections: "
            f"{result['extra']}"
        )


# ==================================================
# 5. Strict threshold equality test
# ==================================================

def test_strict_threshold(
    engine,
    image,
    image_id,
    raw_detections,
):
    """
    MATLAB uses score > threshold.

    Setting the threshold equal to the maximum
    Python score should return zero detections.

    Setting it to the next representable float
    below that score should retain every
    candidate tied at the maximum score.
    """

    print("\n" + "=" * 90)

    print("STRICT DETECTION THRESHOLD TEST")

    print("=" * 90)

    if not raw_detections:

        print(
            "No reference detections available."
        )

        return False

    maximum_score = max(
        d.score
        for d in raw_detections
    )

    lower_threshold = float(
        np.nextafter(
            maximum_score,
            -np.inf,
        )
    )

    expected_maximum_count = sum(
        d.score == maximum_score
        for d in raw_detections
    )

    print(
        f"Maximum Python score: "
        f"{maximum_score:.17g}"
    )

    print(
        f"Threshold immediately below maximum: "
        f"{lower_threshold:.17g}"
    )

    print(
        f"Expected maximum-score candidates: "
        f"{expected_maximum_count}"
    )

    # Threshold equal to maximum score.

    equal_detections = engine.detect(
        image=image,
        image_id=image_id,
        threshold=maximum_score,
        max_detections=None,
        clip=False,
        verbose=False,
    )

    equal_pass = (
        len(equal_detections) == 0
    )

    print(
        f"\nThreshold equal to maximum:"
    )

    print(
        f"  Expected: 0"
    )

    print(
        f"  Actual: {len(equal_detections)}"
    )

    print(
        f"  {'PASS' if equal_pass else 'FAIL'}"
    )

    # Threshold just below maximum score.

    lower_detections = engine.detect(
        image=image,
        image_id=image_id,
        threshold=lower_threshold,
        max_detections=None,
        clip=False,
        verbose=False,
    )

    lower_pass = (
        len(lower_detections)
        == expected_maximum_count
        and all(
            d.score == maximum_score
            for d in lower_detections
        )
    )

    print(
        f"\nThreshold immediately below maximum:"
    )

    print(
        f"  Expected: {expected_maximum_count}"
    )

    print(
        f"  Actual: {len(lower_detections)}"
    )

    print(
        f"  {'PASS' if lower_pass else 'FAIL'}"
    )

    passed = equal_pass and lower_pass

    print(
        "\nSTRICT THRESHOLD TEST:",
        "PASS" if passed else "FAIL",
    )

    return passed


# ==================================================
# 6. Main cross-model validation
# ==================================================

def main():

    print("=" * 90)

    print("MATLAB VS PYTHON CROSS-MODEL VALIDATION")

    print("=" * 90)

    reference = loadmat(
        REFERENCE_FILE,
        squeeze_me=False,
        struct_as_record=False,
    )

    image_ids = [
        matlab_string(value)
        for value in reference[
            "selected_ids"
        ].ravel()
    ]

    categories = [
        matlab_string(value)
        for value in reference[
            "categories"
        ].ravel()
    ]

    images = reference[
        "images"
    ].ravel()

    thresholds = np.asarray(
        reference["thresholds"],
        dtype=np.float64,
    ).ravel()

    nms_threshold = float(
        reference[
            "nms_threshold"
        ].item()
    )

    matlab_raw = reference[
        "raw_detections"
    ]

    matlab_nms = reference[
        "nms_detections"
    ]

    matlab_final = reference[
        "final_detections"
    ]

    matlab_runtimes = np.asarray(
        reference["runtimes"],
        dtype=np.float64,
    )

    num_images = len(image_ids)

    num_categories = len(categories)

    num_comparisons = (
        num_images * num_categories
    )

    print(f"Images: {image_ids}")

    print(f"Models: {categories}")

    print(
        f"Total comparisons: "
        f"{num_comparisons}"
    )

    print(
        f"NMS threshold: "
        f"{nms_threshold}"
    )

    # Load each original model only once.

    engines = {}

    threshold_passes = 0

    print("\nMODEL THRESHOLDS")

    for j, category in enumerate(categories):

        engine = DPMInference(category)

        engines[category] = engine

        expected = float(
            thresholds[j]
        )

        actual = float(
            engine.threshold
        )

        passed = np.isclose(
            actual,
            expected,
            atol=THRESHOLD_TOLERANCE,
            rtol=0.0,
        )

        threshold_passes += int(passed)

        print(
            f"{category:28s} | "
            f"MATLAB={expected:.12f} | "
            f"Python={actual:.12f} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # Store results for the final summary.

    results = []

    python_runtimes = []

    boundary_reference = None

    experiment_start = time.perf_counter()

    # Run every model on every image.

    for i, image_id in enumerate(image_ids):

        image = images[i]

        print("\n" + "=" * 90)

        print(
            f"IMAGE {i + 1}/{num_images}: "
            f"{image_id}"
        )

        print(
            f"Image shape: {image.shape}"
        )

        print("=" * 90)

        for j, category in enumerate(categories):

            print(
                f"\nMODEL {j + 1}/{num_categories}: "
                f"{category}"
            )

            engine = engines[category]

            threshold = float(
                thresholds[j]
            )

            # ------------------------------------------
            # A. Actual Python raw inference
            # ------------------------------------------

            start = time.perf_counter()

            raw = engine.detect(
                image=image,
                image_id=image_id,
                threshold=threshold,
                max_detections=None,
                clip=False,
                verbose=False,
            )

            elapsed = (
                time.perf_counter() - start
            )

            python_runtimes.append(elapsed)

            raw_matrix = detections_to_matrix(
                raw
            )

            raw_result = compare_detections(
                raw_matrix,
                matlab_raw[i, j],
            )

            print_comparison(
                "Raw",
                raw_result,
            )

            # Verify strict threshold and sorting.

            strict_threshold_pass = all(
                d.score > threshold
                for d in raw
            )

            sorted_pass = bool(
                np.all(
                    np.diff(
                        raw_matrix[:, 5]
                    ) <= 0
                )
            )

            # ------------------------------------------
            # B. Original DPM NMS
            # ------------------------------------------

            kept = apply_nms(
                raw,
                iou_threshold=nms_threshold,
                method="dpm",
            )

            nms_result = compare_detections(
                detections_to_matrix(kept),
                matlab_nms[i, j],
            )

            print_comparison(
                "NMS",
                nms_result,
            )

            # ------------------------------------------
            # C. Full post-processing
            # ------------------------------------------

            final = postprocess_detections(
                detections=raw,
                image_shape=image.shape,
                use_nms=True,
                nms_threshold=nms_threshold,
                nms_method="dpm",
                clip=True,
                clip_order="after_nms",
            )

            final_result = compare_detections(
                detections_to_matrix(final),
                matlab_final[i, j],
            )

            print_comparison(
                "Final",
                final_result,
            )

            print(
                f"  Strict threshold: "
                f"{strict_threshold_pass}"
            )

            print(
                f"  Descending score order: "
                f"{sorted_pass}"
            )

            print(
                f"  MATLAB inference: "
                f"{matlab_runtimes[i, j]:.3f}s"
            )

            print(
                f"  Python inference: "
                f"{elapsed:.3f}s"
            )

            case_passed = (
                raw_result["passed"]
                and nms_result["passed"]
                and final_result["passed"]
                and strict_threshold_pass
                and sorted_pass
            )

            results.append({
                "image_id": image_id,
                "category": category,
                "raw": raw_result,
                "nms": nms_result,
                "final": final_result,
                "strict_threshold":
                    strict_threshold_pass,
                "sorted": sorted_pass,
                "passed": case_passed,
            })

            print(
                f"  CASE RESULT: "
                f"{'PASS' if case_passed else 'FAIL'}"
            )

            # Retain one known nonempty case for
            # the dedicated threshold-boundary test.

            if (
                image_id == "3000_000061"
                and category == "person_riding_horse"
            ):

                boundary_reference = (
                    engine,
                    image,
                    image_id,
                    raw,
                )

    # ==================================================
    # 7. Cross-model summary
    # ==================================================

    print("\n" + "=" * 90)

    print("CROSS-MODEL SUMMARY")

    print("=" * 90)

    print(
        f"{'Image':15s}"
        f"{'Category':28s}"
        f"{'Raw':>8s}"
        f"{'NMS':>8s}"
        f"{'Final':>8s}"
        f"{'Overall':>10s}"
    )

    print("-" * 90)

    for result in results:

        raw_status = (
            "PASS"
            if result["raw"]["passed"]
            else "FAIL"
        )

        nms_status = (
            "PASS"
            if result["nms"]["passed"]
            else "FAIL"
        )

        final_status = (
            "PASS"
            if result["final"]["passed"]
            else "FAIL"
        )

        overall_status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"{result['image_id']:15s}"
            f"{result['category']:28s}"
            f"{raw_status:>8s}"
            f"{nms_status:>8s}"
            f"{final_status:>8s}"
            f"{overall_status:>10s}"
        )

    raw_passes = sum(
        r["raw"]["passed"]
        for r in results
    )

    nms_passes = sum(
        r["nms"]["passed"]
        for r in results
    )

    final_passes = sum(
        r["final"]["passed"]
        for r in results
    )

    overall_passes = sum(
        r["passed"]
        for r in results
    )

    raw_ordered_passes = sum(
        r["raw"]["ordered_match"]
        for r in results
    )

    total_matlab_raw = sum(
        r["raw"]["expected_count"]
        for r in results
    )

    total_python_raw = sum(
        r["raw"]["actual_count"]
        for r in results
    )

    total_matched_raw = sum(
        r["raw"]["matched"]
        for r in results
    )

    total_matlab_final = sum(
        r["final"]["expected_count"]
        for r in results
    )

    total_python_final = sum(
        r["final"]["actual_count"]
        for r in results
    )

    total_matched_final = sum(
        r["final"]["matched"]
        for r in results
    )

    empty_cases = sum(
        r["raw"]["expected_count"] == 0
        for r in results
    )

    empty_passes = sum(
        r["raw"]["expected_count"] == 0
        and r["passed"]
        for r in results
    )

    max_bbox_error = max(
        r[stage]["max_bbox_error"]
        for r in results
        for stage in ["raw", "nms", "final"]
    )

    max_score_error = max(
        r[stage]["max_score_error"]
        for r in results
        for stage in ["raw", "nms", "final"]
    )

    total_missing = sum(
        r["raw"]["missing"]
        for r in results
    )

    total_extra = sum(
        r["raw"]["extra"]
        for r in results
    )

    print("\nDETECTION COUNTS")

    print(
        f"MATLAB raw detections: "
        f"{total_matlab_raw}"
    )

    print(
        f"Python raw detections: "
        f"{total_python_raw}"
    )

    print(
        f"Matched raw detections: "
        f"{total_matched_raw}"
    )

    print(
        f"Missing raw detections: "
        f"{total_missing}"
    )

    print(
        f"Extra raw detections: "
        f"{total_extra}"
    )

    print(
        f"MATLAB final detections: "
        f"{total_matlab_final}"
    )

    print(
        f"Python final detections: "
        f"{total_python_final}"
    )

    print(
        f"Matched final detections: "
        f"{total_matched_final}"
    )

    print("\nNUMERICAL ACCURACY")

    print(
        f"Maximum matched bbox error: "
        f"{max_bbox_error:.12e}"
    )

    print(
        f"Maximum matched score error: "
        f"{max_score_error:.12e}"
    )

    print(
        f"Raw ordered matches: "
        f"{raw_ordered_passes}/{num_comparisons}"
    )

    print("\nRUNTIME COMPARISON")

    total_matlab_time = float(
        np.sum(matlab_runtimes)
    )

    total_python_time = float(
        np.sum(python_runtimes)
    )

    print(
        f"MATLAB total inference time: "
        f"{total_matlab_time:.3f}s"
    )

    print(
        f"Python total inference time: "
        f"{total_python_time:.3f}s"
    )

    if total_matlab_time > 0:

        print(
            f"Python/MATLAB runtime ratio: "
            f"{total_python_time / total_matlab_time:.3f}"
        )

    # ==================================================
    # 8. Dedicated threshold-boundary validation
    # ==================================================

    if boundary_reference is not None:

        boundary_pass = test_strict_threshold(
            *boundary_reference
        )

    else:

        boundary_pass = False

        print(
            "\nThreshold reference unavailable."
        )

    # ==================================================
    # 9. Overall assessment
    # ==================================================

    print("\n" + "=" * 90)

    print("OVERALL ASSESSMENT")

    print("=" * 90)

    print(
        f"Model thresholds: "
        f"{threshold_passes}/{num_categories}"
    )

    print(
        f"Raw detection comparisons: "
        f"{raw_passes}/{num_comparisons}"
    )

    print(
        f"NMS comparisons: "
        f"{nms_passes}/{num_comparisons}"
    )

    print(
        f"Final detection comparisons: "
        f"{final_passes}/{num_comparisons}"
    )

    print(
        f"Empty detection cases: "
        f"{empty_passes}/{empty_cases}"
    )

    print(
        f"Strict threshold boundary: "
        f"{'PASS' if boundary_pass else 'FAIL'}"
    )

    print(
        f"Overall image/model comparisons: "
        f"{overall_passes}/{num_comparisons}"
    )

    print(
        f"Total experiment runtime: "
        f"{time.perf_counter() - experiment_start:.3f}s"
    )

    passed = (
        threshold_passes == num_categories
        and overall_passes == num_comparisons
        and boundary_pass
    )

    if passed:

        print(
            "\nMATLAB DPM CROSS-MODEL "
            "VALIDATION PASSED"
        )

    else:

        print(
            "\nMATLAB DPM CROSS-MODEL "
            "VALIDATION FAILED"
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()
import time
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from config import IMAGE_DIR
from dataset import PhrasalDataset
from inspect_models import (
    load_dpm_model,
    as_items,
)
from dpm_features import (
    build_model_pyramid,
)

# Detection data structure
@dataclass
class DPMDetection:
    image_id: str
    category: str
    bbox: tuple
    score: float
    component: int
    level: int

# Filter correlation
def correlate_filter(features, weights):
    features = np.asarray(
        features,
        dtype=np.float64,
    )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    height, width, channels = features.shape
    fh, fw, fc = weights.shape

    if channels != fc:
        raise ValueError(
            "Feature and filter channels differ."
        )

    # All score maps use the feature-map dimensions.
    # Invalid filter positions have score -infinity.
    scores = np.full(
        (height, width),
        -np.inf,
        dtype=np.float64,
    )

    if fh > height or fw > width:
        return scores

    # Reverse spatial dimensions because convolution flips the kernel
    # The resulting operation is correlation
    response = fftconvolve(
        features,
        weights[::-1, ::-1, :],
        mode="valid",
        axes=(0, 1),
    )

    # Sum contributions across feature channels
    response = np.sum(
        response,
        axis=2,
    )

    rh, rw = response.shape
    scores[:rh, :rw] = response

    return scores

# One-dimensional deformation maximization
def deformation_transform_1d(
    scores,
    quadratic,
    linear,
    axis,
):
    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    # Move the transformed dimension to the end
    moved = np.moveaxis(
        scores,
        axis,
        -1,
    )

    length = moved.shape[-1]
    flat = moved.reshape(
        -1,
        length,
    )

    positions = np.arange(
        length,
        dtype=np.float64,
    )

    # Destination minus source displacement
    displacement = (
        positions[:, None]
        - positions[None, :]
    )

    costs = (
        quadratic * displacement**2
        + linear * displacement
    )

    transformed = np.empty_like(flat)

    # Process one row at a time to avoid creating a large three-dimensional array
    for i, row in enumerate(flat):
        candidates = (
            row[None, :]
            - costs
        )

        transformed[i] = np.max(
            candidates,
            axis=1,
        )

    transformed = transformed.reshape(moved.shape)

    return np.moveaxis(
        transformed,
        -1,
        axis,
    )

# Two-dimensional deformation maximization
def deformation_transform_2d(
    scores,
    weights,
):
    weights = np.asarray(
        weights,
        dtype=np.float64,
    ).ravel()

    if len(weights) != 4:
        raise ValueError("Expected four deformation weights.")

    wx2, wx, wy2, wy = weights

    # Horizontal deformation
    transformed = deformation_transform_1d(
        scores,
        quadratic=wx2,
        linear=wx,
        axis=1,
    )

    # Vertical deformation
    transformed = deformation_transform_1d(
        transformed,
        quadratic=wy2,
        linear=wy,
        axis=0,
    )

    return transformed

# Structural anchor samplin
def sample_child_scores(
    child_scores,
    parent_shape,
    anchor,
    padx,
    pady,
):
    anchor = np.asarray(
        anchor,
        dtype=int,
    ).ravel()

    if len(anchor) != 3:
        raise ValueError("Expected anchor [x, y, ds].")

    ax, ay, ds = anchor
    step = 2 ** int(ds)
    height, width = parent_shape

    # Convert parent feature coordinates into the child's feature resolution.
    # Account for the virtual padding used when changing pyramid resolutions.
    xs = (
        np.arange(width) * step
        + ax
        - (step - 1) * padx
    )

    ys = (
        np.arange(height) * step
        + ay
        - (step - 1) * pady
    )

    valid_x = (
        (xs >= 0)
        & (xs < child_scores.shape[1])
    )

    valid_y = (
        (ys >= 0)
        & (ys < child_scores.shape[0])
    )

    sampled = np.full(
        parent_shape,
        -np.inf,
        dtype=np.float64,
    )

    parent_x = np.flatnonzero(valid_x)
    parent_y = np.flatnonzero(valid_y)

    if (
        len(parent_x) == 0
        or len(parent_y) == 0
    ):
        return sampled

    child_x = xs[valid_x]
    child_y = ys[valid_y]

    sampled[
        np.ix_(parent_y, parent_x)
    ] = child_scores[
        np.ix_(child_y, child_x)
    ]

    return sampled

# Grammar-based DPM inference engine
class DPMInference:
    def __init__(self, category):
        self.category = category

        self.model, _ = load_dpm_model(
            category
        )

        self.filters = as_items(
            self.model.filters
        )

        self.rules = as_items(
            self.model.rules
        )

        self.symbols = as_items(
            self.model.symbols
        )

        self.start = int(
            self.model.start
        )

        self.threshold = float(
            self.model.thresh
        )

        self.interval = int(
            self.model.interval
        )

        self.sbin = int(
            self.model.sbin
        )

        self.pyramid = None

        self.score_cache = {}

    # Retrieve rules associated with a symbol
    def get_rules(self, symbol_id):
        return as_items(
            self.rules[symbol_id - 1]
        )

    # Retrieve rule bias
    @staticmethod
    def get_offset(rule):
        if not hasattr(rule, "offset"):
            return 0.0

        return float(
            rule.offset.w
        )

    # Check whether a pyramid level exists
    def valid_level(self, level):
        return (
            0 <= level < len(self.pyramid.levels)
            and self.pyramid.levels[level] is not None
        )

    # Compute original MATLAB DPM score-map dimensions
    def get_score_shape(self, level):
        features = self.pyramid.levels[
            level
        ].features

        height, width = features.shape[:2]

        max_height = 0
        max_width = 0

        for filt in self.filters:
            fh, fw = np.asarray(
                filt.w
            ).shape[:2]

            if fh > height or fw > width:
                continue

            response_height = height - fh + 1
            response_width = width - fw + 1

            max_height = max(
                max_height,
                response_height,
            )

            max_width = max(
                max_width,
                response_width,
            )

        if max_height <= 0 or max_width <= 0:
            raise ValueError(
                f"No valid filter responses at level {level}."
            )

        return (
            max_height,
            max_width,
        )

    # Score a terminal symbol
    def score_terminal(self, symbol, level):
        filter_id = int(
            symbol.filter
        )

        filt = self.filters[
            filter_id - 1
        ]

        features = self.pyramid.levels[
            level
        ].features

        # Compute filter response using the
        # numerically validated correlation function.
        full_scores = correlate_filter(
            features,
            filt.w,
        )

        # Restrict the response to the original
        # MATLAB DPM common score-map domain.
        score_height, score_width = (
            self.get_score_shape(level)
        )

        scores = full_scores[
            :score_height,
            :score_width,
        ].copy()

        return scores

    # Score a deformation rule
    def score_deformation(
        self,
        rule,
        level,
    ):

        rhs = np.asarray(
            rule.rhs,
            dtype=int,
        ).ravel()

        if len(rhs) != 1:
            raise ValueError(
                "Deformation rule must have one child."
            )

        child_id = int(rhs[0])

        child_scores = self.score_symbol(
            child_id,
            level,
        )

        deformation = getattr(
            rule,
            "def",
        )

        weights = deformation.w

        scores = deformation_transform_2d(
            child_scores,
            weights,
        )

        scores += self.get_offset(rule)

        return scores

    # Score a structural rule
    def score_structural(
        self,
        rule,
        level,
    ):
        parent_shape = self.get_score_shape(level)

        scores = np.full(
            parent_shape,
            self.get_offset(rule),
            dtype=np.float64,
        )

        rhs = np.asarray(
            rule.rhs,
            dtype=int,
        ).ravel()

        anchors = as_items(rule.anchor)

        if len(rhs) != len(anchors):
            raise ValueError(
                "Number of children and anchors differ."
            )

        for child_id, anchor in zip(
            rhs,
            anchors,
        ):
            anchor = np.asarray(
                anchor,
                dtype=int,
            ).ravel()

            ds = int(anchor[2])

            child_level = (
                level - ds * self.interval
            )

            if not self.valid_level(
                child_level
            ):
                return np.full(
                    parent_shape,
                    -np.inf,
                )

            child_scores = self.score_symbol(
                int(child_id),
                child_level,
            )

            sampled = sample_child_scores(
                child_scores=child_scores,
                parent_shape=parent_shape,
                anchor=anchor,
                padx=self.pyramid.padx,
                pady=self.pyramid.pady,
            )

            scores += sampled

        return scores

    # Dispatch according to rule type
    def score_rule(
        self,
        rule,
        level,
    ):
        rule_type = str(rule.type)

        if rule_type == "D":
            return self.score_deformation(
                rule,
                level,
            )

        if rule_type == "S":
            return self.score_structural(
                rule,
                level,
            )

        raise ValueError(f"Unknown rule type: {rule_type}")

    # Recursively score a grammar symbol
    def score_symbol(
        self,
        symbol_id,
        level,
    ):
        key = (
            int(symbol_id),
            int(level),
        )

        if key in self.score_cache:
            return self.score_cache[key]

        symbol = self.symbols[symbol_id - 1]

        symbol_type = str(symbol.type)

        if symbol_type == "T":
            scores = self.score_terminal(
                symbol,
                level,
            )

        elif symbol_type == "N":
            rules = self.get_rules(
                symbol_id
            )

            if not rules:
                raise ValueError(f"No rules for symbol {symbol_id}")

            scores = None

            for rule in rules:
                rule_scores = self.score_rule(
                    rule,
                    level,
                )

                if scores is None:
                    scores = rule_scores.copy()

                else:
                    scores = np.maximum(
                        scores,
                        rule_scores,
                    )

        else:
            raise ValueError(f"Unknown symbol type: {symbol_type}")

        self.score_cache[key] = scores

        return scores

    # Convert a feature location to an image box
    def location_to_bbox(
        self,
        x,
        y,
        level,
        detwindow,
        clip=True,
    ):
        pyramid_level = self.pyramid.levels[level]
        scale = pyramid_level.scale
        pixel_scale = (self.sbin / scale)

        window = np.asarray(
            detwindow,
            dtype=int,
        ).ravel()

        window_height = int(window[0])
        window_width = int(window[1])

        # One-based inclusive VOC coordinates
        xmin = (
            (x - self.pyramid.padx)
            * pixel_scale
            + 1
        )

        ymin = (
            (y - self.pyramid.pady)
            * pixel_scale
            + 1
        )

        xmax = (
            xmin
            + window_width * pixel_scale
            - 1
        )

        ymax = (
            ymin
            + window_height * pixel_scale
            - 1
        )

        if clip:
            height, width = (self.pyramid.original_shape)

            xmin = max(1.0, xmin)
            ymin = max(1.0, ymin)

            xmax = min(
                float(width),
                xmax,
            )

            ymax = min(
                float(height),
                ymax,
            )

        if xmax < xmin or ymax < ymin:
            return None

        return (
            float(xmin),
            float(ymin),
            float(xmax),
            float(ymax),
        )

    # Complete image detection
    def detect(
        self,
        image,
        image_id="unknown",
        threshold=None,
        max_detections=None,
        clip=True,
        verbose=False,
    ):

        if threshold is None:
            threshold = self.threshold

        threshold = float(
            threshold
        )

        start_time = time.perf_counter()

        self.score_cache.clear()

        self.pyramid = build_model_pyramid(
            image,
            self.model,
        )

        start_rules = self.get_rules(
            self.start
        )

        detections = []

        num_levels = len(
            self.pyramid.levels
        )

        # Root levels begin after the high-resolution part octave.
        for level in range(
            self.interval,
            num_levels,
        ):
            if not self.valid_level(level):
                continue

            # Clear previous-level scores to limit memory consumption
            self.score_cache.clear()
            best_scores = None
            best_components = None

            # Score all appearance components
            for i, rule in enumerate(
                start_rules
            ):
                scores = self.score_rule(
                    rule,
                    level,
                )

                if best_scores is None:
                    best_scores = scores.copy()

                    best_components = np.zeros(
                        scores.shape,
                        dtype=np.int32,
                    )

                else:
                    better = (
                        scores > best_scores
                    )

                    best_scores[better] = (
                        scores[better]
                    )

                    best_components[better] = i

            if best_scores is None:
                continue

            # Keep locations above the pretrained detection threshold
            valid = (
                np.isfinite(best_scores)
                & (best_scores > threshold)
            )

            ys, xs = np.where(valid)

            for y, x in zip(
                ys,
                xs,
            ):
                component_index = int(
                    best_components[y, x]
                )

                rule = start_rules[
                    component_index
                ]

                bbox = self.location_to_bbox(
                    x=int(x),
                    y=int(y),
                    level=level,
                    detwindow=rule.detwindow,
                    clip=clip,
                )

                if bbox is None:
                    continue

                detections.append(
                    DPMDetection(
                        image_id=image_id,
                        category=self.category,
                        bbox=bbox,
                        score=float(
                            best_scores[y, x]
                        ),
                        component=component_index + 1,
                        level=level,
                    )
                )

            if verbose:
                print(
                    f"Level {level:2d}: "
                    f"{len(xs)} candidates"
                )

        self.score_cache.clear()

        # Highest-scoring candidates first
        detections.sort(
            key=lambda d: d.score,
            reverse=True,
        )

        if max_detections is not None:
            detections = detections[
                :max_detections
            ]

        elapsed = (
            time.perf_counter()
            - start_time
        )

        if verbose:
            print(
                f"Inference time: "
                f"{elapsed:.2f} seconds"
            )

        return detections

# Test filter correlation
def test_filter_correlation():

    print("\nFILTER CORRELATION TEST")
    rng = np.random.default_rng(42)

    features = rng.normal(
        size=(8, 9, 32)
    )

    weights = rng.normal(
        size=(3, 4, 32)
    )

    scores = correlate_filter(
        features,
        weights,
    )

    # Compare FFT correlation with direct multiplication and summation
    expected = np.sum(
        features[2:5, 1:5, :]
        * weights
    )

    actual = scores[2, 1]

    print(
        f"Direct score: {expected:.8f}"
    )

    print(
        f"FFT score:    {actual:.8f}"
    )

    assert np.isclose(
        actual,
        expected,
        atol=1e-8,
    )

    assert np.isneginf(
        scores[-1, -1]
    )

    print("Filter correlation test passed.")

# Test deformation transform
def test_deformation_transform():
    print("\nDEFORMATION TRANSFORM TEST")

    scores = np.zeros(
        (5, 5),
        dtype=np.float64,
    )

    scores[2, 2] = 10.0

    weights = np.array([
        1.0,
        0.0,
        1.0,
        0.0,
    ])

    transformed = deformation_transform_2d(
        scores,
        weights,
    )

    print(
        f"Center score: "
        f"{transformed[2, 2]:.4f}"
    )

    print(
        f"One cell away: "
        f"{transformed[2, 3]:.4f}"
    )

    print(
        f"Diagonal neighbor: "
        f"{transformed[3, 3]:.4f}"
    )

    assert np.isclose(
        transformed[2, 2],
        10.0,
    )

    assert np.isclose(
        transformed[2, 3],
        9.0,
    )

    assert np.isclose(
        transformed[3, 3],
        8.0,
    )

    # Additional test against exhaustive two-dimensional maximization
    rng = np.random.default_rng(42)
    random_scores = rng.normal(size=(5, 6))

    weights = np.array([
        0.2,
        -0.1,
        0.3,
        0.15,
    ])

    actual = deformation_transform_2d(
        random_scores,
        weights,
    )

    expected = np.empty_like(random_scores)

    height, width = random_scores.shape

    for y in range(height):
        for x in range(width):
            candidates = []

            for sy in range(height):
                for sx in range(width):
                    dx = x - sx
                    dy = y - sy

                    cost = (
                        weights[0] * dx**2
                        + weights[1] * dx
                        + weights[2] * dy**2
                        + weights[3] * dy
                    )

                    candidates.append(
                        random_scores[sy, sx]
                        - cost
                    )

            expected[y, x] = max(
                candidates
            )

    assert np.allclose(
        actual,
        expected,
    )

    print("Deformation transform test passed.")

# Test structural anchor sampling
def test_anchor_sampling():
    print("\nANCHOR SAMPLING TEST")

    child = np.arange(
        100,
        dtype=np.float64,
    ).reshape(10, 10)

    sampled = sample_child_scores(
        child_scores=child,
        parent_shape=(3, 3),
        anchor=[1, 2, 1],
        padx=0,
        pady=0,
    )

    expected = child[
        np.ix_(
            [2, 4, 6],
            [1, 3, 5],
        )
    ]

    assert np.allclose(
        sampled,
        expected,
    )

    print("Anchor sampling test passed.")

# Test actual pretrained detectors
def test_real_detection():
    print("\nREAL IMAGE DETECTION TEST")
    dataset = PhrasalDataset()
    image_id = "3000_000061"
    image = dataset.load_image(image_id)

    print(f"Image ID: {image_id}")
    print(f"Image shape: {image.shape}")

    categories = [
        "person",
        "horse",
        "person_riding_horse",
    ]

    for category in categories:
        print("\n")
        print(f"MODEL: {category}")

        detector = DPMInference(category)

        print(
            f"Model threshold: "
            f"{detector.threshold:.6f}"
        )

        start = time.perf_counter()

        detections = detector.detect(
            image=image,
            image_id=image_id,
            threshold=None,
            max_detections=None,
            clip=True,
            verbose=False,
        )

        elapsed = (
            time.perf_counter() - start
        )

        print(
            f"Raw detections: "
            f"{len(detections)}"
        )

        print(
            f"Elapsed time: "
            f"{elapsed:.2f} seconds"
        )

        if not detections:
            print("No detections above threshold.")

            continue

        print("\nTop 5 raw detections:")

        for i, detection in enumerate(
            detections[:5],
            start=1,
        ):

            bbox = tuple(
                round(v, 2)
                for v in detection.bbox
            )

            print(
                f"{i}. "
                f"score={detection.score:.4f}, "
                f"bbox={bbox}, "
                f"component={detection.component}, "
                f"level={detection.level}"
            )

        scores = [
            d.score
            for d in detections
        ]

        assert all(
            np.isfinite(scores)
        )

        assert all(
            score >= detector.threshold
            for score in scores
        )

        assert all(
            scores[i] >= scores[i + 1]
            for i in range(len(scores) - 1)
        )

        height, width = image.shape[:2]

        for detection in detections:
            x1, y1, x2, y2 = detection.bbox

            assert 1 <= x1 <= x2 <= width
            assert 1 <= y1 <= y2 <= height

# Main
def main():
    print()
    print("DPM INFERENCE TEST")

    test_filter_correlation()
    test_deformation_transform()
    test_anchor_sampling()
    test_real_detection()

    print("\n")
    print("DPM INFERENCE TEST COMPLETE")
    # print("Original pretrained weights were used.")
    # print("No model training was performed.")
    # print("No ground-truth boxes were used for inference.")
    # print("Non-maximum suppression was not applied.")

if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from config import (
    CLASSES,
    OBJECT_CLASSES,
    PHRASE_CLASSES,
    MODEL_PATHS,
    RESULTS_DIR,
)
from dataset import PhrasalDataset
from dpm_inference import (
    DPMInference,
    DPMDetection,
)
from nms import apply_nms

# Configuration
CACHE_DIR = (
    RESULTS_DIR
    / "detections"
    / "dpm_raw"
)

# Modified:
# Corrected DPM resizing, score-map boundaries,
# and strict detection threshold convention.
CACHE_VERSION = 2
DEFAULT_NMS_THRESHOLD = 0.5
DEFAULT_NMS_METHOD = "dpm"
DEFAULT_CLIP_ORDER = "after_nms"

TEST_IMAGE_ID = "3000_000061"

TEST_CATEGORIES = [
    "person",
    "horse",
    "person_riding_horse",
]

def clip_detections(
    detections,
    image_shape,
):
    """
    Reproduce the original MATLAB clipboxes.m.
    Bounding boxes use inclusive, one-based image coordinates.
    Invalid detections are removed.
    All other detection attributes are preserved.
    """
    height = int(image_shape[0])
    width = int(image_shape[1])

    if height <= 0 or width <= 0:
        raise ValueError(
            "Invalid image dimensions."
        )

    clipped = []

    for detection in detections:
        x1, y1, x2, y2 = map(
            float,
            detection.bbox,
        )

        # Match MATLAB's asymmetric clipping.
        x1 = max(x1, 1.0)
        y1 = max(y1, 1.0)

        x2 = min(x2, float(width))
        y2 = min(y2, float(height))

        box_width = x2 - x1 + 1.0
        box_height = y2 - y1 + 1.0

        # Remove invalid detections.
        if (
            box_width <= 0
            or box_height <= 0
        ):
            continue

        # Preserve image ID, category, score,
        # component and pyramid level.
        clipped.append(
            replace(
                detection,
                bbox=(x1, y1, x2, y2),
            )
        )

    return clipped

def postprocess_detections(
    detections,
    image_shape=None,
    use_nms=False,
    nms_threshold=DEFAULT_NMS_THRESHOLD,
    nms_method=DEFAULT_NMS_METHOD,
    clip=True,
    clip_order=DEFAULT_CLIP_ORDER,
):
    """
    Apply configurable NMS and bounding-box clipping.
    The default DPM configuration applies asymmetric NMS before clipping.
    """

    if nms_method not in {"dpm", "iou"}:
        raise ValueError(
            f"Unknown NMS method: {nms_method}"
        )

    if clip_order not in {
        "before_nms",
        "after_nms",
    }:
        raise ValueError(
            f"Unknown clipping order: {clip_order}"
        )

    if clip and image_shape is None:
        raise ValueError(
            "Image shape is required for clipping."
        )

    detections = list(detections)

    # Optional clipping before NMS.
    if clip and clip_order == "before_nms":
        detections = clip_detections(
            detections,
            image_shape,
        )

    # Optional non-maximum suppression.
    if use_nms:
        detections = apply_nms(
            detections,
            iou_threshold=nms_threshold,
            method=nms_method,
        )

    # Optional clipping after NMS.
    if clip and clip_order == "after_nms":
        detections = clip_detections(
            detections,
            image_shape,
        )

    return detections

# Unified DPM detector
class DPMDetector:
    def __init__(
        self,
        dataset=None,
        cache_dir=CACHE_DIR,
        use_cache=True,
    ):
        
        self.dataset = (
            dataset
            if dataset is not None
            else PhrasalDataset()
        )

        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.models = {}
        self.model_signatures = {}

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # Load a model only when first needed
    def get_model(self, category):
        if category not in CLASSES:
            raise ValueError(
                f"Unknown category: {category}"
            )

        if category not in self.models:
            self.models[category] = DPMInference(
                category
            )

        return self.models[category]

    # Get model file signature
    def get_model_signature(
        self,
        category,
    ):
        if category not in self.model_signatures:
            model_path = MODEL_PATHS[
                category
            ]

            hasher = hashlib.sha256()

            with open(
                model_path,
                "rb",
            ) as f:
                for chunk in iter(
                    lambda: f.read(1024 * 1024),
                    b"",
                ):
                    hasher.update(chunk)

            self.model_signatures[
                category
            ] = hasher.hexdigest()

        return self.model_signatures[category]

    # Cache metadata
    def make_metadata(
        self,
        image_id,
        category,
        threshold,
        clip,
    ):
        image_path = (
            self.dataset.get_image_path(
                image_id
            )
        )

        image_stat = image_path.stat()

        return {
            "cache_version": CACHE_VERSION,
            "detector": "original_dpm_python",
            "image_id": image_id,
            "category": category,
            "threshold": float(threshold),
            "clip": bool(clip),
            "model_signature":
                self.get_model_signature(category),
            "image_size": image_stat.st_size,
            "image_mtime_ns": image_stat.st_mtime_ns,
        }

    # Construct cache path
    def get_cache_path(
        self,
        image_id,
        category,
        metadata,
    ):
        metadata_string = json.dumps(
            metadata,
            sort_keys=True,
        )

        signature = hashlib.sha256(
            metadata_string.encode("utf-8")
        ).hexdigest()[:16]

        category_dir = (
            self.cache_dir
            / category
        )

        category_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        return (
            category_dir
            / f"{image_id}_{signature}.json"
        )

    # Load cached detections
    @staticmethod
    def load_cache(
        cache_path,
        metadata,
    ):
        if not cache_path.exists():
            return None

        try:
            with open(
                cache_path,
                "r",
                encoding="utf-8",
            ) as f:
                data = json.load(f)

            if data["metadata"] != metadata:
                return None

            detections = []

            for item in data["detections"]:
                detections.append(
                    DPMDetection(
                        image_id=item["image_id"],
                        category=item["category"],
                        bbox=tuple(item["bbox"]),
                        score=float(item["score"]),
                        component=int(item["component"]),
                        level=int(item["level"]),
                    )
                )

            return detections

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ):

            return None

    # Save raw detections
    @staticmethod
    def save_cache(
        cache_path,
        metadata,
        detections,
    ):
        data = {
            "metadata": metadata,
            "num_detections": len(detections),
            "detections": [
                asdict(d)
                for d in detections
            ],
        }

        temporary_path = cache_path.with_suffix(
            ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                data,
                f,
                indent=2,
                allow_nan=False,
            )

        temporary_path.replace(
            cache_path
        )

    # Detect one category in one image
    def detect_category(
        self,
        image_id,
        category,
        image=None,
        threshold=None,
        clip=True,
        force=False,
        verbose=False,
    ):

        model = self.get_model(category)

        if threshold is None:
            threshold = model.threshold

        threshold = float(threshold)

        metadata = self.make_metadata(
            image_id=image_id,
            category=category,
            threshold=threshold,
            clip=clip,
        )

        cache_path = self.get_cache_path(
            image_id=image_id,
            category=category,
            metadata=metadata,
        )

        # Only reuse the cache for the dataset's original image, not a custom image array
        cache_allowed = (
            self.use_cache
            and image is None
        )

        # Try loading previously computed results
        if cache_allowed and not force:
            cached = self.load_cache(
                cache_path,
                metadata,
            )

            if cached is not None:
                if verbose:
                    print(
                        f"  {category:28s} "
                        f"{len(cached):5d} detections "
                        f"[CACHE]"
                    )

                return cached

        # Run actual DPM inference
        if image is None:
            image = self.dataset.load_image(
                image_id
            )

        start = time.perf_counter()

        detections = model.detect(
            image=image,
            image_id=image_id,
            threshold=threshold,
            max_detections=None,
            clip=clip,
            verbose=False,
        )

        elapsed = (
            time.perf_counter() - start
        )

        # Save all raw candidates
        if cache_allowed:
            self.save_cache(
                cache_path,
                metadata,
                detections,
            )

        if verbose:
            print(
                f"  {category:28s} "
                f"{len(detections):5d} detections "
                f"[INFERENCE: {elapsed:.2f}s]"
            )

        return detections

    # Detect multiple categories in one image
    def detect_image(
        self,
        image_id,
        categories=None,
        threshold=None,
        use_nms=False,
        nms_threshold=DEFAULT_NMS_THRESHOLD,
        clip=True,
        force=False,
        verbose=False,
        nms_method=DEFAULT_NMS_METHOD,
        clip_order=DEFAULT_CLIP_ORDER,
    ):

        if categories is None:
            categories = CLASSES

        categories = list(
            dict.fromkeys(categories)
        )

        all_detections = []

        if verbose:
            print(f"\nImage: {image_id}")

        # Always generate and cache raw, unclipped detections.
        for category in categories:
            detections = self.detect_category(
                image_id=image_id,
                category=category,
                threshold=threshold,
                clip=False,
                force=force,
                verbose=verbose,
            )

            all_detections.extend(detections)

        # Obtain image dimensions only when needed
        image_shape = None

        if clip:
            image = self.dataset.load_image(image_id)
            image_shape = image.shape

        # Apply configurable post-processing
        all_detections = postprocess_detections(
            detections=all_detections,
            image_shape=image_shape,
            use_nms=use_nms,
            nms_threshold=nms_threshold,
            nms_method=nms_method,
            clip=clip,
            clip_order=clip_order,
        )

        return all_detections

    # Detect objects only
    def detect_objects(
        self,
        image_id,
        **kwargs,
    ):
        return self.detect_image(
            image_id=image_id,
            categories=OBJECT_CLASSES,
            **kwargs,
        )

    # Detect visual phrases only
    def detect_phrases(
        self,
        image_id,
        **kwargs,
    ):
        return self.detect_image(
            image_id=image_id,
            categories=PHRASE_CLASSES,
            **kwargs,
        )

    # Detect a batch of images
    def detect_batch(
        self,
        image_ids,
        categories=None,
        threshold=None,
        use_nms=False,
        nms_threshold=DEFAULT_NMS_THRESHOLD,
        clip=True,
        force=False,
        verbose=False,
        nms_method=DEFAULT_NMS_METHOD,
        clip_order=DEFAULT_CLIP_ORDER,
    ):
        image_ids = list(image_ids)
        results = []
        total = len(image_ids)
        start = time.perf_counter()

        for i, image_id in enumerate(
            image_ids,
            start=1,
        ):
            detections = self.detect_image(
                image_id=image_id,
                categories=categories,
                threshold=threshold,
                use_nms=use_nms,
                nms_threshold=nms_threshold,
                clip=clip,
                force=force,
                verbose=verbose,
                nms_method=nms_method,
                clip_order=clip_order,
            )

            results.extend(detections)

            elapsed = (
                time.perf_counter() - start
            )

            print(
                f"[{i}/{total}] "
                f"{image_id}: "
                f"{len(detections)} detections "
                f"| elapsed={elapsed:.1f}s"
            )

        return results

# Compare detection results
def detection_signature(detections):
    return [
        (
            d.image_id,
            d.category,
            tuple(d.bbox),
            float(d.score),
            d.component,
            d.level,
        )
        for d in detections
    ]

# Test inference and caching
def test_detector():
    print("UNIFIED DPM DETECTOR TEST")

    detector = DPMDetector()
    image_id = TEST_IMAGE_ID
    categories = TEST_CATEGORIES

    # First pass: generate or load detections
    print("\nFIRST PASS")

    start = time.perf_counter()

    raw_first = detector.detect_image(
        image_id=image_id,
        categories=categories,
        use_nms=False,
        verbose=True,
    )

    first_time = (
        time.perf_counter() - start
    )

    print(f"\nTotal raw detections: {len(raw_first)}")
    print(f"First pass time: {first_time:.4f}s")

    # Second pass: load cached detection
    print("\nSECOND PASS: CACHE TEST")

    start = time.perf_counter()

    raw_second = detector.detect_image(
        image_id=image_id,
        categories=categories,
        use_nms=False,
        verbose=True,
    )

    second_time = (
        time.perf_counter() - start
    )

    print(f"\nTotal raw detections: {len(raw_second)}")
    print(f"Second pass time: {second_time:.4f}s")

    assert (
        detection_signature(raw_first)
        == detection_signature(raw_second)
    )
    print("Cache consistency test passed.")

    # Third pass: cached detections plus NMS
    print("\nTHIRD PASS: CACHE + NMS")

    kept = detector.detect_image(
        image_id=image_id,
        categories=categories,
        use_nms=True,
        nms_threshold=0.5,
        verbose=True,
    )

    raw_unclipped = detector.detect_image(
        image_id=image_id,
        categories=categories,
        use_nms=False,
        clip=False,
    )

    image = detector.dataset.load_image(image_id)

    expected = postprocess_detections(
        detections=raw_unclipped,
        image_shape=image.shape,
        use_nms=True,
        nms_threshold=0.5,
        nms_method="dpm",
        clip=True,
        clip_order="after_nms",
    )

    assert(
        detection_signature(kept)
        == detection_signature(expected)
    )

    print(f"\nRaw detections: {len(raw_first)}")
    print(f"After NMS: {len(kept)}")
    print("Cached NMS consistency test passed.")

    # Summary
    print("\nCATEGORY SUMMARY")

    print(
        f"{'Category':28s}"
        f"{'Raw':>8s}"
        f"{'NMS':>8s}"
    )

    for category in categories:
        raw_count = sum(
            d.category == category
            for d in raw_first
        )

        kept_count = sum(
            d.category == category
            for d in kept
        )

        print(
            f"{category:28s}"
            f"{raw_count:8d}"
            f"{kept_count:8d}"
        )

    print("\nCACHE DIRECTORY")

    print(detector.cache_dir)

    print("\n")
    print("ALL DETECTOR TESTS PASSED")
    print()
    print("Raw detections are cached.")
    print("NMS can be changed without rerunning DPM.")
    print("No contextual decoding was performed.")

# Command-line interface
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CLASSES,
        default=None,
    )

    parser.add_argument(
        "--all-categories",
        action="store_true",
    )

    parser.add_argument(
        "--objects-only",
        action="store_true",
    )

    parser.add_argument(
        "--phrases-only",
        action="store_true",
    )

    parser.add_argument(
        "--split",
        choices=["train", "test", "all"],
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--nms",
        action="store_true",
    )

    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    # Default command runs the short test
    if (
        args.image is None
        and args.split is None
    ):
        test_detector()
        return

    detector = DPMDetector()

    # Choose categories
    if args.categories is not None:
        categories = args.categories

    elif args.all_categories:
        categories = CLASSES

    elif args.objects_only:
        categories = OBJECT_CLASSES

    elif args.phrases_only:
        categories = PHRASE_CLASSES

    else:
        categories = TEST_CATEGORIES

    # Choose images
    if args.image is not None:
        image_ids = [args.image]

    else:
        image_ids = (
            detector.dataset.get_image_ids(
                args.split
            )
        )

    if args.limit is not None:
        image_ids = image_ids[:args.limit]

    print()
    print("DPM BATCH DETECTION")

    print(f"Images: {len(image_ids)}")
    print(f"Categories: {len(categories)}")
    print(f"Apply NMS: {args.nms}")

    detections = detector.detect_batch(
        image_ids=image_ids,
        categories=categories,
        threshold=args.threshold,
        use_nms=args.nms,
        nms_threshold=args.nms_threshold,
        force=args.force,
        verbose=True,
    )
    print("\n")

    print(
        f"Total returned detections: "
        f"{len(detections)}"
    )

    print(
        f"Raw cache directory: "
        f"{detector.cache_dir}"
    )

if __name__ == "__main__":
    main()
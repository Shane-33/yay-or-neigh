"""Run resumable CPU DPM inference over image/category pairs."""

# Keep numerical libraries from starting their own thread pools in every worker process.
# This matches the CPU multiprocessing benchmark settings.
import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

from config import CLASSES
from dataset import PhrasalDataset
from detector import CACHE_DIR, DPMDetector

_detector = None
_force = False

def init_worker(force):
    """Create one detector per process and reuse its loaded models."""
    global _detector, _force
    _detector = DPMDetector(use_cache=True)
    _force = force

def run_pair(task):
    """Infer and cache raw, un-clipped detections for one pair."""
    image_id, category = task
    start = time.perf_counter()
    detections = _detector.detect_category(
        image_id=image_id,
        category=category,
        threshold=None,
        clip=False,
        force=_force,
        verbose=False,
    )
    return len(detections), time.perf_counter() - start

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="train",
        help="Official image split to process (default: train).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process the first N IDs in the split. Increase this to extend a run.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CLASSES,
        default=CLASSES,
        help="Categories to run (default: all 25 DPM models).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="CPU worker processes (default: 12).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite matching cached detections.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")

    dataset = PhrasalDataset()
    image_ids = dataset.get_image_ids(split=args.split)
    if args.limit is not None:
        image_ids = image_ids[: args.limit]

    categories = list(dict.fromkeys(args.categories))
    tasks = [(image_id, category) for image_id in image_ids for category in categories]
    if not tasks:
        parser.error("No image/category tasks selected")

    print(f"Split: {args.split}; images: {len(image_ids)}; categories: {len(categories)}")
    print(f"Image/category pairs: {len(tasks)}; CPU workers: {args.workers}")
    print("Backend: CPU multiprocessing; NMS: off; cache: on")
    print(f"Raw detection cache: {CACHE_DIR}", flush=True)

    start = time.perf_counter()
    raw_count = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(args.force,),
    ) as pool:
        for done, (count, _elapsed) in enumerate(
            pool.map(run_pair, tasks, chunksize=1),
            start=1,
        ):
            raw_count += count
            if done == len(tasks) or done % 25 == 0:
                print(
                    f"[{done}/{len(tasks)}] completed; "
                    f"raw detections returned so far: {raw_count}",
                    flush=True,
                )

    wall_seconds = time.perf_counter() - start
    print(
        f"Complete: {len(image_ids)} images, {len(categories)} categories, "
        f"{raw_count} raw detections; wall time {wall_seconds / 3600:.2f} hours."
    )
    print("Rerun with a higher --limit (or no limit) to continue; valid cache entries are reused.")


if __name__ == "__main__":
    mp.freeze_support()
    main()

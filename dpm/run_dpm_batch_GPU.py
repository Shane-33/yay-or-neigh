"""Run resumable single-GPU DPM inference over image/category pairs."""

import argparse
import time

import torch

from config import CLASSES, RESULTS_DIR
from dataset import PhrasalDataset
from detector import DPMDetector
from dpm_inference_GPU import DPMInferenceGPU


GPU_CACHE_DIR = RESULTS_DIR / "detections" / "dpm_raw_GPU"
GPU_BACKEND_VERSION = 1


class DPMDetectorGPU(DPMDetector):
    """Use the CUDA scorer while retaining the validated detector cache."""

    def __init__(self, dataset=None, cache_dir=GPU_CACHE_DIR, device="cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable to this Python environment. Install a "
                "CUDA-enabled PyTorch build and check torch.cuda.is_available()."
            )

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The GPU batch runner requires a CUDA device.")
        if self.device.index is not None and self.device.index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device {self.device} is unavailable; "
                f"found {torch.cuda.device_count()} CUDA device(s)."
            )
        self.gpu_name = torch.cuda.get_device_name(self.device)

        super().__init__(dataset=dataset, cache_dir=cache_dir, use_cache=True)

    def get_model(self, category):
        if category not in CLASSES:
            raise ValueError(f"Unknown DPM category: {category}")

        if category not in self.models:
            self.models[category] = DPMInferenceGPU(
                category,
                device=self.device,
            )

        return self.models[category]

    def make_metadata(self, image_id, category, threshold, clip):
        metadata = super().make_metadata(
            image_id=image_id,
            category=category,
            threshold=threshold,
            clip=clip,
        )
        metadata.update(
            {
                "detector": "original_dpm_python_gpu",
                "gpu_backend_version": GPU_BACKEND_VERSION,
                "device": str(self.device),
                "gpu_name": self.gpu_name,
                "torch_version": torch.__version__,
            }
        )
        return metadata


def parse_args():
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
        help="Process only the first N IDs in the split; omit for all IDs.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CLASSES,
        default=CLASSES,
        help="DPM categories to process (default: all 25).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="CUDA device, for example cuda or cuda:0 (default: cuda).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite matching GPU cache entries.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.categories:
        parser.error("At least one category must be selected")
    return args


def main():
    args = parse_args()
    dataset = PhrasalDataset()
    image_ids = dataset.get_image_ids(split=args.split)
    if args.limit is not None:
        image_ids = image_ids[: args.limit]

    categories = list(dict.fromkeys(args.categories))
    tasks = [(image_id, category) for image_id in image_ids for category in categories]
    if not tasks:
        raise SystemExit("No image/category jobs selected.")

    detector = DPMDetectorGPU(dataset=dataset, device=args.device)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"GPU: {detector.gpu_name} ({detector.device})", flush=True)
    print(
        f"Split: {args.split}; images: {len(image_ids)}; "
        f"categories: {len(categories)}; pairs: {len(tasks)}",
        flush=True,
    )
    print("Backend: CUDA DPM scoring; HOG pyramid: CPU; NMS: off", flush=True)
    print(f"GPU raw cache: {GPU_CACHE_DIR}", flush=True)

    start = time.perf_counter()
    raw_count = 0
    for done, (image_id, category) in enumerate(tasks, start=1):
        detections = detector.detect_category(
            image_id=image_id,
            category=category,
            threshold=None,
            clip=False,
            force=args.force,
            verbose=False,
        )
        raw_count += len(detections)

        if done == len(tasks) or done % 25 == 0:
            print(
                f"[{done}/{len(tasks)}] completed; "
                f"raw detections returned so far: {raw_count}",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    print(
        f"Complete: {len(image_ids)} images, {len(categories)} categories, "
        f"{raw_count} raw detections returned; wall time {elapsed / 3600:.2f} hours.",
        flush=True,
    )
    print(
        "Rerun with a higher --limit (or no limit) to resume; "
        "valid GPU cache entries are reused.",
        flush=True,
    )


if __name__ == "__main__":
    main()

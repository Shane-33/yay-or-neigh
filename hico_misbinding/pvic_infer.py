"""Cache official PViC-DETR-R50 output and immutable DETR candidates."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch
import torchvision
from PIL import Image
from torchvision.ops import batched_nms


def build_pvic(source, checkpoint, manifest, device):
    sys.path.insert(0, str(source.resolve()))
    # The upstream file eagerly imports the deformable CUDA model, which is not used by DETR-R50.
    advanced = ModuleType("h_detr.models")

    def unavailable(*args, **kwargs):
        raise RuntimeError("This runner supports the base DETR-R50 checkpoint only.")

    advanced.build_model = unavailable
    with patch.dict(sys.modules, {"h_detr.models": advanced}):
        from pvic import build_detector
    from configs import base_detector_args
    from detr.datasets import transforms as transforms

    config = base_detector_args().parse_args([])
    vars(config).update(detector="base", device=device, raw_lambda=2.8, num_verbs=117,
                        kv_src="C5", repr_dim=384, triplet_enc_layers=1, triplet_dec_layers=2,
                        alpha=0.5, gamma=0.1, box_score_thresh=0.05, min_instances=3, max_instances=15)
    object_verbs = [[] for _ in manifest["object_labels"]]
    for _, obj, verb in manifest["correspondence"]:
        object_verbs[obj].append(verb)
    # The full checkpoint already contains the backbone. Avoid a redundant initializer download.
    resnet50 = torchvision.models.resnet50

    def build_uninitialized_resnet(*, pretrained, **kwargs):
        return resnet50(weights=None, **kwargs)

    with patch.object(torchvision.models, "resnet50", build_uninitialized_resnet):
        model = build_detector(config, object_verbs)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    transform = transforms.Compose([
        transforms.RandomResize([800], max_size=1333),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model.eval().to(device), transform


def run_image(model, transform, scene, path, device):
    capture = {}

    def capture_raw(_, args, result):
        capture["raw"] = result[0]

    def capture_regions(_, args):
        capture["regions"] = args[0][0]

    def capture_verbs(_, args, result):
        capture["verbs"] = result[-1]

    with Image.open(path) as img:
        image, _ = transform(img.convert("RGB"), None)
    image = image.to(device)
    rh, rw = image.shape[-2:]
    hooks = [model.postprocessor.register_forward_hook(capture_raw),
             model.ho_matcher.register_forward_pre_hook(capture_regions),
             model.binary_classifier.register_forward_hook(capture_verbs)]
    try:
        detections = model([image])[0]
    finally:
        for hook in hooks:
            hook.remove()
    raw = capture["raw"]
    labels = raw["labels"]
    scores = raw["scores"]
    nms = batched_nms(raw["boxes"], scores, labels, 0.5)
    bounds = raw["boxes"].clone()
    bounds[:, 0::2].clamp_(0, rw)
    bounds[:, 1::2].clamp_(0, rh)
    valid = (bounds[:, 2] > bounds[:, 0]) & (bounds[:, 3] > bounds[:, 1])
    regions = capture["regions"]
    mapping = []
    for box, label, score in zip(regions["boxes"], regions["labels"], regions["scores"], strict=True):
        matched = (bounds[nms] == box).all(dim=1) & (labels[nms] == label) & (scores[nms] == score)
        indices = nms[matched]
        if len(indices) != 1:
            raise ValueError(f"PViC region did not map uniquely to a frozen DETR query for {scene['image_id']}")
        mapping.append(indices[0].item())
    ratios = torch.tensor([scene["width"] / rw, scene["height"] / rh] * 2, device=device)
    boxes = (bounds * ratios).tolist()
    score_values, label_values = scores.tolist(), labels.tolist()
    allowed = {q for q in nms.tolist() if valid[q] and score_values[q] >= 0.01}
    candidates = [{"id": q, "box": boxes[q], "label": label_values[q], "score": score_values[q],
                   "pvic_region": q in mapping} for q in sorted(allowed)]
    interactions = []
    for pair, verb, score, pair_index in zip(detections["pairing"].tolist(), detections["labels"].tolist(),
                                                detections["scores"].tolist(), detections["x"].tolist(), strict=True):
        human, obj = (mapping[q] for q in pair)
        if score >= 0.005 and human in allowed and obj in allowed:
            confidence = capture["verbs"][pair_index, verb].sigmoid().item()
            interactions.append([human, obj, verb, score, confidence])
    return {"image_id": scene["image_id"], "candidates": candidates, "pvic_relations": interactions}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    official_annotations = args.source / "hicodet/instances_test2015.json"
    if hashlib.sha256(official_annotations.read_bytes()).hexdigest() != manifest["annotation_sha256"]:
        raise ValueError("Use instances_test2015.json from the pinned PViC HICO-DET submodule")
    if manifest["object_labels"][0] != "person":
        raise ValueError("The PViC checkpoint uses person as detector class 0")
    args.output.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = {"checkpoint_sha256": checkpoint_hash, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "source_revision": subprocess.check_output(["git", "-C", args.source, "rev-parse", "HEAD"], text=True).strip(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "device": args.device,
            "candidate_columns": ["id", "box", "label", "score", "pvic_region"],
            "relation_columns": ["human_id", "object_id", "verb_id", "pvic_score", "verb_probability"]}
    output_path = args.output / "inference.jsonl"
    meta_path = args.output / "inference_meta.json"
    done = set()
    if output_path.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise ValueError("The output cache belongs to a different checkpoint or manifest")
        with output_path.open() as lines:
            done = {json.loads(line)["image_id"] for line in lines if line.strip()}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    model, transform = build_pvic(args.source, args.checkpoint, manifest, args.device)
    with torch.inference_mode(), output_path.open("a") as stream:
        for index, scene in enumerate(manifest["images"][:args.limit], 1):
            if scene["image_id"] in done:
                continue
            result = run_image(model, transform, scene, args.data / "images" / scene["filename"], args.device)
            stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            print(f"{index:02}/{len(manifest['images'])} {scene['image_id']} | {len(result['candidates'])} objects | "
                  f"{len(result['pvic_relations'])} edge predictions", flush=True)


if __name__ == "__main__":
    main()

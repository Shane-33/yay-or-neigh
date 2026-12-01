"""Select a deterministic HICO-DET test pilot and extract its original images."""

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def build_scene(data, index):
    width, height = data["size"][index]
    annotation = data["annotation"][index]
    objects = []

    def instance(box, label):
        # HICO XML/Matlab corner coordinates become zero-based pixel edges.
        a, b, c, d = box
        box = [max(0, a - 1), max(0, b - 1), min(width, c), min(height, d)]
        if box[0] >= box[2] or box[1] >= box[3]:
            return None
        overlaps = [(iou(box, obj["box"]), k) for k, obj in enumerate(objects) if obj["label"] == label]
        overlap, match = max(overlaps, default=(0, None))
        if overlap >= 0.70:
            return match
        objects.append({"label": label, "box": box})
        return len(objects) - 1

    relations = set()
    person_label = data["objects"].index("person")
    for human, obj, label, verb in zip(annotation["boxes_h"], annotation["boxes_o"], annotation["object"], annotation["verb"], strict=True):
        subject = instance(human, person_label)
        target = instance(obj, label)
        if subject is not None and target is not None and subject != target:
            relations.add((subject, target, verb))
    positive = [r for r in relations if data["verbs"][r[2]] != "no_interaction"]
    if len({r[0] for r in positive}) < 2:
        return None
    by_object = defaultdict(set)
    for human, obj, _ in positive:
        by_object[obj].add(human)
    shared = any(len(humans) >= 2 for humans in by_object.values())
    filename = data["filenames"][index]
    return {"image_id": Path(filename).stem, "filename": filename, "width": width, "height": height,
            "group": "shared_partner" if shared else "separate_partners", "objects": objects,
            "relations": sorted(relations), "source_index": index}


def select(data, size, seed):
    pools = defaultdict(list)
    for index in range(len(data["filenames"])):
        scene = build_scene(data, index)
        if scene is not None:
            pools[scene["group"]].append(scene)
    rng = random.Random(seed)
    chosen = []
    for group in ("shared_partner", "separate_partners"):
        picked = rng.sample(pools[group], size // 2)
        chosen.extend(sorted(picked, key=lambda scene: scene["image_id"]))
    return chosen, {key: len(value) for key, value in pools.items()}


def extract_images(parquet_dir, chosen, output):
    from PIL import Image
    from pyarrow.parquet import ParquetFile

    remaining = {item["filename"]: item for item in chosen}
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for shard in sorted(parquet_dir.glob("test-*.parquet")):
        parquet = ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            names = parquet.read_row_group(group, ["file_name"])["file_name"].to_pylist()
            if not remaining.keys() & set(names):
                continue
            pictures = parquet.read_row_group(group, ["image"])["image"]
            for index, name in enumerate(names):
                if name not in remaining:
                    continue
                item = remaining.pop(name)
                content = pictures[index].as_py()["bytes"]
                with Image.open(io.BytesIO(content)) as image:
                    if image.size != (item["width"], item["height"]):
                        raise ValueError(f"Image sizes disagree for {name}: {image.size}")
                    image.verify()
                (image_dir / name).write_bytes(content)
                item["image_sha256"] = hashlib.sha256(content).hexdigest()
                item["image_shard"] = shard.name
    if remaining:
        raise ValueError(f"{len(remaining)} images missing: {list(remaining)[:5]}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("annotations", type=Path)
    cli.add_argument("parquet_dir", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--count", type=int, default=96, choices=range(50, 101, 2))
    cli.add_argument("--seed", default=543, type=int)
    cli.add_argument("--review-exclusions", type=Path)
    args = cli.parse_args()
    data = json.loads(args.annotations.read_text())
    chosen, pool_counts = select(data, args.count, args.seed)
    exclusions = json.loads(args.review_exclusions.read_text()) if args.review_exclusions else {}
    if not set(exclusions) <= {s["image_id"] for s in chosen}:
        raise ValueError("Review exclusions must refer to images selected by this seed and draw size")
    chosen = [scene for scene in chosen if scene["image_id"] not in exclusions]
    extract_images(args.parquet_dir, chosen, args.output)
    manifest = {"split": "HICO-DET test2015", "selection_seed": args.seed, "initial_draw": args.count,
                "pool_counts": pool_counts, "review_exclusions": exclusions,
                "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                "annotation_source": "https://github.com/fredzzhang/hicodet/blob/047bbdc0dcd7d5caf0d90634b465001d92a4df9d/instances_test2015.json",
                "image_source": "https://huggingface.co/datasets/maelic/HICO-DET-coco-format",
                "object_labels": data["objects"], "verb_labels": data["verbs"],
                "correspondence": data["correspondence"], "images": chosen}
    path = args.output / "manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    print(f"Verified and extracted {len(chosen)} images from pools {pool_counts}.")


if __name__ == "__main__":
    main()

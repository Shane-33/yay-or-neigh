"""Cache frozen detector predictions on CPU with per-image resumability."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageFile
from torchvision.models import detection
from torchvision.ops import clip_boxes_to_image
from torchvision.transforms.functional import pil_to_tensor

from data import OBJECTS, PHRASES


DETECTORS = {
    'r50': (detection.fasterrcnn_resnet50_fpn, detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    'mobile': (detection.fasterrcnn_mobilenet_v3_large_320_fpn,
               detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1),
}


def load_object_model(kind, weights, size, labels=OBJECTS, max_size=704):
    load, weight = DETECTORS[kind]
    source = weights / 'checkpoints' / weight.url.rsplit('/', 1)[-1]
    if not source.is_file():
        raise FileNotFoundError(source)
    torch.hub.set_dir(str(weights))
    model = load(weights=weight, min_size=size, max_size=max_size).eval()
    categories = weight.meta['categories']
    return model, {label: categories.index(label) for label in labels}


def tensor(image):
    return pil_to_tensor(image).to(dtype=torch.float32).div_(255)


def open_benchmark_image(path):
    try:
        with Image.open(path) as source:
            return source.convert('RGB'), False
    except OSError as exc:
        if 'image file is truncated' not in str(exc):
            raise
        # Preserve the official image ID and record Pillow's truncated JPEG recovery.
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(path) as source:
                return source.convert('RGB'), True
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous


def scaled_boxes(boxes, resized, original):
    h, w = resized
    ow, oh = original
    result = clip_boxes_to_image(boxes, resized) * boxes.new_tensor([ow / w, oh / h, ow / w, oh / h])
    return clip_boxes_to_image(result, (oh, ow))


def object_predict(model, labels, image):
    batch, _ = model.transform([tensor(image)], None)
    features = model.backbone(batch.tensors)
    proposals, _ = model.rpn(batch, features, None)
    region = model.roi_heads.box_roi_pool(features, proposals, batch.image_sizes)
    logits, regions = model.roi_heads.box_predictor(model.roi_heads.box_head(region))
    decoded = model.roi_heads.box_coder.decode(regions, proposals)
    probabilities = logits.softmax(-1)
    rows = []
    for label, cid in labels.items():
        scores = probabilities[:, cid]
        keep = torch.nonzero(scores >= 0.01).flatten()
        keep = keep[torch.argsort(scores[keep], descending=True, stable=True)[:160]]
        boxes = scaled_boxes(decoded[keep, cid], batch.image_sizes[0], image.size)
        for box, score in zip(boxes.tolist(), scores[keep].tolist(), strict=True):
            if box[2] > box[0] + 1e-2 and box[3] > box[1] + 1e-2:
                rows.append([label, box, score])
    return rows


def make_grounding(weights, size, device, max_size=640):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    source = weights / 'grounding-dino-tiny'
    processor = AutoProcessor.from_pretrained(source, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        source, local_files_only=True, disable_custom_kernels=True).eval().to(device)
    processor.image_processor.size = {'shortest_edge': size, 'longest_edge': max_size}
    return processor, model


def phrase_predict(processor, model, image):
    # Batch the two independently tokenized prompts with the same visual input.
    prompts = [p.replace('_', ' ') + '.' for p in PHRASES]
    inputs = processor(images=[image, image], text=prompts, padding=True, return_tensors='pt')
    prediction = model(**inputs.to(model.device))
    if model.device.type != 'cpu':
        prediction.logits = prediction.logits.cpu()
        prediction.pred_boxes = prediction.pred_boxes.cpu()
        inputs = inputs.to('cpu')
    result = processor.post_process_grounded_object_detection(
        prediction, inputs.input_ids, threshold=0.05, text_threshold=0.25,
        target_sizes=[(image.height, image.width)] * len(prompts))
    verb = processor.tokenizer.convert_tokens_to_ids('riding')
    rows = []
    for idx, (label, group) in enumerate(zip(PHRASES, result, strict=True)):
        tokens = inputs.input_ids[idx] == verb
        logits = prediction.logits[idx].sigmoid()
        valid = logits.max(dim=-1).values > 0.05
        action_score = logits[valid, :tokens.numel()][:, tokens].max(dim=1).values
        order = torch.argsort(group['scores'], descending=True, stable=True)[:40].tolist()
        boxes = clip_boxes_to_image(group['boxes'], (image.height, image.width))
        for k in order:
            box = boxes[k].tolist()
            if box[2] > box[0] and box[3] > box[1]:
                rows.append([label, box, group['scores'][k].item(), group['text_labels'][k], action_score[k].item()])
    return rows


def run(args):
    torch.set_num_threads(args.threads)
    manifest_path = args.dataset / 'manifest.json'
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    scenes = [r if 'id' in r else {**r, 'id': r['image_id'], 'file': r['filename']}
              for r in manifest['images'] if r.get('infer', True)]
    size = args.size or (384 if args.detector == 'phrase' else 400)
    max_size = args.max_size or (640 if args.detector == 'phrase' else 704)
    meta = {'detector': args.detector, 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'short_edge': size, 'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'max_edge': max_size}
    if args.device != 'cpu':
        if args.detector != 'phrase' or not torch.backends.mps.is_available():
            raise ValueError('MPS requires an available Apple GPU and the phrase detector')
        meta['device'] = args.device
    index_path = args.output.with_suffix('.meta.json')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        if json.loads(index_path.read_text()) != meta:
            raise ValueError(f'Cache settings changed for {args.output}')
        with args.output.open() as stream:
            done = {json.loads(line)['id'] for line in stream}
    pending = [r for r in scenes if r['id'] not in done][:args.limit]
    if not pending:
        return
    index_path.write_text(json.dumps(meta, indent=2) + '\n')
    if args.detector == 'phrase':
        processor, model = make_grounding(args.weights, size, args.device, max_size)

        def predict(image):
            return phrase_predict(processor, model, image)
    else:
        model, labels = load_object_model(args.detector, args.weights, size, manifest.get('detector_labels', OBJECTS), max_size)

        def predict(image):
            return object_predict(model, labels, image)
    start = time.monotonic()
    with torch.inference_mode(), args.output.open('a') as stream:
        for i, item in enumerate(pending, 1):
            image, recovered = open_benchmark_image(args.dataset / 'images' / item['file'])
            if image.size != (item['width'], item['height']):
                raise ValueError(f'Size disagreement for {item["id"]}: {image.size} vs annotation')
            predictions = predict(image)
            row = {'id': item['id'], 'pred': predictions}
            if recovered:
                row['jpeg_recovery'] = True
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            stream.flush()
            if i == 1 or i % 25 == 0 or i == len(pending):
                print(f'{args.detector}: {i + len(done)}/{len(scenes)} | {(time.monotonic() - start) / i:.2f}s/image', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('detector', choices=(*DETECTORS, 'phrase'))
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', type=int, help='short edge (default 400 objects, 384 phrases)')
    parser.add_argument('--max-size', type=int, help='long edge (default 704 objects, 640 phrases)')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()

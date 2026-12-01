"""Cache extra detectors on the UIUC images, in the same row format as infer.py.

Object detectors write rows [label, box_xyxy, score]:
  ultralytics:<weights file>   e.g. ultralytics:yolo11n.pt or ultralytics:rtdetr-l.pt
  hf:<model id>                e.g. hf:ustc-community/dfine-xlarge-coco
The phrase detector writes rows [phrase, box_xyxy, score, query_text, score]:
  owlv2:<model id>             e.g. owlv2:google/owlv2-base-patch16-ensemble

Boxes are in original-image pixels. A stopped run resumes where it left off.
Example:
  python infer_extra.py ultralytics:../weights_local/yolo11n.pt data/uiuc results/uiuc/yolo11n.jsonl
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from data import OBJECTS, PHRASES
from infer import open_benchmark_image

ALIASES = {'sofa': 'couch', 'motorbike': 'motorcycle', 'diningtable': 'dining table', 'tvmonitor': 'tv'}


def pick_device(requested):
    if requested != 'auto':
        return requested
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def clip(box, image):
    x1, y1, x2, y2 = box
    return [min(max(0.0, x1), image.width), min(max(0.0, y1), image.height),
            min(max(0.0, x2), image.width), min(max(0.0, y2), image.height)]


def ultralytics_predictor(weights, device, imgsz):
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if 'rtdetr' in Path(weights).name.lower() else YOLO)(weights)
    names = model.names

    def predict(image):
        result = model.predict(image, conf=0.01, iou=0.7, max_det=300, imgsz=imgsz, device=device, verbose=False)[0]
        rows = []
        boxes = result.boxes
        for box, score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), strict=True):
            label = ALIASES.get(names[cls], names[cls])
            box = clip(box, image)
            if label in OBJECTS and box[2] > box[0] + 1e-2 and box[3] > box[1] + 1e-2:
                rows.append([label, box, float(score)])
        return rows

    return predict, {'model': Path(weights).name, 'imgsz': imgsz, 'conf': 0.01, 'nms_iou': 0.7, 'max_det': 300}


def hf_predictor(model_id, device):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForObjectDetection.from_pretrained(model_id).eval().to(device)
    id2label = model.config.id2label

    def predict(image):
        inputs = processor(images=image, return_tensors='pt').to(device)
        outputs = model(**inputs)
        outputs.logits, outputs.pred_boxes = outputs.logits.float().cpu(), outputs.pred_boxes.float().cpu()
        result = processor.post_process_object_detection(outputs, threshold=0.01,
                                                         target_sizes=[(image.height, image.width)])[0]
        rows = []
        for score, label, box in zip(result['scores'].tolist(), result['labels'].tolist(), result['boxes'].tolist(),
                                     strict=True):
            name = ALIASES.get(id2label[label], id2label[label])
            box = clip(box, image)
            if name in OBJECTS and box[2] > box[0] + 1e-2 and box[3] > box[1] + 1e-2:
                rows.append([name, box, float(score)])
        return rows

    return predict, {'model': model_id, 'threshold': 0.01}


def owlv2_predictor(model_id, device):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).eval().to(device)
    queries = [f"a photo of a {p.replace('_', ' ')}" for p in PHRASES]

    def predict(image):
        inputs = processor(text=[queries], images=image, return_tensors='pt').to(device)
        outputs = model(**inputs)
        outputs.logits, outputs.pred_boxes = outputs.logits.float().cpu(), outputs.pred_boxes.float().cpu()
        # OWLv2 pads the image to a square before predicting, so boxes are relative to that square.
        side = max(image.width, image.height)
        result = processor.image_processor.post_process_object_detection(outputs, threshold=0.01,
                                                                         target_sizes=[(side, side)])[0]
        rows = []
        for q, phrase in enumerate(PHRASES):
            picked = sorted(((s, b) for s, l, b in zip(result['scores'].tolist(), result['labels'].tolist(),
                                                      result['boxes'].tolist(), strict=True) if l == q),
                            key=lambda r: -r[0])[:40]
            for score, box in picked:
                box = clip(box, image)
                if box[2] > box[0] and box[3] > box[1]:
                    rows.append([phrase, box, float(score), queries[q], float(score)])
        return rows

    return predict, {'model': model_id, 'queries': queries, 'threshold': 0.01, 'top_per_phrase': 40}


def run(args):
    torch.set_num_threads(args.threads)
    kind, _, source = args.model.partition(':')
    device = pick_device(args.device)
    raw = (args.dataset / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    scenes = [r for r in manifest['images'] if r.get('infer', True)]
    if kind == 'ultralytics':
        predict, settings = ultralytics_predictor(source, device, args.imgsz)
    elif kind == 'hf':
        predict, settings = hf_predictor(source, device)
    elif kind == 'owlv2':
        predict, settings = owlv2_predictor(source, device)
    else:
        raise ValueError(f'Unknown model kind {kind!r}')
    meta = {'detector': kind, **settings, 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'torch': torch.__version__}
    meta_path = args.output.with_suffix('.meta.json')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise ValueError(f'Cache settings changed for {args.output}; use a new output file')
        with args.output.open() as stream:
            done = {json.loads(line)['id'] for line in stream if line.strip()}
    pending = [r for r in scenes if r['id'] not in done][:args.limit]
    if not pending:
        print(f'{args.output.name}: already complete', flush=True)
        return
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    start = time.monotonic()
    with torch.inference_mode(), args.output.open('a') as stream:
        for i, item in enumerate(pending, 1):
            image, recovered = open_benchmark_image(args.dataset / 'images' / item['file'])
            if image.size != (item['width'], item['height']):
                raise ValueError(f'Size disagreement for {item["id"]}')
            row = {'id': item['id'], 'pred': predict(image)}
            if recovered:
                row['jpeg_recovery'] = True
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            stream.flush()
            if i == 1 or i % 100 == 0 or i == len(pending):
                print(f'{args.output.name}: {i + len(done)}/{len(scenes)} | '
                      f'{(time.monotonic() - start) / i:.2f}s/image on {device}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model')
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='auto', help='auto, cpu, mps or cuda')
    parser.add_argument('--imgsz', type=int, default=640, help='Ultralytics input size')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int)
    run(parser.parse_args())


if __name__ == '__main__':
    main()

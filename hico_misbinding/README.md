# HICO-DET relation misassignment pilot

This experiment tests how a relation message affects object detection when it is attached to the wrong person or object. See [results](results/SUMMARY.md) for the three-condition comparison and frame-by-frame review.

## Sample and inference

The initial draw used the HICO-DET `test2015` annotations pinned by PViC, with seed 543 and 48 images each from the shared-partner and separate-partner pools. Each image needed at least two annotated actors in positive interactions. The visual review removed 27 images where overlapping labels, a motion composite, or distance made distinct actors uncertain. The final set has 69 images. `data/manifest.json` records the original filenames, source file, annotation IDs, and JPEG hashes. `review_exclusions.json` records each decision. The JPEG bytes came from the [HICO-DET test image mirror](https://huggingface.co/datasets/maelic/HICO-DET-coco-format) and were checked against the annotation dimensions.

The run used the [authors’ PViC-DETR-R50 model](https://github.com/fredzzhang/pvic) and its [released HICO-DET checkpoint](https://drive.google.com/file/d/12ow476JpjrRNGMRd1f2DN_YJTOqtaOly/view). The checkpoint's SHA-256 is `e2a56a094c1f00bb73d8607aa7ccdcc37147e7d484511145c60a47f027f98054`. It loaded strictly with its native test preprocessing and ran on CPU. The pinned HICO annotations use the same category ordering as this checkpoint. `inference.jsonl` contains the embedded DETR boxes, original confidence scores, and PViC relation predictions for the same instances. The detector applies classwise NMS at IoU 0.50 using only original scores, then freezes that set above score 0.01 in every arm.

## Intervention and evaluation

For an eligible image, the source is the highest-ranking usable PViC relation with official triplet score at least 0.02, the published verb, and both boxes matching the same annotated relation at IoU at least 0.50. The wrong arm replaces exactly one endpoint with a same-class PViC proposal. To avoid simply choosing a fragment of the original endpoint, a replacement must have less than 0.30 IoU and less than 80% overlap of the smaller box with the original endpoint’s annotation. A replacement is rejected if any overlapping annotated pair supports the same verb. Prefer the replacement with the highest available model score for that alternative, then the closest raw detection score. A recorded alternative score of zero means the edge was absent from the cache at its 0.005 floor. Images with no eligible intervention contribute identical detections in all arms.

- **No relation** uses the frozen scores.
- **Correct pair** applies the PViC verb-head probability `r` to both endpoints of the verified source pair. At each recipient the updated score is `sigmoid(logit(s) + 2r)`.
- **Wrong pair** uses the exact same `r` and scoring rule. One endpoint is redirected and the other endpoint is unchanged.

At each operating point, class-matched predictions and annotated objects are assigned one-to-one at IoU at least 0.50, maximizing matches first. Only object classes annotated in that image are scored. Missed annotated objects are FN and retained unmatched candidates are annotation-level FP. HICO-DET annotation is interaction-centric, so apparent FP can include genuinely visible instances without HICO boxes. The primary operating point is 0.50. The sensitivity runs vary the threshold, use the official PViC triplet score in place of the verb-head probability, or hold each image-and-class budget to its baseline detection count at 0.50. Error differences are paired by image. The pilot estimates the effect of forced reassignment for this decoder and sample.

## Reproduce

The `data/` and `results/` directories already include the selected images and inference cache. To recalculate the outcome from the cache with Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python evaluate.py data/manifest.json results
.venv/bin/python render_review.py data results
```

To rerun inference, check out [PViC revision `35dd43a`](https://github.com/fredzzhang/pvic/tree/35dd43aaf23247e631f9300b46df3bb7d163dc02), then initialize its `detr` and `hicodet` submodules. Use the released checkpoint above. The runner uses the upstream base DETR model path and bypasses two unused initializers that expect additional CUDA code or weights. For a fresh run use an empty output directory.

```sh
.venv/bin/python pvic_infer.py /path/to/pvic /path/to/pvic-detr-r50-hicodet.pth data fresh_results
.venv/bin/python evaluate.py data/manifest.json fresh_results
```

To rebuild the dataset, obtain the four `test-*-of-00004.parquet` files from the image mirror and use the pinned HICO annotation file with `prepare.py --review-exclusions review_exclusions.json`. `../experiments/fetch_data.py extract hico-pilot <folder of parquet shards>` restores the exact images by SHA-256.

## Result files

- `inference.jsonl` and `inference_meta.json` contain the original detections, relation scores, and checkpoint provenance.
- `interventions.jsonl` lists the exact candidate IDs in each correct and wrong edge and the surviving candidate and error IDs in each arm.
- `metrics.json` contains the aggregate and sensitivity results.
- `changed_errors.csv`, `changed_cases.jpg`, and `manual_review.csv` record all changed primary cases and the visual audit.

# Yay or Neigh? · Experiments

The project uses frozen object and relation detectors. Fitting the layouts, score calibrators, and 16-hidden-unit gates runs on CPU. Grounding DINO inference used Apple MPS. The official PViC, Faster R-CNN models, and ROI ablations ran on CPU.

This folder holds the evaluation code, manifests and frozen outputs. Benchmark images, rendered per-candidate images and model weights are not included; `fetch_data.py` rebuilds the images from the official sources and `../reproduce.sh weights` downloads the weights. Evaluations that read only the caches run without them.

## Protocol

The UIUC Phrasal archive provides the same 1,544 test images for the two riding categories. A seeded 140-image fit and 60-image validation subset was drawn from the official 1,434 training images. The remaining 1,234 training images contributed annotation-only geometry and co-occurrence statistics. The exact training/test SHA-256 intersection was empty. The two image lists contain 263 horse-riding and 66 bicycle-riding positives. The geometry recognizer uses positive riding and annotated next-to examples. A test image with a truncated JPEG retains its official ID and the decoder recovery is marked in the caches.

ResNet-50 FPN and the MobileNetV3-Large 320 FPN checkpoints use the same 400-pixel short edge and 704-pixel maximum in the UIUC comparison. VOC 2007 uses the MobileNet 320-pixel setting. Grounding DINO Tiny used a 384-pixel short edge and 640-pixel maximum, fixed across partitions and both prompts. The two prompts are separate text-image pairs batched in one call. The default score is the largest token score. The action-token diagnostic uses the `riding` token score on the same retained queries.

The object cache exposes labeled decoded regions before ROI NMS. It keeps the highest 160 scores per class at a 0.01 floor. B0 and B1 take the same candidates and cap at 30 per class, using IoU 0.50 hard NMS and Gaussian Soft-NMS respectively. B2 predicts component boxes using learned offsets inside the phrase box. B3 scores assembled detections using riding and next-to layout statistics. B4 learns a DPM-style image-level context score from per-class maxima. B5 learns to use a smoothed annotation co-occurrence prior via NPMI. B6 is a modern adaptation of the original visual-phrase decoding idea. It uses phrase-derived component compatibility on the object side and assembled-pair overlap on the phrase side. B7 uses the same learned relation adjustment with its gate fixed at one. B8 would retrain a detector on augmented data and falls outside the frozen-detector scope. [Visual Phrases paper](https://vision.cs.uiuc.edu/phrasal/)

The CPU gate learns to scale the B6-minus-B4 logit adjustment. Features describe the candidate, context score, spatial agreement, size and crowding. Validation BCE chooses the epoch. Blur and mean-fill CCA variants include local ROI evidence where measured. They use the non-CCA gate on all other candidates. Because the CCA image plan is a diagnostic subset of riding and next-to images, full-test results for the gate without CCA are the settings that can be applied uniformly without a diagnostic subset plan. The alternative-source ablation uses composed proposals for relational evidence. The candidate oracle uses reference labels and measures optimistic headroom. The propose-and-verify experiment tests a separate candidate-expansion arm using a local ROI threshold selected on validation images.

CCA keeps coordinates and candidate labels fixed. It compares a full-image ROI pass, a protected candidate plus blurred or mean-filled surround, annotation-associated partner masking, and a translated same-area same-shape background patch when one fits. Candidate selection includes a high-confidence probe and a probe near score 0.50. Partner masks require a matching annotated role and leave the target rectangle unchanged. A separate target-occlusion check masks the same central band in both partner conditions. The scores in both conditions use the same person box.

Held-out image AP uses all-points interpolation at IoU 0.50. Difficult annotations are ignored. The evaluation also includes recall at 80% precision, equal-count-bin calibration error, TIDE error decomposition, COCO-style IoU sweep on the UIUC categories, and image-paired error changes with 2,000 bootstrap replicates. Context flips at a fixed score 0.50 compare each method on the same frozen boxes. VOC and UIUC do not provide useful true per-instance occlusion flags in these archive copies. VOC provides usable truncation flags. UIUC's present truncation flags are all set, so the report gives a separate synthetic occlusion comparison and the exact field-coverage audit.

## Cached results

| Location | Contents |
|---|---|
| `data/*/manifest.json` | Frozen frame IDs, annotation geometry, splits, image hashes and source metadata. |
| `data/cca-rendered/` | LaMa-edited images written by `cca_inpaint.py` and `cca_threshold.py` (not committed; regenerated by `../reproduce.sh ablations`). |
| `results/uiuc/` | Before-NMS object caches, phrase queries, local score probes, fitted parameters, AP/ROC diagnostics, context flips and the detector-strength sweep. |
| `results/voc2007/` | All 4,952 test predictions, an eight-category result table and UIUC overlap audit. |
| `results/hico/` | Fresh 160-image subset with PViC paired output, interventions, error changes, R50 pixel probes and native pair AP for supported classes. |
| `results/unrel/` | 367 aligned frames with unusual noun relations, frozen predictions, and transferred rescoring metrics. |
| `results/coco_ooc/` | 32 inserted-object frames across four supported categories with focal-object recall. |
| `results/contextshift/` | 64 original/gray pairs with identical reference geometry and paired object-detection metrics. |
| `results/vcoco/` | 96 frames from the test split evaluated with HICO-trained PViC and the UIUC geometry baseline. |
| `results/ocd/` | 120 class-balanced synthetic frames with focal-object recall for normal versus altered gravity. |

HICO evaluation covers the positive triplet classes present in the subset. The existing 69-image pilot and all its screened source IDs were excluded from the new draw. Unmatched HICO boxes use the interaction annotation protocol. The V-COCO evaluation is a two-role transfer diagnostic, scored on union boxes. The UnRel analysis uses its available annotated vocabulary as a stress test and does not imply exhaustive generic-object annotation.

## Reproduce from the cached inputs

`../reproduce.sh` runs every command below in order (`bash reproduce.sh` for the cache-only evaluation). To run them by hand, work from `experiments` in a Python 3.12 environment with `requirements.txt` installed. `WEIGHTS` points to the folder holding `checkpoints/` and `grounding-dino-tiny/` (by default `../weights`, filled by `bash reproduce.sh weights`).

```sh
python experiment.py uiuc data/uiuc results/uiuc results/uiuc/r50_analysis --visualize
python experiment.py uiuc data/uiuc results/uiuc results/uiuc/mobile_analysis --detector mobile
python experiment.py stress data/voc2007-test results/voc2007/mobile.jsonl results/voc2007
python experiment.py stress data/unrel results/unrel/r50.jsonl results/unrel \
  --fit results/uiuc/r50_analysis/fitted_parameters.json --phrase results/unrel/phrase-mps.jsonl
python ../hico_misbinding/evaluate.py data/hico/manifest.json results/hico
python hico_extension.py data/hico results/hico data/uiuc
python hico_gate.py ../hico_misbinding/data/manifest.json ../hico_misbinding/results \
  data/hico/manifest.json results/hico results/hico/gate_metrics.json
python external.py eval data/contextshift results/contextshift/r50.jsonl results/contextshift/metrics.json
python external.py eval data/coco_ooc results/coco_ooc/r50.jsonl results/coco_ooc/metrics.json
python vcoco_transfer.py eval data/vcoco results/vcoco/inference.jsonl data/uiuc/manifest.json results/vcoco/metrics.json
python ocd.py eval data/ocd results/ocd/r50.jsonl results/ocd/metrics.json
python propose_verify_v2.py data/uiuc results/uiuc "$WEIGHTS" results/uiuc/r50_analysis
python examples.py data/uiuc results/uiuc "$WEIGHTS" results/uiuc/r50_analysis
```

Use `infer.py --help` and `cca.py --help` to recreate frozen caches. For example `python infer.py r50 data/uiuc "$WEIGHTS" results/uiuc/r50.jsonl --threads 3` resumes the R50 image cache. To recreate the recorded phrase cache use `PYTORCH_ENABLE_MPS_FALLBACK=1 python infer.py phrase data/uiuc "$WEIGHTS" results/uiuc/phrase-mps.jsonl --device mps --threads 3`. The same model can use `--device cpu` with a fresh cache file. Dataset manifests preserve the split and exact source image list. The torchvision Release COCO V1 weights and the PViC checkpoint are identified in the result metadata or prior pilot documentation.

`cca.py --export-variants DIR` renders the gray-fill variants from the cached geometry without loading a model; `cca_inpaint.py --render DIR` and `cca_threshold.py --render DIR` save the LaMa-edited images.

For team handoff, object predictions are `[category, bbox_xyxy, score]` in each `pred` array, with the stable row number providing a candidate ID. Phrase predictions add returned text and the action token score. PViC edges point to its detector query IDs. Join with the image ID in the corresponding manifest. Read `RESULTS.md` for the report and `results/` for the numeric records.

## Added on December 1

| Script | What it does |
|---|---|
| `context_flips.py` | Rebuilds the fitted decoders from the caches (checks that AP matches the saved `metrics.json`), then counts which detections each method helps or hurts at score 0.50, overall and per stratum, with image-level bootstrap intervals. Also gives a paired bootstrap interval for every AP change. Writes `context_flips.json` and `context_flip_events.csv` into the analysis folder. |
| `phrase_box_check.py` | Scores phrase predictions against the official phrase box, the person box only, and the partner box only. Tests whether low phrase AP comes from box shape. |
| `infer_extra.py` | Caches Ultralytics detectors (YOLO11, RT-DETR), Hugging Face DETR-style detectors (D-FINE) and OWLv2 phrase queries in the same row format as `infer.py`. |
| `cca_inpaint.py` | Rebuilds each CCA partner mask exactly, fills it with LaMa instead of the mean color, and re-scores the same fixed box. Saves the inpainted images (the partner-removed set). |
| `sweep_summary.py` | Collects every `results/uiuc/*_analysis` folder into `detector_sweep.md` and `.json`. |
| `propose_verify_v2.py` | Propose-then-verify on every image, with the threshold and the score of added boxes chosen on fit + val. |
| `cca_threshold.py` | Fixed-box ablation (blur, mean fill, partner removal with mean fill or LaMa, background controls) on candidates scored 0.2–0.8. |
| `ablation_delta.py` | Refits the gates without Δ or without s_local and compares them on the CCA test images. |
| `make_figures.py` | Draws the five report figures into `../figures/` (vector PDF and 300 dpi PNG) from the result files. |
| `fetch_data.py` | Rebuilds the benchmark images from the official downloads by SHA-256 and verifies them. |
| `fixed_box.py` | Shared fixed-box helpers: pixel rectangles, partner and background masks, and ROI-head scoring of one fixed box. |
| `../reproduce.sh` | Runs weights download, inference, ablations and the cache-only evaluation; each step resumes if stopped. |

`infer.py` gained `--max-size` and `experiment.py uiuc` gained `--phrase-cache` and accepts any cache name for `--detector`. Their defaults are unchanged, so the existing caches and numbers reproduce exactly.

Detector sweep, for any cache name `NAME` in `results/uiuc/NAME.jsonl`:

```sh
python infer_extra.py ultralytics:/path/to/yolo11m.pt data/uiuc results/uiuc/yolo11m.jsonl
python experiment.py uiuc data/uiuc results/uiuc results/uiuc/yolo11m_analysis --detector yolo11m
python context_flips.py data/uiuc results/uiuc results/uiuc/yolo11m_analysis --detector yolo11m
python sweep_summary.py results/uiuc
```

# Yay or Neigh? When Visual Phrases Help or Hurt Object Detection

Shane Zhu and Connie Li · CS 543 Computer Vision, University of Illinois Urbana-Champaign, Fall 2026

Sadeghi and Farhadi (CVPR 2011) showed that detecting a whole *visual phrase* such as "person riding horse", and letting phrase and object detections rescore each other, improved detection. Modern detectors already learn context on their own. This project asks whether explicit relational context still helps them, when it hurts, and whether a detector can learn when to trust it.

## Main findings

- **Direct phrase detection is far behind composition.** Detecting "person riding a horse / bicycle" directly reaches 11% phrase AP@0.5 with Grounding DINO and 36% with OWLv2, against 72% for detecting the objects and pairing them. OWLv2's gain comes from finding the horse or bicycle, not the riding relation. Image resolution and box shape do not explain Grounding DINO's low score.
- **Always-on relation rescoring has no reliable effect on object detection.** Across nine detectors (Faster R-CNN, YOLO11 n/s/m/x, RT-DETR-L, D-FINE-X), its AP change is significantly positive for one, significantly negative for one, and within noise for the rest. There is no trend with detector strength, and class co-occurrence alone gives gains of the same size.
- **When context hurts, it adds false positives.** At a fixed 0.5 threshold, context mostly adds false positives on large objects, uncrowded images and images without a riding or next-to pair. Removing the partner object from the image (gray fill or LaMa inpainting) has no consistent effect, even for candidates near the threshold. Attaching a relation to the wrong person in HICO-DET adds false positives at every threshold tested.
- **A learned gate is the most consistent piece, but the gains are small.** The gate beats always-on fusion for all nine detectors and the no-context baseline for eight, significantly for two (+0.77 and +0.85 AP points). A ground-truth oracle sits 1.4–3.4 points higher, so most of the possible gain is unrealized.

Full tables, statistics and figure captions are in [`experiments/RESULTS.md`](experiments/RESULTS.md).

![Change in object AP from explicit relational context across nine detectors](figures/fig2_detector_sweep.png)

- Including visual phrases does not improve overall accuracy rate following the original paper's decoding algorithm on modern detector results. On dataset specific examination, the adapted contextual decoder transfers unevenly to UnRel. On the person, bicycle and horse categories, the standardized decoder with phrase context scores 77.70% core mAP@0.5, which is 4.95 points more compared with the same decoder without phrase context (95% paired bootstrap CI: +2.25 to +6.81). However, it remains below NMS at 81.14%. Phrase context does not significantly improve the original or balanced decoder variants. These results suggest that phrases can help a particular contextual decoder configuration.
<img width="1681" height="658" alt="phrase_contribution_unrel" src="https://github.com/user-attachments/assets/4152519b-515d-4448-8ae2-facb928be5a0" />

*Note: Phrase context's contribution is significantly positive only for the standardized decoder in the UnRel evaluation. It is not significant for the original or balanced decoder.*

- Which objects benefit from visual phrases: Phrase context has mixed and category specific effects. It raises AP for bicycle, horse, car, and chair in this comparison, but lowers it for person, dog, and especially couch. Notice that the person category again suffers from adding visual phrases, which is consistent with the category-specific pattern we observed in our previous modern detector benchmark.

| Category | NMS | Object context (M3) | Object + phrase (M4) | Phrase contribution |
|---|---:|---:|---:|---:|
| Person | 88.83% | 87.70% | 85.32% | −2.38 pp |
| Bicycle | 75.47% | 74.04% | 76.43% | +2.39 pp |
| Horse | 79.11% | 78.39% | 79.20% | +0.81 pp |
| Car | 50.38% | 50.02% | 51.87% | +1.85 pp |
| Dog | 84.53% | 79.77% | 76.81% | −2.96 pp |
| Chair | 28.26% | 9.82% | 10.13% | +0.31 pp |
| Couch | 52.64% | 38.54% | 24.29% | −14.24 pp |

*Note: Bottle is omitted because the UnRel annotations contain no ground truth instances for it.*

- We tried several variations of the paper-adapted decoder. M1/M2 use the original max-margin fit, with object context alone or plus phrase context. M3/M4 use balanced training without or with phrase candidates. M5/M6 use standardized overlap-only context, without or with phrases. Balanced or standardized overlap-only variants generally score closer to NMS than the original variants, but the ranking changes across datasets. On UnRel, M4 with balanced + phrase reaches 80.31% and +0.27 point gain compared with balanced + object for core category mAP, with NMS being 81.14%. On UIUC, M3 is 86.73%, slightly surpassing NMS, while adding phrase context lowers M4 to 85.99%.

| Decoder variant | UIUC core mAP@0.5 | UnRel core mAP@0.5 |
|---|---:|---:|
| M0 · NMS | 86.61% | 81.14% |
| M1 · Original, object context | 69.71% | 65.50% |
| M2 · Original, object + phrase context | 69.38% | 67.98% |
| M3 · Balanced, object context | 86.73% | 80.04% |
| M4 · Balanced, object + phrase context | 85.99% | 80.31% |
| M5 · Standardized, object context | 84.76% | 72.75% |
| M6 · Standardized, object + phrase context | 85.20% | 77.70% |

- For the external dataset comparison, the balanced paper-adapted decoder without phrase context still underperformed NMS on VOC 2007, scoring 66.3% versus 75.3%, and on ContextShift's original images, scoring 61.4% versus 68.8%. However, COCO-OOC was the exception, where M3 achieved 37.3% all-category mAP@0.5, 9.5 percentage points above NMS at 27.8% (paired image-bootstrap 95% CI for the gain: +5.2 to +12.0 points). The COCO-OOC evaluation included only 32 images, which limits how confidently this result can be generalized. Comparing a richer set of decoder variants on UnRel using core mAP@0.5, averaged over person, bicycle, and horse, we get:

| Method | Core mAP@0.5 on UnRel |
|---|---:|
| NMS | 81.14% |
| Balanced paper-adapted decoder without phrases (M3) | 80.04% |
| Balanced paper-adapted decoder with phrases (M4) | 80.31% |
| Scene context | 79.56% |
| Class co-occurrence | 80.07% |
| Always-on relation fusion | 81.53% |
| Learned gate | 81.46% |

*Note: Core mAP@0.5 is the mean AP@0.5 for person, bicycle, and horse. The all-category UnRel results are reported separately.*

Phrase context had decoder-dependent effects on UnRel. Its gain was not significant for the balanced decoder (M3/M4), but was positive for the standardized decoder (M5/M6). On the three core classes, always-on relation fusion and the learned gate had slightly higher point estimates than NMS (81.53% and 81.46% respectively, versus 81.14%). These are just core class results, and on UnRel's all-category mAP, both methods remain below NMS (61.79% and 61.92% versus 65.60%). In conclusion, visual phrases did not provide a reliable general improvement in our experiments, and phrase context helped only one decoder configuration on UnRel without beating NMS.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.sh` | One script for weights, inference, ablations and evaluation. |
| `figures/` | The five report figures as vector PDF and 300 dpi PNG. |
| `experiments/RESULTS.md` | The full report: research questions, tables, statistics and figure captions. |
| `experiments/*.py` | All experiment code. `experiments/README.md` describes each script and the evaluation protocol. |
| `experiments/data/<dataset>/manifest.json` | Image lists, splits, annotations and the SHA-256 of every image used. The images themselves are not included. |
| `experiments/results/` | Frozen prediction caches for every detector and every metric file behind the report. |
| `hico_misbinding/` | The HICO-DET relation-misassignment pilot. Its cached outputs also fit the HICO gate. |

## Reproduce

Everything in the report can be recomputed on a CPU from the committed caches:

```sh
bash reproduce.sh            # evaluate: all tables, metric files and figures (about 15 minutes)
```

To rebuild the caches themselves you need the benchmark images and the detector weights:

```sh
python experiments/fetch_data.py sources              # where each dataset comes from
python experiments/fetch_data.py download uiuc        # official archive, extracted and checked by SHA-256
bash reproduce.sh weights                        # Faster R-CNN and Grounding DINO weights, hash-checked
bash reproduce.sh inference ablations evaluate   # about 3 hours on an Apple M-series laptop
```

The scripts use Python 3.12 and the pinned versions in `experiments/requirements.txt`. The virtual environment is created in `~/.venvs/yay_or_neigh` (set `VENV` to change it). Grounding DINO, OWLv2 and D-FINE use Apple MPS when it is available; everything else runs on the CPU. The PViC checkpoint used for HICO-DET is described in `hico_misbinding/README.md`.

## Data

Benchmark images are not redistributed here because their licenses do not allow it. Each manifest stores the SHA-256 of every image, and `experiments/fetch_data.py` recovers the exact files from the official downloads by content, whatever the archive layout:

| Dataset | Source | Used for |
|---|---|---|
| UIUC Phrasal Recognition | [vision.cs.uiuc.edu/phrasal](https://vision.cs.uiuc.edu/phrasal/) | Main benchmark (two riding phrases, 1,544 test images) |
| PASCAL VOC 2007 | [robots.ox.ac.uk](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) | Object detection and truncation strata |
| HICO-DET | [Project page](https://umich-ywchao-hico.github.io/), images from the [Hugging Face mirror](https://huggingface.co/datasets/maelic/HICO-DET-coco-format) | Relation misassignment, 160 + 69 images |
| V-COCO | [github.com/s-gupta/v-coco](https://github.com/s-gupta/v-coco) | Transfer test, 96 images |
| UnRel | [di.ens.fr/willow/research/unrel](https://www.di.ens.fr/willow/research/unrel/) | Unusual relations, 367 images |
| ContextShift | [Hugging Face](https://huggingface.co/datasets/contextshift/manipulation) | Background manipulation, 64 pairs |
| COCO-OOC | [Zenodo](https://zenodo.org/records/10913707) | Out-of-context objects, 32 images |
| OCD | [github.com/kreimanlab/WhenPigsFlyContext](https://github.com/kreimanlab/WhenPigsFlyContext) | Synthetic out-of-context scenes, 120 images |

The LaMa-edited images are also not committed because they are derived from these images. `bash reproduce.sh ablations` regenerates them into `experiments/data/cca-rendered/`.

## Status

The experiments are complete. The UIUC paper's decoding method has been implemented. The error taxonomy with example images and adapted decoder with improved performance are still in progress.

## License

Code is released under the [MIT License](LICENSE). Datasets and model weights keep their own licenses.

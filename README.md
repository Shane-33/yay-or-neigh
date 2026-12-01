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

The experiments are complete. The error taxonomy with example images and a step-by-step comparison with the original paper's decoding are still in progress.

## License

Code is released under the [MIT License](LICENSE). Datasets and model weights keep their own licenses.

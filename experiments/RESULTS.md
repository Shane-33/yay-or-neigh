# Yay or Neigh? · Local experiment report

## Main findings

- **RQ1 · Direct phrase detection.** Detecting "person riding a horse / bicycle" directly is far worse than detecting the objects and pairing them: phrase AP@0.5 is 11% for Grounding DINO, 36% for OWLv2 and 72% for objects-then-pairing. Grounding DINO's low score is not caused by image resolution or box shape. OWLv2's gain comes from finding the horse or bicycle, not the riding relation (Figure 1).
- **RQ2 · Value of explicit relations.** Relation rescoring that is always on has no reliable effect across nine detectors. It is significantly positive for one (YOLO11x, +0.74 AP points) and significantly negative for one (Faster R-CNN R50 at 400 px, −0.59); every other interval includes zero. There is no trend with detector strength, and class co-occurrence alone gives gains of the same size (Figure 2).
- **RQ3 · When context hurts.** At a fixed 0.5 threshold, explicit context mostly hurts by adding false positives, most of all on large objects, uncrowded images, and images without a riding or next-to pair (Figure 3). Removing the partner from the image has no consistent effect on the detector, even for candidates near the threshold (Figure 4). Attaching a relation to the wrong person or object in HICO adds a few false positives at every threshold tested (Figure 5a).
- **RQ4 · Learning when to trust context.** The learned gate is the most consistent part: it beats always-on fusion for all nine detectors and the no-context baseline for eight, significantly for R50 at 800 px (+0.77) and YOLO11x (+0.85). Every gain is under 1 AP point. The context-reliance feature Δ and the propose-then-verify branch add nothing (Figure 5b). A ground-truth oracle sits 1.4–3.4 points above the no-context baseline, so most of the possible gain is still unrealized.

## RQ1 · How well does direct phrase detection work?

On the 1,544 official UIUC Phrasal test images, building riding phrases from object detections (detect the objects first, then pair them) reaches a mean AP@0.5 of **72.38%** over the two phrases. Prompting Grounding DINO Tiny with the phrase directly reaches **11.09%**. The test set has 263 riding-horse and 66 riding-bicycle positive images, with 418 and 101 scorable phrase boxes. Both the R50 and the MobileNet composition methods fit their layouts on annotated riding and next-to examples. The phrase head was not fine-tuned. The conclusion holds only for these two phrases and this evaluation setup. [UIUC Phrasal project](https://vision.cs.uiuc.edu/phrasal/)

| Phrase method | Riding horse AP@0.5 | Riding bicycle AP@0.5 | Mean of both |
|---|---:|---:|---:|
| Grounding DINO, highest text-token score | 18.88% | 3.30% | 11.09% |
| Grounding DINO, `riding` token score only | 13.11% | 4.24% | 8.68% |
| Faster R-CNN R50 object boxes → pairing and relation | 83.55% | 61.20% | 72.38% |
| Grounding DINO phrase boxes rescored with R50 pair evidence | 69.18% | 58.50% | 63.84% |

For the top-scoring output of the horse prompt, none of the 263 positive images and none of the 26 person-next-to-horse negatives returned the word `riding`. The median score was 0.520 for next-to-horse images and 0.507 for riding images. For bicycles the two medians were 0.423 (next to) and 0.391 (riding). In these samples the prompt barely separates the action.

## RQ2 · Does explicit relation decoding help object detection?

All methods are scored on the same candidate set for person, horse and bicycle. AP is AP@0.5 averaged over classes. R50 and MobileNet use the same input scaling. Each detector's score calibration and gate were fit separately inside the official UIUC training split.

| Method | R50 | MobileNet |
|---|---:|---:|
| B0 raw detector score + hard NMS | 86.61% | 84.93% |
| B1 Soft-NMS | 86.75% | 84.63% |
| B2 object boxes implied by phrases only | 14.09% | 14.09% |
| B4 scene-context calibration | 85.39% | 84.22% |
| B5 NPMI class co-occurrence | **87.13%** | 85.17% |
| B6/B7 two-way relation rescoring, always on | 86.02% | 85.18% |
| RQ4 simple layout gate | 85.55% | 84.56% |
| RQ4 learned gate | 86.19% | **85.31%** |
| RQ4 learned gate with CCA scores | 86.20% | — |
| Candidate oracle that uses test ground truth | 88.02% | 87.04% |

Relation rescoring raises AP over B4 for both detectors. Compared with the raw detector output, it adds 0.25 points for MobileNet and loses 0.59 points for R50. At 80% precision, R50 macro recall is 85.05% for B0, 83.24% for B6 and 84.00% for the gate with CCA. On the same test split, COCO-style AP@[.50:.95] over the eight classes is 35.49% for B0, 31.52% for B6 and 31.88% for the gate with CCA. The TIDE breakdown shows more background and localization errors and a smaller share of missed-detection errors. [TIDE](https://arxiv.org/abs/2008.08115)

## RQ3 · Fixed-box masking and relation misassignment

**Pixel interventions.** Fixed ROIs were tested on 210 UIUC images: 72 fit, 28 validation and 110 test. The test split has 219 candidates. 89 of them allow a valid partner mask, and 29 also have a background control of the same area and shape. Median score drops on test were **0.0015** pp for blurring the surroundings, **0.0110** pp for mean-filling the surroundings, **0.0308** pp for masking the partner and **0.0029** pp for the background control. Across the 29 matched cases, masking the partner lowered the score **0.0355** pp more than masking background. HICO adds 56 images and 112 fixed candidates; the median difference over its 19 matched cases was **-0.0146** pp. Overall, ordinary pixel masking has a very small effect on these subsets. Every mask keeps the candidate box and the original pixels of the protected region.

**Damaged local evidence.** On 81 fixed person boxes in UIUC, the same artificial occluder was placed on each box, and scores were compared with the partner visible and with the partner masked. The median gap between partner visible and partner masked was **0.034** pp when the person was not occluded and **1.301** pp when it was. Taking the per-box difference first and then the median gives an interaction of **+1.197** pp. This result is for artificial occlusion only; the UIUC and VOC XML files used here have no usable natural-occlusion field. The UIUC group with low local scores has only 4 matched ground-truth objects, too few to say whether context helps every instance with weak local evidence. The full strata table includes sample counts, size, crowding, rarity and truncation coverage.

**Relation misassignment.** The main HICO extension uses 160 HICO multi-person test images, kept separate from the pilot sample: 80 where people share a partner and 80 where they have separate partners. In 120 of them one endpoint of the same PViC relation could be swapped. The image, detection boxes, base scores, action and relation-message strength stay the same; only the receiver of the message changes. At threshold 0.50, the FP and FN counts below use the HICO interaction annotations as the reference. [HICO-DET project](https://umich-ywchao-hico.github.io/) · [Official PViC code](https://github.com/fredzzhang/pvic)

| HICO condition | Matched targets | Unmatched predictions (FP) | Missed annotated targets (FN) |
|---|---:|---:|---:|
| No relation | 754 | 542 | 429 |
| Correct pairing | 754 | 542 | 429 |
| Forced misassignment | 756 | 550 | 427 |
| Forced misassignment, fixed number of outputs per image and class | 753 | 543 | 430 |
| Forced misassignment, CPU gate | 754 | 543 | 429 |

Under the main protocol, misassignment adds **+8 FP and -2 FN**. The image-level bootstrap 95% interval for net added FP per 100 images is **[+1.88, +8.75]**. When the number of outputs per class is held fixed, misassignment gives **+1 FP and +1 FN**. The 10 changed cases under the main protocol were reviewed one image at a time. They included bystanders, partly visible bicycles, objects printed inside pictures and objects with unclear boundaries. A prediction that is missing from the annotation is not the same as the model making something up. Among PViC's natural outputs with raw score ≥ 0.20, 87 match a rule for likely misassignment ("the same action could match another pair in the same image"). These are candidates that still need checking. Review notes and images are in `results/hico/visual_review.csv` and `results/hico/changed_cases.jpg`.

## RQ4 · What the gate gains and what it costs

On UIUC, compared with always-on fusion at threshold 0.50, the gate changes **FP 501→473 and FN 415→408**. The 95% interval for net FP per 100 images is **[-2.91, -0.65]**, and for net FN it is **[-1.23, +0.19]**. The gate without CCA is the setting that can be applied the same way to the whole test set. The CCA gate re-scores locally on the diagnostic subset and falls back to the no-CCA gate for all other candidates. The two masking features give similar AP. Switching the phrase source lowers R50 gate AP to 85.09%. The separate "propose, then verify" branch picked a validation threshold that rejects everything: on test it proposed 204 new candidates and accepted 0. Adding every proposed candidate directly lowers AP from 90.88% to 90.58%.

On HICO, a separate gate was fit on the old pilot set (42 fit images, 14 validation) using only frozen scores and geometry features. Applied to the 160 new images, it removed **7 unmatched predictions caused by misassignment**. Two annotated targets that had been recovered only because of a wrong relation boost fell back below the threshold. Counts for the correct-pairing group at threshold 0.50 did not change. The gate reduces threshold-level false positives caused by misassignment, but the results do not support the claim that it reliably beats a strong raw detector.

## External data and coverage

| Data | Actual scope | Result |
|---|---|---|
| UIUC Phrasal | 1,434 official training images, 1,544 test images | 140 images with predictions were used for fitting and 60 for validation. The other 1,234 contribute only layout and co-occurrence annotations. Train and test share no SHA-256 hashes. Test image `3000_001418` is a truncated JPEG; it was decoded with recovery and flagged. [Source](https://vision.cs.uiuc.edu/phrasal/) |
| VOC 2007 | 5,011 `trainval` images prepared, 4,952 `test` images inferred | Eight-class MobileNet mAP@0.5 **75.27%**. Recall for truncated vs. non-truncated objects **74.74% / 81.31%** (n = 3,068 / 2,145). No matches with UIUC by file hash or by a conservative perceptual comparison. [Source](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) |
| HICO-DET | 160-image main extension, 208 interaction classes with positives | PViC two-box mAP@0.5 **42.94%**; covered rare / non-rare classes **28.68% / 47.10%**. Union-box mAP for the two riding classes **85.73%**; the same detection boxes plus layout **76.03%**. [Source](https://umich-ywchao-hico.github.io/) |
| V-COCO | 96 images, two riding classes, transfer test | HICO-trained PViC union-box mAP@0.5 **74.23%**; object boxes plus UIUC layout **66.22%**. [Source](https://github.com/s-gupta/v-coco) |
| UnRel | 367 aligned images of unusual relations | Object mAP@0.5: baseline **65.60%**, always-on fusion **61.79%**, learned gate **61.92%**. Limited by which objects are annotated. [Source](https://www.di.ens.fr/willow/research/unrel/) |
| ContextShift | 64 pairs of original and gray-background images | mAP@0.5 **68.81% → 71.20%**, FP **69 → 35**, FN **95 → 95**. For this model and sample, the main change is fewer false positives. [Source](https://huggingface.co/datasets/contextshift/manipulation) |
| COCO-OOC | 32 images, eight unusual inserted objects for each of four classes | At threshold 0.50, **5/32** were found: 4 bottles and 1 bicycle. [Source](https://zenodo.org/records/10913707) |
| OCD | 120 images, 13 classes, 60 synthetic images per condition | Normal condition **7/60**, altered gravity **3/60**. A class-balanced, unpaired diagnostic; the detection rate is low even in the normal condition. [Source](https://github.com/kreimanlab/WhenPigsFlyContext) |

The report currently covers two UIUC riding phrases, VOC 2007, and the HICO and V-COCO subset protocols listed above. Not yet run: the other UIUC phrases, VOC 2012, the official full HICO and V-COCO evaluations, and general relations in VRD and Visual Genome. B6 approximates the original paper with modern scores and layouts; B5 uses co-occurrence statistics. Within the frozen-model scope, B8 (training-time augmentation) and phrase-head fine-tuning were not run. CCA first used blur and mean-fill masks; LaMa inpainting was added on December 1 (see the update at the end). SAM 2 masks were not needed because the masks come from annotation boxes. Gate calibration reports ECE and recall at fixed precision; there is no conformal guarantee on the false-positive rate.

## Handoff

- **Done (Shane):** every detector, phrase-detector and HOI run; fixed-box ablations with blur, mean fill and LaMa; context flips by stratum; the nine-detector sweep; the gate and its ablations; propose-then-verify; the five figures. Everything reproduces from the caches with the commands in `README.md`.
- **Still to do (Connie):** (1) check the 87 likely natural misassignments against the images (the count is `natural_signal_at_0.20` in `results/hico/extension_metrics.json`; the rule that finds them is in `hico_extension.py`); (2) build the error taxonomy (added, suppressed, misbound, mislocalized) with counts and example images, starting from `results/uiuc/*_analysis/context_flip_events.csv` and `results/hico/visual_review.csv`; (3) compare B6 with the original paper's decoding step by step and against the numbers it reports. Predictions and annotations line up through `image_id` and original-image `xyxy` boxes.
- **Both:** the final report and the presentation.

## Update · December 1

Eight analyses were added after the first report. All of them reuse the frozen caches and the same evaluation code. New scripts are listed in `README.md`.

### 1. Context flips against a no-context baseline (RQ3)

The first report counted flips only from B4 (scene context) to B6. B4 already loses AP compared with the plain detector, so that comparison hides the cost of adding context at all. `context_flips.py` now also counts flips from the calibrated no-context score (B0 calibrated). It rebuilds the fitted models from the caches, and the rebuilt AP matches the saved `metrics.json` exactly.

At score threshold 0.50 on the 1,544 UIUC test images: *helped* = false positives removed + objects recovered; *hurt* = false positives added + objects lost; *net* = helped − hurt, with an image-level bootstrap 95% interval.

| Comparison | R50 net | MobileNet net |
|---|---:|---:|
| B0 → B4, scene context | −107 [−143, −73] | −10 [−32, +12] |
| B0 → B6, relation rescoring always on | −128 [−172, −87] | −44 [−75, −12] |
| B4 → B6, relation message only | −21 [−57, +15] | −34 [−67, −1] |
| B0 → learned gate | −93 [−134, −56] | −20 [−50, +8] |
| B6 → learned gate | +35 [+15, +55] | +24 [+4, +43] |

In plain terms: at a fixed 0.50 threshold, adding explicit context to the two Faster R-CNN detectors does more harm than good, mostly through extra false positives (R50: 215 added, 75 removed). The gate repairs part of the damage done by always-on fusion but does not get back to the no-context baseline. Compared with the *raw* detector score, B6 looks strongly helpful (+437), but that is because calibration pushes many weak boxes below 0.50. That comparison mixes calibration with context and should not be reported as a context effect.

By stratum (R50, relation message only, B4 → B6), the message helps small objects (+15 [−8, +38]) and crowded images (+15 [−11, +42]) and hurts large objects (−26 [−42, −8]) and uncrowded images (−36 [−59, −12]). This is the direction hypothesis H2 predicts, but the helpful intervals still include zero. The local-evidence stratum cannot be used: only 2 flipped detections have a CCA probe. Every flipped detection is listed in `results/uiuc/*_analysis/context_flip_events.csv`.

### 2. Is low phrase AP a box-shape problem? (RQ1)

UIUC phrase boxes cover the person and the horse or bicycle. A detector that boxes only the rider would get no credit. `phrase_box_check.py` scores Grounding DINO's predictions against the official phrase box, the person box alone, and the partner box alone (495 of 519 test phrase boxes have a matching person–partner pair).

| Grounding DINO score | Official phrase box | Person box only | Partner box only |
|---|---:|---:|---:|
| Highest text-token score | 11.09% | 9.20% | 10.64% |
| `riding` token score | 8.68% | 9.99% | 6.73% |

AP stays between 7% and 11% whichever box is used. The low score is not a box-shape problem: the model ranks people who are not riding about as high as riders.

### 3. LaMa inpainting for partner removal (RQ3, the Partner-Removed set)

`cca_inpaint.py` rebuilds each partner mask exactly (pixel counts match `cca.jsonl`), fills it with LaMa instead of a flat mean-color patch, and re-scores the same fixed box. Re-scoring the unedited image reproduces the cached score to within 0.000002. The inpainted images (220 UIUC and 57 HICO) are written to `data/cca-rendered/uiuc-lama/` and `data/cca-rendered/hico-lama/`; they are not committed because they are derived from the benchmark images.

| UIUC test: 89 probes, 29 with a background control | Mean fill | LaMa |
|---|---:|---:|
| Median score drop, partner removed | 0.0308 pp | −0.0034 pp |
| Median score drop, same-shape background patch | 0.0029 pp | −0.0002 pp |
| Probes whose score drops by more than 1 pp | 9 | 3 |

On HICO (38 probes), the median partner-removal drop goes from 0.0086 pp with mean fill to −0.0013 pp with LaMa. Across all 169 UIUC probes, mean fill gives 25 drops above 1 pp and LaMa gives 12. The 4 LaMa drops above 10 pp are 3 bicycles whose rider was removed (falling 17–47 pp) and one person.

In plain terms: with realistic inpainting, removing the partner has almost no effect on the median score, and part of the small mean-fill effect came from the gray patch itself. Two limits remain. First, 158 of the 169 probes are people already scored near 0.999, so the score has almost no room to fall. Second, the target box is never edited, so the part of the horse or bicycle that sits inside the rider's box stays visible. A stronger test needs probes near the decision threshold.

### 4. Detector-strength sweep (RQ2)

Nine detectors went through the same pipeline with the same Grounding DINO phrase cache: the two Faster R-CNN models at 400 px, Faster R-CNN R50 at its default 800 px, YOLO11 n/s/m/x and RT-DETR-L (640 px), and D-FINE-X. "B0" is the calibrated no-context score. AP changes come with a paired image-level bootstrap 95% interval. Full table: `results/uiuc/detector_sweep.md`; figure: `../figures/fig2_detector_sweep.pdf`.

| Detector | COCO AP | B0 | B5 co-occur. | B6 relation | Gate | Oracle | B6−B0 [95% CI] | Gate−B0 [95% CI] | Net benefit B0→B6 [95% CI] | Net benefit B4→B6 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN MobileNetV3 (400px) | 22.8 | 84.94 | 85.17 | 85.18 | 85.31 | 87.04 | +0.24 [-0.32, +0.78] | +0.37 [-0.05, +0.79] | -44 [-75, -12] | -34 [-67, -1] |
| Faster R-CNN R50 (400px) | 37.0 | 86.61 | 87.13 | 86.02 | 86.19 | 88.02 | -0.59 [-1.17, -0.02] | -0.42 [-0.93, +0.09] | -128 [-172, -87] | -21 [-57, +15] |
| Faster R-CNN R50 (800px) | 37.0 | 86.19 | 86.08 | 86.00 | 86.96 | 89.63 | -0.20 [-1.04, +0.59] | +0.77 [+0.19, +1.33] | -60 [-111, -13] | -52 [-98, -3] |
| YOLO11n | 39.5 | 85.81 | 86.12 | 85.94 | 86.32 | 88.66 | +0.12 [-0.63, +0.93] | +0.51 [-0.11, +1.18] | -8 [-43, +24] | +3 [-35, +39] |
| YOLO11s | 47.0 | 88.28 | 88.70 | 88.21 | 88.32 | 90.60 | -0.08 [-0.69, +0.53] | +0.03 [-0.55, +0.62] | +3 [-33, +42] | -5 [-41, +30] |
| YOLO11m | 51.5 | 88.48 | 88.75 | 88.78 | 88.91 | 90.62 | +0.30 [-0.23, +0.78] | +0.42 [-0.02, +0.85] | +38 [+2, +76] | +40 [+8, +72] |
| RT-DETR-L | 53.0 | 88.65 | 88.69 | 88.39 | 89.00 | 91.65 | -0.26 [-0.98, +0.48] | +0.35 [-0.20, +0.90] | -36 [-72, -1] | -66 [-103, -30] |
| YOLO11x | 54.7 | 88.56 | 88.97 | 89.30 | 89.41 | 91.06 | +0.74 [+0.11, +1.32] | +0.85 [+0.30, +1.37] | +66 [+29, +104] | +28 [-9, +64] |
| D-FINE-X | 55.8 | 88.79 | 88.90 | 88.63 | 89.21 | 91.49 | -0.16 [-0.84, +0.47] | +0.42 [-0.00, +0.87] | -35 [-75, +2] | -28 [-64, +9] |

In plain terms:

- **Always-on relation rescoring has no reliable effect.** Its AP change is significantly above zero for one detector (YOLO11x, +0.74) and significantly below zero for one (R50 at 400 px, −0.59). For the two strongest DETR-family models it is slightly negative (RT-DETR-L −0.26, D-FINE-X −0.16). There is no trend with detector strength in either direction, so the proposal's scaling hypothesis is not supported.
- **The learned gate is the most consistent part.** It beats always-on fusion for all 9 detectors and beats B0 for 8 of 9 (all except R50 at 400 px). Its gain is significant for R50 at 800 px (+0.77) and YOLO11x (+0.85), and borderline for D-FINE-X (+0.42, interval [−0.00, +0.87]). Every gain is under 1 AP point.
- **Co-occurrence rescoring (B5) gives gains of the same size** (−0.11 to +0.52 points), so explicit *relations* add little beyond knowing which classes appear together.
- **The ground-truth oracle sits 1.4–3.4 points above B0 for every detector,** so there is headroom that no decoder reaches.

### 5. Propose, then verify, redone on every image (RQ4)

The first version chose its threshold on 28 images and rejected every proposal. `propose_verify_v2.py` builds phrase-implied proposals on all 1,744 images (the top 2 per image, 3,049 in total) and scores each one with the same local check (Faster R-CNN on the box plus a 15% margin, surroundings blurred). It chooses both the threshold and how an added box is scored (phrase score, local score, or their geometric mean) on the 200 fit and validation images.

Rejecting every proposal is still the best choice, and the test curve agrees (it was not used for the choice). Every setting that adds boxes lowers test AP, from 86.61% with no additions down to 85.18% when every proposal is added with its phrase score. The reason is simple: only 13 of the 2,694 test proposals land on an annotated object (IoU ≥ 0.5), and 90% of them get a local score below 0.01. Of the 55 that pass a 0.5 local check, 4 are real objects. On UIUC, the boxes implied by phrases are almost never objects the detector missed, so this branch has nothing to recover. Results: `results/uiuc/r50_analysis/propose_verify_v2.json`.

### 6. Fixed-box ablation near the decision threshold (RQ3)

The first CCA run mostly probed people already scored near 0.999. `cca_threshold.py` instead probes 132 candidates (99 on test) whose raw detector score is between 0.2 and 0.8 and that match an annotated member of a riding or next-to pair: 53 people, 33 horses and 13 bicycles on test. Re-scoring a fixed box gives somewhat different values from the detector's own output, so their fixed-box scores spread widely (median 0.71; 10th–90th percentile 0.26–0.87). A positive change below means the score went up after the edit.

| UIUC test | Probes | Median score change | Crossed 0.50 downward | Crossed 0.50 upward |
|---|---:|---:|---:|---:|
| Surroundings blurred | 99 | +6.2 pp | 11 | 9 |
| Surroundings mean-filled | 99 | +5.8 pp | 11 | 12 |
| Partner removed, mean fill | 83 | +1.5 pp | 10 | 6 |
| Partner removed, LaMa | 83 | +1.1 pp | 5 | 5 |
| Same-shape background patch, LaMa | 46 | 0.0 pp | 1 | 0 |

In plain terms: near the threshold, edits do move scores (half of the LaMa partner removals change the score by more than 5 points), but not in one direction. Removing the partner pushes as many candidates up across 0.50 as down (5 and 5), and removing the surroundings tends to raise the score. Compared with moving the same patch onto background, removing the partner makes no reliable difference: the mean extra drop is +0.15 pp, 95% CI [−5.1, +6.2], over 46 pairs. For this detector, the partner is not consistent support for the rider's box, even where the decision is close. Bicycles move the most when the surroundings are blurred (median +22 pp over 13 probes). Results: `results/uiuc/cca_threshold.summary.json`; inpainted images are written to `data/cca-rendered/uiuc-threshold-lama/` (not committed).

### 7. Does the gate need the context-reliance feature Δ? (RQ4 ablation)

`ablation_delta.py` refits the decoders with Δ = s_full − s_local set to zero, and separately with s_local set to zero. On the 110 CCA test images, where these features exist, the gate with CCA features scores 91.30% AP with every feature, 91.28% without Δ and 91.29% without s_local. The gate with no CCA feature at all scores 91.27%. The context-reliance feature adds nothing measurable, which fits section 6: the local edits do not carry a consistent signal. Results: `results/uiuc/r50_analysis/ablation_delta.json`.

### 8. Full resolution and a second phrase detector (RQ1)

**Resolution is not the problem.** At its default 800/1333 resolution, Grounding DINO's phrase AP is 10.61% (400 px: 11.09%). Faster R-CNN R50 at 800 px gets a slightly *lower* no-context AP than at 400 px (86.19% vs. 86.61%), and the composed phrase AP barely moves (71.57% vs. 72.38%). The UIUC images are small, so enlarging them does not add detail.

**OWLv2 does better, but by finding the horse or bicycle.** Queried with "a photo of a person riding a horse / bicycle", OWLv2 reaches 36.31% phrase AP (horse 58.63%, bicycle 13.99%), three times Grounding DINO. The box-shape check explains why: scored against the horse or bicycle box alone, its AP is 58.32%; against the person box alone, 8.39%. OWLv2 boxes the animal or vehicle and ranks images by whether one is present. It does not localize the rider–object relation, and it stays well below detecting the objects and pairing them (72.38%). Using OWLv2 as the phrase source for relation rescoring changes object AP by less than 0.1 point (B6 86.10% vs. 86.02%; gate 86.12% vs. 86.19%).

### What was not run

- Co-DETR, GEN-VLKT and HOICLIP: their released code needs CUDA. D-FINE-X stands in as the strongest DETR-family detector.
- A fine-tuned phrase head and B8 (training-time augmentation): out of the frozen-model scope.
- A conformal bound on the context-induced false-positive rate: the validation split has only 60 images, too few for a useful guarantee.
- The other 15 UIUC phrases, VOC 2012, the full HICO-DET and V-COCO evaluations, the full COCO-OOC set, and VRD / Visual Genome.

### Figures

All figures are in `../figures/` as vector PDF and 300 dpi PNG, made by `make_figures.py` (run `python make_figures.py results ../figures` from `experiments/`). They follow journal figure conventions: no titles, captions or numbers inside the figure, one font size, bold panel letters, and a muted (Morandi) palette in which each color keeps one meaning across every figure: clay = relation context always on, slate = learned gate, sage = the horse or bicycle box and the local-check score, warm grays = references and baselines. Every color pair is also separated by marker shape or fill. The captions below are for the report.

- **Figure 1** (`fig1_phrase_detection`). **a**, Phrase AP@0.5 on the UIUC test set when the same top-scoring phrase predictions are scored against the official phrase box, the person box only, or the horse/bicycle box only. G-DINO = Grounding DINO Tiny at a 400 or 800 px short edge. The dashed line is detecting objects with Faster R-CNN R50 and then pairing them. **b**, Phrase AP for each phrase (filled: riding a horse; open: riding a bicycle).
- **Figure 2** (`fig2_detector_sweep`). Nine detectors ordered by published COCO AP. **a**, Change in object AP@0.5 (person, horse, bicycle) relative to the calibrated no-context score, with paired image-level bootstrap 95% intervals. **b**, Detections helped minus hurt at score 0.5 over the 1,544 test images, with image-level bootstrap 95% intervals.
- **Figure 3** (`fig3_context_flips`). Detections helped minus hurt at score 0.5 by stratum for Faster R-CNN R50 (400 px), with image-level bootstrap 95% intervals. Filled: scene and relation context together, compared with no context. Open: the relation message alone, with scene context held fixed.
- **Figure 4** (`fig4_near_threshold_ablation`). 99 UIUC test candidates with raw scores between 0.2 and 0.8 that belong to a riding or next-to pair. **a**, Fixed-box score before and after removing the partner with LaMa inpainting. **b**, The same after blurring everything outside the box plus a 15% margin. Triangles mark candidates that crossed 0.5. **c**, Score change for each edit; bars are medians.
- **Figure 5** (`fig5_misbinding_and_verification`). **a**, HICO-DET (160 images): change in unmatched predictions (filled) and missed annotated objects (open) when one relation endpoint is moved to the wrong person or object, compared with correct pairing, under each decoding protocol. **b**, Object AP@0.5 on the UIUC test set when phrase-implied boxes that pass the local check are added, by local-check threshold and by how the added box is scored. The dotted line adds nothing. The threshold was chosen on fit and validation images; this test curve was not used for the choice.

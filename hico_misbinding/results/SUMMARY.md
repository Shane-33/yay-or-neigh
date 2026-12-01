# Yay or Neigh? · HICO-DET misassignment pilot

At a detection threshold of 0.50, redirecting the same PViC relation message to a wrong candidate added **5 annotation-level false positives and 1 missed annotated instance** compared with correct assignment. Compared with no relational evidence, it added **5 unmatched boxes and recovered 1 annotated instance**. The 69-image pilot included 56 scenes with an eligible swap. Each arm used the same frozen candidate boxes and original DETR scores.

| Relation assignment | True positives | Unmatched detections (FP) | Missed annotated instances (FN) |
|---|---:|---:|---:|
| None | 330 | 217 | 200 |
| Correct | 332 | 217 | 198 |
| Wrong | 331 | 222 | 199 |

## What changed

The five extra unmatched boxes were three people, one bench and one backpack. A visual audit found one clear duplicate or partial detection of an already detected child, two likely unannotated visible people, and two unclear cases. These results use HICO’s interaction annotations, which cover a subset of objects in each image.

The added miss versus correct assignment occurred on `HICO_test2015_00009351`. The correctly paired foreground backpack candidate (ID 55) rose from raw score 0.378 to 0.725. Redirecting the message to a distant backpack candidate left the foreground box below 0.50. The reference backpack box covers a large portion of the foreground hiker, so the miss should be interpreted at the annotation level.

| Sensitivity, wrong minus correct | Δ unmatched | Δ missed |
|---|---:|---:|
| Threshold 0.25, verb-head probability | +3 | 0 |
| Threshold 0.50, verb-head probability | +5 | +1 |
| Threshold 0.75, verb-head probability | +6 | 0 |
| Threshold 0.50, official PViC triplet score | +3 | 0 |
| Fixed per-image/class budget at 0.50, verb-head probability | +1 | +1 |

The wrong assignment increased unmatched detections at all three tested thresholds. The net miss increase was sensitive to the score and selection rule. Equal-score reassignment was imposed by the experiment, so these counts describe its effect under this decoder. The pilot provides no estimate of the natural frequency of PViC misassignments.

## Sample and conditions

- 69 HICO-DET `test2015` scenes, with 36 shared-partner and 33 separate-partner scenes. A visual review removed 27 of the initial 96 draws where distinct actors were unclear before the final comparison.
- Official PViC-DETR-R50 ran on CPU. The frozen cache contains 2,297 DETR candidates, 1,677 PViC edge predictions, and 530 reference instances. The 56 usable interventions included 40 actor swaps and 16 object swaps. The other 13 scenes received no message in any arm.
- The primary decoder adds `2 × PViC verb-head probability` to the logit of each selected endpoint. In the wrong arm it redirects that exact evidence to a same-class alternative at one endpoint. Classwise object matching uses IoU ≥ 0.50 and counts only classes represented in the image annotations.

The model was released by the [PViC authors](https://github.com/fredzzhang/pvic). See the [HICO-DET project](https://umich-ywchao-hico.github.io/) for the underlying benchmark and `../README.md` for the full protocol and reproduction instructions.

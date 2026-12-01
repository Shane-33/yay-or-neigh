#!/usr/bin/env bash
# Reproduce Yay or Neigh? from this repository.
#
#   bash reproduce.sh                 # evaluate: every table and figure from the committed caches (CPU, no images)
#   bash reproduce.sh weights         # download and check the detector weights into ./weights
#   bash reproduce.sh inference       # rebuild the UIUC prediction caches (needs images and weights)
#   bash reproduce.sh ablations       # fixed-box ablations, LaMa partner removal, propose-then-verify (needs images and weights)
#   bash reproduce.sh all             # weights, inference, ablations, evaluate
#
# Images are not in the repository; get them first with
#   python experiments/fetch_data.py sources     and     python experiments/fetch_data.py download uiuc
# Every inference step resumes where it stopped, so running a step again only redoes missing work.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
WEIGHTS="${WEIGHTS:-$ROOT/weights}"
# venv refuses paths that contain ":", so the environment lives in the home folder by default.
VENV="${VENV:-$HOME/.venvs/yay_or_neigh}"
PY="$VENV/bin/python"
THREADS="${THREADS:-8}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$ROOT/experiments"

setup() {
  if [ ! -x "$PY" ]; then
    PYBIN="$(command -v python3.12 || command -v python3.11 || command -v python3)"
    "$PYBIN" -m venv "$VENV"
  fi
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r requirements.txt ultralytics opencv-python-headless huggingface_hub
  "$PY" -m pip install -q --no-deps simple-lama-inpainting
}

device() { "$PY" -c "import torch, sys; sys.exit(0 if torch.backends.mps.is_available() else 1)" && echo mps || echo cpu; }

weights() {
  mkdir -p "$WEIGHTS/checkpoints"
  for file in fasterrcnn_resnet50_fpn_coco-258fb6c6.pth fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth; do
    [ -f "$WEIGHTS/checkpoints/$file" ] || curl -L --fail -o "$WEIGHTS/checkpoints/$file" "https://download.pytorch.org/models/$file"
  done
  echo "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384  $WEIGHTS/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth" \
    | shasum -a 256 -c -
  "$PY" - "$WEIGHTS" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download('IDEA-Research/grounding-dino-tiny', revision='a2bb814dd30d776dcf7e30523b00659f4f141c71',
                  local_dir=f'{sys.argv[1]}/grounding-dino-tiny')
EOF
}

need_weights() {
  if [ ! -d "$WEIGHTS/checkpoints" ] || [ ! -d "$WEIGHTS/grounding-dino-tiny" ]; then
    echo "Detector weights not found in $WEIGHTS. Run: bash reproduce.sh weights"; exit 1
  fi
}

# analyze <object cache name> <phrase cache file> <output folder> [--visualize]
analyze() {
  local det="$1" phrase="$2" out="$3"; shift 3
  "$PY" experiment.py uiuc data/uiuc results/uiuc "$out" --detector "$det" --phrase-cache "$phrase" "$@"
  "$PY" context_flips.py data/uiuc results/uiuc "$out" --detector "$det" --phrase-cache "$phrase"
}

inference() {
  need_weights
  "$PY" fetch_data.py verify uiuc
  local dev; dev="$(device)"
  "$PY" infer.py r50 data/uiuc "$WEIGHTS" results/uiuc/r50.jsonl --threads "$THREADS"
  "$PY" infer.py mobile data/uiuc "$WEIGHTS" results/uiuc/mobile.jsonl --threads "$THREADS"
  "$PY" infer.py r50 data/uiuc "$WEIGHTS" results/uiuc/r50-native.jsonl --size 800 --max-size 1333 --threads "$THREADS"
  "$PY" infer.py phrase data/uiuc "$WEIGHTS" results/uiuc/phrase-mps.jsonl --device "$dev" --threads 4
  "$PY" infer.py phrase data/uiuc "$WEIGHTS" results/uiuc/phrase-native.jsonl --size 800 --max-size 1333 --device "$dev" --threads 4
  mkdir -p "$WEIGHTS/ultralytics"
  for m in yolo11n yolo11s yolo11m yolo11x rtdetr-l; do
    "$PY" infer_extra.py "ultralytics:$WEIGHTS/ultralytics/$m.pt" data/uiuc "results/uiuc/$m.jsonl" --device cpu --threads "$THREADS"
  done
  "$PY" infer_extra.py hf:ustc-community/dfine-xlarge-coco data/uiuc results/uiuc/dfine-x.jsonl --device "$dev"
  "$PY" infer_extra.py owlv2:google/owlv2-base-patch16-ensemble data/uiuc results/uiuc/phrase-owlv2.jsonl --device "$dev"
}

ablations() {
  need_weights
  "$PY" cca.py data/uiuc results/uiuc/r50.jsonl "$WEIGHTS" results/uiuc/cca.jsonl --threads "$THREADS"
  "$PY" cca.py data/hico results/hico/r50.jsonl "$WEIGHTS" results/hico/cca.jsonl --hico --threads "$THREADS"
  "$PY" cca_inpaint.py data/uiuc results/uiuc/r50.jsonl results/uiuc/cca.jsonl "$WEIGHTS" results/uiuc/cca_lama.jsonl \
    --render data/cca-rendered/uiuc-lama --threads "$THREADS"
  "$PY" cca_inpaint.py data/hico results/hico/r50.jsonl results/hico/cca.jsonl "$WEIGHTS" results/hico/cca_lama.jsonl \
    --hico --render data/cca-rendered/hico-lama --threads "$THREADS"
  "$PY" cca_threshold.py data/uiuc results/uiuc "$WEIGHTS" results/uiuc/cca_threshold.jsonl \
    --render data/cca-rendered/uiuc-threshold-lama --threads "$THREADS"
  "$PY" propose_verify_v2.py data/uiuc results/uiuc "$WEIGHTS" results/uiuc/r50_analysis --threads "$THREADS"
  "$PY" examples.py data/uiuc results/uiuc "$WEIGHTS" results/uiuc/r50_analysis
}

evaluate() {
  analyze r50 phrase-mps.jsonl results/uiuc/r50_analysis --visualize
  analyze mobile phrase-mps.jsonl results/uiuc/mobile_analysis
  analyze r50-native phrase-mps.jsonl results/uiuc/r50-native_analysis --visualize
  analyze r50-native phrase-native.jsonl results/uiuc/r50-native_phrase-native_analysis
  analyze r50 phrase-owlv2.jsonl results/uiuc/r50_owlv2_analysis
  for det in yolo11n yolo11s yolo11m yolo11x rtdetr-l dfine-x; do
    analyze "$det" phrase-mps.jsonl "results/uiuc/${det}_analysis"
  done
  "$PY" phrase_box_check.py data/uiuc results/uiuc/phrase-mps.jsonl results/uiuc/phrase_box_check_gdino.json
  "$PY" phrase_box_check.py data/uiuc results/uiuc/phrase-native.jsonl results/uiuc/phrase_box_check_gdino_native.json
  "$PY" phrase_box_check.py data/uiuc results/uiuc/phrase-owlv2.jsonl results/uiuc/phrase_box_check_owlv2.json
  "$PY" ablation_delta.py data/uiuc results/uiuc results/uiuc/r50_analysis/ablation_delta.json
  "$PY" sweep_summary.py results/uiuc
  "$PY" experiment.py stress data/voc2007-test results/voc2007/mobile.jsonl results/voc2007
  "$PY" experiment.py stress data/unrel results/unrel/r50.jsonl results/unrel \
    --fit results/uiuc/r50_analysis/fitted_parameters.json --phrase results/unrel/phrase-mps.jsonl
  "$PY" ../hico_misbinding/evaluate.py data/hico/manifest.json results/hico
  "$PY" hico_extension.py data/hico results/hico data/uiuc
  "$PY" hico_gate.py ../hico_misbinding/data/manifest.json ../hico_misbinding/results \
    data/hico/manifest.json results/hico results/hico/gate_metrics.json
  "$PY" external.py eval data/contextshift results/contextshift/r50.jsonl results/contextshift/metrics.json
  "$PY" external.py eval data/coco_ooc results/coco_ooc/r50.jsonl results/coco_ooc/metrics.json
  "$PY" vcoco_transfer.py eval data/vcoco results/vcoco/inference.jsonl data/uiuc/manifest.json results/vcoco/metrics.json
  "$PY" ocd.py eval data/ocd results/ocd/r50.jsonl results/ocd/metrics.json
  "$PY" make_figures.py results ../figures
}

steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then steps=(evaluate); fi
if [ "${steps[0]}" = all ]; then steps=(weights inference ablations evaluate); fi
setup
for s in "${steps[@]}"; do
  case "$s" in
    setup) ;;
    weights|inference|ablations|evaluate) echo "=== $s ==="; "$s" ;;
    *) echo "Unknown step: $s (use evaluate, weights, inference, ablations or all)"; exit 1 ;;
  esac
done

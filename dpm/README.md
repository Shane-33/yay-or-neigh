# DPM Inference

This folder contains the Python implementation of the released pretrained DPM object and visual-phrase detectors. For later comparison and reduce discrepancy with the UIUC paper, it runs inference and does not train the DPM models. The contextual decoder is not included during this process.

The CPU inference path is the validated reference. An **experimental CUDA scoring backend** is also provided below: feature-pyramid/HOG construction still runs on the CPU, while DPM score computation runs on one CUDA GPU. The GPU path is resumable, but it has not yet been benchmarked across the full dataset or against the multiprocessing CPU runner. (The GPU version regarding its backend and batch runner is entirely developed by coding agent, please verify before directly running on the full dataset.)

Checks during exploration phase: Several DPM modules include self-checks and demonstration routines. They are kept in their current files temporaraily for now. The batch runner imports these modules without running their standalone checks, so python run_dpm_batch_parallel.py --split all --workers 12 runs batch inference as expected. The checks run only when you launch a module’s test entry point directly.

## Files

Keep these files together in this folder:

- `config.py`, `dataset.py`, `detector.py`
- `dpm_features.py`, `dpm_inference.py`, `inspect_models.py`
- `nms.py`, `evaluation.py`, `visualize.py`
- `run_dpm_batch_parallel.py` for resumable parallel CPU inference
- `dpm_inference_GPU.py` and `run_dpm_batch_GPU.py` for experimental single-GPU inference

`visualize.py` is imported by `nms.py`. The runner imports the main detector and dataset modules, which in turn use the other DPM modules above.

`visual_phrase_models/` contains the 25 pretrained `*_final.mat` model files. The full-category commands below need all 25. A category-limited run only needs the corresponding model files.

## Dataset layout

`config.py` builds data paths relative to this folder. For image inference, place the UIUC dataset (directly downloadable from https://vision.cs.uiuc.edu/phrasal/ without modification) here or change the path in the files:

```text
dpm/
  UIUC_PhrasalRecognitionDataset/
    VOC3000/
      JPEGImages/
      ImageSets/Main/
        train.txt
        test.txt
      Annotations/       # needed for evaluation/decoder training
      groundtruth.mat    # needed for evaluation/decoder training
```

The dataset is not included in this source folder. Keep its usage and redistribution terms in mind when obtaining or sharing it. If your local copy is elsewhere, update the paths in `config.py` or place the data in the structure shown above.

## Environment

Use Python on Windows with the following packages:

```powershell
python -m pip install numpy scipy pillow matplotlib
```

Run commands from the `dpm` folder so the local modules and relative paths resolve as expected. Use the same Python environment for installing packages and running the commands.

## Run a small inference job

Run three categories on one image:

```powershell
python detector.py --image 3000_000061 --categories person horse person_riding_horse
```

By default, detections use each pretrained model's threshold, remain uncapped, and are saved as raw detections without NMS. To also apply NMS to the returned detections:

```powershell
python detector.py --image 3000_000061 --categories person horse person_riding_horse --nms --nms-threshold 0.5
```

The raw cache is written under `results/detections/dpm_raw/<category>/`. NMS does not replace the raw cached detections. Use `--force` to recompute and overwrite cache entries for the selected image/category pairs.

## Run and resume a batch

Start with a small training-split run:

```powershell
python run_dpm_batch_parallel.py --split train --limit 10 --workers 8
```

Run the first 300 training images across all 25 models:

```powershell
python run_dpm_batch_parallel.py --split train --limit 300 --workers 8
```

The runner defaults to all 25 categories, uses each model's own threshold, leaves NMS off, and caches results per image/category. If interrupted, rerun the same command; valid cache entries are reused. To extend the run to the first 600 images:

```powershell
python run_dpm_batch_parallel.py --split train --limit 600 --workers 8
```

This processes a deterministic prefix of the split. Increase `--workers` only if the teammate's CPU has enough cores and memory. Do not pass `--force` when resuming, since it recomputes matching cached results.

To select categories explicitly:

```powershell
python run_dpm_batch_parallel.py --split train --limit 300 --workers 8 --categories person horse person_riding_horse
```

These commands produce raw DPM candidates for the selected training images. Keep any images used to fit decoder parameters in the training split; reserve the official test split for final evaluation.

## Experimental GPU batch workflow

Install a CUDA-enabled PyTorch build in the same environment as the regular dependencies. The GPU path was previously checked on this machine with Python 3.14.7 and PyTorch `2.14.1+cu132`; select a wheel compatible with the teammate's Python version and NVIDIA driver. For that tested setup:

```powershell
python -m pip install numpy scipy pillow matplotlib
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Start with one image and one category:

```powershell
python run_dpm_batch_GPU.py --split train --limit 1 --categories person_riding_horse
```

Run every image and all 25 categories on the selected split:

```powershell
python run_dpm_batch_GPU.py --split all
```

This runner uses one Python process and one GPU. It uses each model's pretrained threshold, leaves NMS off, and caches raw detections separately under `results/detections/dpm_raw_GPU/`; CPU cache entries are not reused as GPU results. If interrupted, rerun the same command to resume from valid GPU cache entries. Increase `--limit` to extend a split prefix. Use `--device cuda:0` to select a specific GPU, or `--force` to recompute cached pairs.

Use `--split train` if these detections will be used to fit the contextual decoder; keep `test` images held out for final evaluation. `--split all` intentionally includes both official splits.

The current GPU backend keeps resize and HOG pyramid construction on the CPU and computes filter scores, deformation transforms, and grammar scores on CUDA. It uses float64 for close numeric parity. The earlier one-image/category parity check is not full-dataset validation, and a faster runtime than the 12-worker CPU implementation has not been established. For a long run, first compare a representative sample against CPU and measure the actual speed on the target machine.

## Output and coordinates

Each raw detection cache entry records the image ID, category, bounding box, score, mixture component, and feature-pyramid level. Bounding boxes use one-based, inclusive coordinates `(xmin, ymin, xmax, ymax)`. Cache metadata identifies the model and inference settings; do not combine results generated with different models or settings without recording the difference.

## MATLAB comparison artifacts

The `comparison/` folder includes major files for reference and stores:

- `compare_matlab_cross_models.py`: the comparison script
- `results/cross_model_validation.log`: saved report
- `results/matlab_reference/cross_model_validation.mat`: MATLAB reference detections

The saved report covers 18 image/model cases and reports matching detections and bounding boxes, with a maximum score difference of about `2.70e-8`.

The comparison script currently looks for its MAT reference under `dpm/results/matlab_reference/`, while the saved MAT file is under `dpm/comparison/results/matlab_reference/`. The saved artifacts can be inspected as-is; to rerun the comparison, update `REFERENCE_FILE` in the script to point to its sibling `results/matlab_reference/cross_model_validation.mat` (or place a copy at the path the script currently expects). The comparison artifacts are not required for ordinary inference.

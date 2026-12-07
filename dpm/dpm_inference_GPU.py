"""CUDA scoring backend for the validated CPU DPM inference implementation.

The image resize/HOG pyramid remains on CPU in this first backend. Terminal
filter scoring, deformation transforms, structural score composition, and root
component selection run on CUDA. The CPU implementation remains the reference.
"""

from dataclasses import replace
import time

import numpy as np
import torch
import torch.nn.functional as torch_functional

from dpm_features import build_model_pyramid
from dpm_inference import DPMDetection, DPMInference
from inspect_models import as_items


class DPMInferenceGPU(DPMInference):
    """DPM model inference with score maps and grammar inference on CUDA."""

    def __init__(self, category, device="cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available to PyTorch. Install a CUDA-enabled "
                "PyTorch build and verify torch.cuda.is_available()."
            )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("DPMInferenceGPU requires a CUDA device.")
        super().__init__(category)

    def build_gpu_pyramid(self, image):
        """Build the validated CPU pyramid, then upload its levels once."""
        cpu_pyramid = build_model_pyramid(image, self.model)
        gpu_levels = [
            None
            if level is None
            else replace(
                level,
                features=torch.as_tensor(
                    np.asarray(level.features),
                    dtype=torch.float64,
                    device=self.device,
                ),
            )
            for level in cpu_pyramid.levels
        ]
        return replace(cpu_pyramid, levels=gpu_levels)

    def score_terminal(self, symbol, level):
        filter_id = int(symbol.filter)
        filt = self.filters[filter_id - 1]
        features = self.pyramid.levels[level].features
        weights = torch.as_tensor(
            np.asarray(filt.w),
            dtype=torch.float64,
            device=self.device,
        )

        # PyTorch convolution is cross-correlation, matching the CPU routine's
        # reversed-kernel FFT convolution followed by valid crop.
        response = torch_functional.conv2d(
            features.permute(2, 0, 1).unsqueeze(0),
            weights.permute(2, 0, 1).unsqueeze(0),
        )[0, 0]

        score_height, score_width = self.get_score_shape(level)
        return response[:score_height, :score_width].contiguous()

    def deformation_transform_1d(self, scores, quadratic, linear, axis):
        moved = scores.movedim(axis, -1).contiguous()
        length = moved.shape[-1]
        flat = moved.reshape(-1, length)
        positions = torch.arange(length, dtype=torch.float64, device=self.device)
        displacement = positions[:, None] - positions[None, :]
        costs = quadratic * displacement.square() + linear * displacement
        transformed = torch.empty_like(flat)

        # Bound the temporary candidate tensor for the 8 GB laptop GPU.
        max_elements = 16 * 1024 * 1024
        rows_per_batch = max(1, min(256, max_elements // (length * length)))
        for start in range(0, flat.shape[0], rows_per_batch):
            stop = min(start + rows_per_batch, flat.shape[0])
            candidates = flat[start:stop, None, :] - costs[None, :, :]
            transformed[start:stop] = candidates.max(dim=2).values

        transformed = transformed.reshape(moved.shape)
        return transformed.movedim(-1, axis).contiguous()

    def score_deformation(self, rule, level):
        rhs = np.asarray(rule.rhs, dtype=int).ravel()
        if len(rhs) != 1:
            raise ValueError("Deformation rule must have one child.")

        child_scores = self.score_symbol(int(rhs[0]), level)
        deformation = getattr(rule, "def")
        wx2, wx, wy2, wy = np.asarray(deformation.w, dtype=np.float64).ravel()
        horizontal = self.deformation_transform_1d(
            child_scores, float(wx2), float(wx), axis=1
        )
        scores = self.deformation_transform_1d(
            horizontal, float(wy2), float(wy), axis=0
        )
        return scores + self.get_offset(rule)

    def score_structural(self, rule, level):
        parent_height, parent_width = self.get_score_shape(level)
        scores = torch.full(
            (parent_height, parent_width),
            self.get_offset(rule),
            dtype=torch.float64,
            device=self.device,
        )
        rhs = np.asarray(rule.rhs, dtype=int).ravel()
        anchors = as_items(rule.anchor)
        if len(rhs) != len(anchors):
            raise ValueError("Number of children and anchors differ.")

        for child_id, anchor in zip(rhs, anchors):
            ax, ay, ds = np.asarray(anchor, dtype=int).ravel()
            child_level = level - int(ds) * self.interval
            if not self.valid_level(child_level):
                return torch.full_like(scores, -torch.inf)

            child_scores = self.score_symbol(int(child_id), child_level)
            step = 2 ** int(ds)
            xs = (
                torch.arange(parent_width, device=self.device) * step
                + int(ax)
                - (step - 1) * self.pyramid.padx
            )
            ys = (
                torch.arange(parent_height, device=self.device) * step
                + int(ay)
                - (step - 1) * self.pyramid.pady
            )
            valid_x = (xs >= 0) & (xs < child_scores.shape[1])
            valid_y = (ys >= 0) & (ys < child_scores.shape[0])
            sampled = child_scores.index_select(
                0, ys.clamp(0, child_scores.shape[0] - 1)
            ).index_select(1, xs.clamp(0, child_scores.shape[1] - 1))
            valid = valid_y[:, None] & valid_x[None, :]
            scores = scores + sampled.masked_fill(~valid, -torch.inf)

        return scores

    def score_rule(self, rule, level):
        rule_type = str(rule.type)
        if rule_type == "D":
            return self.score_deformation(rule, level)
        if rule_type == "S":
            return self.score_structural(rule, level)
        raise ValueError(f"Unknown rule type: {rule_type}")

    def score_symbol(self, symbol_id, level):
        key = (int(symbol_id), int(level))
        if key in self.score_cache:
            return self.score_cache[key]

        symbol = self.symbols[symbol_id - 1]
        symbol_type = str(symbol.type)
        if symbol_type == "T":
            scores = self.score_terminal(symbol, level)
        elif symbol_type == "N":
            rules = self.get_rules(symbol_id)
            if not rules:
                raise ValueError(f"No rules for symbol {symbol_id}")
            scores = None
            for rule in rules:
                rule_scores = self.score_rule(rule, level)
                scores = (
                    rule_scores
                    if scores is None
                    else torch.maximum(scores, rule_scores)
                )
        else:
            raise ValueError(f"Unknown symbol type: {symbol_type}")

        self.score_cache[key] = scores
        return scores

    def detect(
        self,
        image,
        image_id="unknown",
        threshold=None,
        max_detections=None,
        clip=True,
        verbose=False,
    ):
        if threshold is None:
            threshold = self.threshold
        threshold = float(threshold)

        torch.cuda.synchronize(self.device)
        start_time = time.perf_counter()
        self.score_cache.clear()
        self.pyramid = self.build_gpu_pyramid(image)
        start_rules = self.get_rules(self.start)
        detections = []

        for level in range(self.interval, len(self.pyramid.levels)):
            if not self.valid_level(level):
                continue

            self.score_cache.clear()
            best_scores = None
            best_components = None
            for component_index, rule in enumerate(start_rules):
                scores = self.score_rule(rule, level)
                if best_scores is None:
                    best_scores = scores.clone()
                    best_components = torch.zeros(
                        scores.shape, dtype=torch.int32, device=self.device
                    )
                else:
                    better = scores > best_scores
                    best_scores = torch.where(better, scores, best_scores)
                    best_components = torch.where(
                        better,
                        torch.full_like(best_components, component_index),
                        best_components,
                    )

            if best_scores is None:
                continue

            # Move only the root score/component maps to CPU for box decoding.
            score_map = best_scores.detach().cpu().numpy()
            component_map = best_components.detach().cpu().numpy()
            ys, xs = np.where(np.isfinite(score_map) & (score_map > threshold))
            for y, x in zip(ys, xs):
                component_index = int(component_map[y, x])
                bbox = self.location_to_bbox(
                    x=int(x),
                    y=int(y),
                    level=level,
                    detwindow=start_rules[component_index].detwindow,
                    clip=clip,
                )
                if bbox is not None:
                    detections.append(
                        DPMDetection(
                            image_id=image_id,
                            category=self.category,
                            bbox=bbox,
                            score=float(score_map[y, x]),
                            component=component_index + 1,
                            level=level,
                        )
                    )

            if verbose:
                print(f"Level {level:2d}: {len(xs)} candidates")

        self.score_cache.clear()
        detections.sort(key=lambda detection: detection.score, reverse=True)
        if max_detections is not None:
            detections = detections[:max_detections]

        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start_time
        if verbose:
            print(f"CUDA inference time: {elapsed:.2f} seconds")
        return detections

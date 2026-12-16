"""Build and verify one-vs-rest hyperplanes, then greedily cover each digit."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .cover import greedy_cover
from .evaluate import SIGN_TOLERANCE
from .geometry import centroid_normals, literal_planes
from .neighbors import nearest_other_class


@dataclass
class Candidates:
    normals: np.ndarray
    biases: np.ndarray
    coverage: np.ndarray
    anchor_positions: np.ndarray


@dataclass
class ClassFit:
    normals: np.ndarray
    biases: np.ndarray
    anchor_indices: np.ndarray
    methods: np.ndarray
    newly_covered: np.ndarray
    metrics: dict


def audit_training_patterns(images: np.ndarray, labels: np.ndarray) -> dict:
    packed = np.packbits(images, axis=1)
    unique, groups = np.unique(packed, axis=0, return_inverse=True)
    smallest_label = np.full(len(unique), 10, dtype=np.int64)
    largest_label = np.full(len(unique), -1, dtype=np.int64)
    np.minimum.at(smallest_label, groups, labels)
    np.maximum.at(largest_label, groups, labels)
    conflicts = smallest_label != largest_label
    return {
        "unique_binary_patterns": len(unique),
        "conflicting_patterns": int(conflicts.sum()),
        "images_with_conflicting_labels": int(conflicts[groups].sum()),
    }


def certify_candidates(
    normals: torch.Tensor,
    reference_biases: torch.Tensor | None,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    anchor_positions: np.ndarray,
    *,
    batch_size: int,
) -> tuple[Candidates, dict]:
    """Shift each reference plane and retain only globally rejecting candidates."""
    valid_batches, bias_batches, coverage_batches = [], [], []
    counts = {
        "candidates": len(normals),
        "invalid_normal": 0,
        "anchor_not_positive": 0,
        "nonclass_rejection_failed": 0,
        "valid": 0,
    }

    for start in range(0, len(normals), batch_size):
        end = min(start + batch_size, len(normals))
        weights = normals[start:end]
        anchor_rows = torch.as_tensor(anchor_positions[start:end], device=weights.device)
        norms = torch.linalg.vector_norm(weights, dim=1)
        usable = torch.isfinite(norms) & (norms > 0)
        if reference_biases is not None:
            usable &= torch.isfinite(reference_biases[start:end])
        counts["invalid_normal"] += len(weights) - int(usable.sum().item())
        if not usable.any():
            continue

        weights = weights[usable]
        # Boundaries are evaluated in signed-distance units for both constructions.
        tolerance = SIGN_TOLERANCE * norms[usable]
        positive_scores = weights @ positives.T
        largest_negative = (weights @ negatives.T).amax(dim=1)
        if reference_biases is None:
            base_bias = largest_negative
        else:
            base_bias = reference_biases[start:end][usable]

        above_base = positive_scores > base_bias[:, None] + tolerance[:, None]
        nearest_positive = positive_scores.masked_fill(~above_base, torch.inf).amin(dim=1)
        biases = base_bias + (nearest_positive - base_bias) / 2
        covered = positive_scores > biases[:, None] + tolerance[:, None]
        covers_anchor = covered.gather(1, anchor_rows[usable, None]).flatten()
        rejects_other_class = largest_negative < biases - tolerance
        valid = covers_anchor & rejects_other_class

        counts["anchor_not_positive"] += int((~covers_anchor).sum().item())
        counts["nonclass_rejection_failed"] += int((covers_anchor & ~rejects_other_class).sum().item())
        counts["valid"] += int(valid.sum().item())
        batch_rows = torch.arange(start, end, device=weights.device)[usable][valid]
        valid_batches.append(batch_rows.cpu().numpy())
        bias_batches.append(biases[valid].cpu().numpy())
        coverage_batches.append(covered[valid].cpu().numpy())

    if valid_batches:
        valid_rows = np.concatenate(valid_batches)
        biases = np.concatenate(bias_batches)
        coverage = np.concatenate(coverage_batches)
    else:
        valid_rows = np.empty(0, dtype=np.int64)
        biases = np.empty(0, dtype=np.float64)
        coverage = np.empty((0, len(positives)), dtype=np.bool_)

    valid_normals = normals[torch.as_tensor(valid_rows, device=normals.device)].cpu().numpy()
    return Candidates(valid_normals, biases, coverage, anchor_positions[valid_rows]), counts


def fit_digit(
    binary_images: np.ndarray,
    images: torch.Tensor,
    labels: np.ndarray,
    digit: int,
    *,
    method: str,
    batch_size: int,
    workers: int,
    power: float = 1.0,
    hull_steps: int = 0,
) -> ClassFit:
    start = perf_counter()
    anchor_indices = np.flatnonzero(labels == digit)
    negative_indices = np.flatnonzero(labels != digit)
    anchor_positions = np.arange(len(anchor_indices), dtype=np.int64)
    positives = images[torch.as_tensor(anchor_indices, device=images.device)].to(torch.float64)
    negatives = images[torch.as_tensor(negative_indices, device=images.device)].to(torch.float64)
    neighbors = nearest_other_class(images, labels, anchor_indices, digit, batch_size=batch_size)
    neighbor_seconds = perf_counter() - start

    remaining = np.ones(len(anchor_indices), dtype=np.bool_)
    chosen_normals, chosen_biases, chosen_anchors, chosen_methods, gains = [], [], [], [], []
    phases = ("literal", "centroid") if method == "hybrid" else (method,)
    phase_metrics = {}

    for phase in phases:
        if not remaining.any():
            break

        phase_start = perf_counter()
        device = images.device
        reference_biases = None
        if phase == "literal":
            weights, biases, ranks = literal_planes(binary_images, anchor_indices, neighbors, workers=workers)
            normals = torch.as_tensor(weights, device=device)
            reference_biases = torch.as_tensor(biases, device=device)
        else:
            normals = centroid_normals(images, anchor_indices, neighbors, power=power, hull_steps=hull_steps)

        candidates, counts = certify_candidates(
            normals, reference_biases, positives, negatives, anchor_positions, batch_size=batch_size,
        )
        selected, step_gains, remaining = greedy_cover(candidates.coverage, candidates.anchor_positions, remaining)
        chosen_normals.append(candidates.normals[selected])
        chosen_biases.append(candidates.biases[selected])
        chosen_anchors.append(anchor_indices[candidates.anchor_positions[selected]])
        chosen_methods.extend([phase] * len(selected))
        gains.extend(step_gains)

        counts.update(
            selected=len(selected), newly_covered=sum(step_gains),
            remaining=int(remaining.sum()), seconds=perf_counter() - phase_start,
        )
        if phase == "literal":
            counts.update(neighbor_rank_min=int(ranks.min()), neighbor_rank_max=int(ranks.max()))
        phase_metrics[phase] = counts
        print(
            f"  {phase}: {counts['valid']:,}/{counts['candidates']:,} valid candidates, "
            f"{counts['selected']:,} selected, {counts['remaining']:,} images uncovered "
            f"({counts['seconds']:.1f}s)", flush=True,
        )

    return ClassFit(
        normals=np.concatenate(chosen_normals),
        biases=np.concatenate(chosen_biases),
        anchor_indices=np.concatenate(chosen_anchors),
        methods=np.asarray(chosen_methods, dtype="U8"),
        newly_covered=np.asarray(gains, dtype=np.int64),
        metrics={
            "digit": digit,
            "training_patterns": len(anchor_indices),
            "perceptrons": len(gains),
            "covered_by_greedy": int((~remaining).sum()),
            "uncovered_by_greedy": int(remaining.sum()),
            "neighbor_seconds": neighbor_seconds,
            "phases": phase_metrics,
            "seconds": perf_counter() - start,
        },
    )

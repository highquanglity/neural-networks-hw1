"""Use selected plane anchors to resolve ambiguous digit predictions."""

from itertools import product
from math import isfinite

import numpy as np
import torch
from torch.nn.functional import pad

from .evaluate import DIGITS, SIGN_TOLERANCE


def _translations(query: torch.Tensor):
    padded = pad(query.reshape(-1, 28, 28), (1, 1, 1, 1))
    for dy, dx in product((-1, 0, 1), repeat=2):
        steps = abs(dy) + abs(dx)
        if steps:
            shifted = padded[:, 1 + dy:29 + dy, 1 + dx:29 + dx].reshape(-1, 784)
            yield shifted, steps


def _anchor_distances(query: torch.Tensor, anchors: torch.Tensor, shift_cost: float | None) -> torch.Tensor:
    anchor_ones = anchors.sum(dim=1)

    def hamming(pixels: torch.Tensor) -> torch.Tensor:
        return pixels.sum(dim=1, keepdim=True) + anchor_ones - 2 * (pixels @ anchors.T)

    distances = hamming(query)
    if shift_cost is None:
        return distances

    for shifted, steps in _translations(query):
        distances = torch.minimum(distances, hamming(shifted) + shift_cost * steps)
    return distances


def _calibrate_literal(margins: torch.Tensor, literal: torch.Tensor | None, scale: float) -> None:
    if literal is not None:
        local = margins[:, literal]
        margins[:, literal] = torch.where(local > 0, local * scale, local / scale)


@torch.no_grad()
def decode_class_scores(
    images: torch.Tensor,
    weights: np.ndarray,
    biases: np.ndarray,
    plane_labels: np.ndarray,
    anchors: np.ndarray,
    *,
    anchor_weight: float = 8 / 150,
    anchor_neighbors: int = 3,
    shift_cost: float | None = None,
    view_weight: float = 0.0,
    literal_mask: np.ndarray | None = None,
    literal_scale: float = 1.0,
    batch_size: int = 1024,
) -> np.ndarray:
    """Rank ambiguous classes using normalized margins and nearby plane anchors.

    Keep a unique positive class, rank only positive classes if several fire,
    and compare all classes if none fire. Distances are Hamming pixel counts.
    An optional one-pixel shift costs ``shift_cost`` distance units per axis.
    ``view_weight`` adds the median class margin over the eight shifted views.
    These scores are for decoding. Training plane signs use the original weights
    and biases.
    """
    if not isfinite(anchor_weight) or anchor_weight < 0 or not 0 < literal_scale <= 1 or batch_size < 1 or anchor_neighbors < 1:
        raise ValueError("Invalid anchor weight, anchor neighbor count, literal scale, or batch size.")
    if images.ndim != 2 or weights.ndim != 2 or weights.shape != anchors.shape or weights.shape[1] != images.shape[1]:
        raise ValueError("Each plane needs one anchor matching the image dimensions.")
    if shift_cost is not None and (not isfinite(shift_cost) or shift_cost < 0 or images.shape[1] != 784):
        raise ValueError("Shifting anchors needs 28-by-28 images and a nonnegative cost.")
    if not isfinite(view_weight) or view_weight < 0 or (view_weight and images.shape[1] != 784):
        raise ValueError("Translated score views need 28-by-28 images and a nonnegative weight.")
    if biases.shape != (len(weights),) or plane_labels.shape != biases.shape:
        raise ValueError("Each plane needs one bias and one digit label.")
    if not np.issubdtype(plane_labels.dtype, np.integer) or np.any((plane_labels < 0) | (plane_labels >= DIGITS)):
        raise ValueError("Plane labels must be integer digits 0 through 9.")
    if literal_mask is not None and literal_mask.shape != biases.shape:
        raise ValueError("The literal-plane mask must match the plane labels.")

    norms = np.linalg.norm(weights, axis=1)
    if np.any(~np.isfinite(norms) | (norms == 0)) or np.any(~np.isfinite(biases)):
        raise ValueError("Planes need finite, nonzero normals and finite biases.")

    device = images.device
    normals = torch.as_tensor(weights / norms[:, None], dtype=torch.float64, device=device)
    thresholds = torch.as_tensor(biases / norms, dtype=torch.float64, device=device)
    anchor_pixels = torch.as_tensor(anchors, dtype=torch.float32, device=device)
    groups = [torch.as_tensor(np.flatnonzero(plane_labels == digit), device=device) for digit in range(DIGITS)]
    literal = None
    if literal_mask is not None and literal_scale < 1:
        literal = torch.as_tensor(literal_mask, dtype=torch.bool, device=device)
    all_scores = np.empty((len(images), DIGITS), dtype=np.float64)

    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        margins = batch.to(torch.float64) @ normals.T - thresholds
        raw_scores = torch.full((len(batch), DIGITS), -torch.inf, dtype=torch.float64, device=device)
        for digit, group in enumerate(groups):
            if group.numel():
                raw_scores[:, digit] = margins[:, group].amax(dim=1)

        active = raw_scores > SIGN_TOLERANCE
        ambiguous = active.sum(dim=1) != 1
        scores = raw_scores.clone()
        if ambiguous.any() and (anchor_weight or view_weight or literal is not None):
            ambiguous_margins = margins[ambiguous]
            _calibrate_literal(ambiguous_margins, literal, literal_scale)
            query = batch[ambiguous]

            if anchor_weight:
                distances = _anchor_distances(query.to(torch.float32), anchor_pixels, shift_cost)

            if view_weight:
                views = torch.empty((8, len(query), DIGITS), dtype=torch.float64, device=device)
                for i, (shifted, _) in enumerate(_translations(query)):
                    shifted_margins = shifted.to(torch.float64) @ normals.T - thresholds
                    _calibrate_literal(shifted_margins, literal, literal_scale)
                    for digit, group in enumerate(groups):
                        if group.numel():
                            views[i, :, digit] = shifted_margins[:, group].amax(dim=1)

            for digit, group in enumerate(groups):
                if group.numel():
                    digit_scores = ambiguous_margins[:, group].amax(dim=1)
                    if anchor_weight:
                        count = min(anchor_neighbors, group.numel())
                        nearest = distances[:, group].topk(count, dim=1, largest=False).values
                        digit_scores -= anchor_weight * nearest.mean(dim=1, dtype=torch.float64)
                    if view_weight:
                        ranked = views[:, :, digit].sort(dim=0).values
                        digit_scores += view_weight * ranked[3:5].mean(dim=0)
                    scores[ambiguous, digit] = digit_scores

        scores.masked_fill_(active.any(dim=1, keepdim=True) & ~active, -torch.inf)
        all_scores[start:start + len(batch)] = scores.cpu().numpy()
    return all_scores

"""Candidate normals for the literal and centroid constructions."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import isfinite

import numpy as np
from scipy.linalg import qr, svd
from threadpoolctl import threadpool_limits
import torch


PLANE_TOLERANCE = 1e-9
MIN_OUTWARD_WEIGHT = 1e-5


def _nearest_hull_point(
    neighbors: torch.Tensor, anchors: torch.Tensor, centroid: torch.Tensor, steps: int,
) -> torch.Tensor:
    """Move the centroid toward the nearest point in the local negative convex hull."""
    point = centroid
    batch = torch.arange(len(anchors), device=anchors.device)
    for _ in range(steps):
        residual = anchors - point
        projections = torch.bmm(neighbors, residual.unsqueeze(2)).squeeze(2)
        vertex = neighbors[batch, projections.argmax(dim=1)]
        direction = vertex - point
        length_squared = direction.square().sum(dim=1)
        step = (residual * direction).sum(dim=1) / length_squared.clamp_min(1e-12)
        point = torch.lerp(point, vertex, step.clamp(0, 1).unsqueeze(1))
    return point


@torch.no_grad()
def centroid_normals(
    images: torch.Tensor,
    anchor_indices: np.ndarray,
    neighbors: np.ndarray,
    *,
    batch_size: int = 128,
    power: float = 1.0,
    hull_steps: int = 0,
) -> torch.Tensor:
    """Return outward normals for the binary anchors.

    The default keeps the integer-scaled centroid with a binary tie-break.
    Other powers change the relative weight of locally discriminative pixels.
    Convex-hull steps start at the centroid and take exact line searches along
    Frank-Wolfe directions toward a local negative vertex.
    """
    if not isfinite(power) or power < 0 or hull_steps < 0:
        raise ValueError("Normal power and hull steps must be finite and nonnegative.")

    count, dimension = len(anchor_indices), images.shape[1]
    neighbor_count = neighbors.shape[1]
    normals = torch.empty((count, dimension), dtype=torch.float64, device=images.device)
    for start in range(0, count, batch_size):
        stop = start + batch_size
        anchor_batch = torch.as_tensor(anchor_indices[start:stop], dtype=torch.long, device=images.device)
        anchors = images[anchor_batch]
        outward_sign = 2 * anchors.to(torch.float64) - 1
        if power == 0:
            normals[start:stop] = outward_sign
            continue

        neighbor_batch = torch.as_tensor(neighbors[start:stop], dtype=torch.long, device=images.device)
        local_negatives = images[neighbor_batch]
        neighbor_sums = local_negatives.sum(dim=1, dtype=torch.float32)
        if power == 1 and hull_steps == 0:
            primary = (dimension + 1) * (neighbor_count * anchors.to(torch.float64) - neighbor_sums)
            normals[start:stop] = primary + outward_sign
        else:
            centroid = neighbor_sums / neighbor_count
            reference = _nearest_hull_point(local_negatives, anchors, centroid, hull_steps)
            magnitude = (anchors.to(torch.float64) - reference).abs().pow(power)
            # A nonzero weight at every pixel makes each distinct binary vector
            # score strictly below its anchor, even on locally constant pixels.
            normals[start:stop] = outward_sign * (magnitude + MIN_OUTWARD_WEIGHT)
    return normals


def _numerical_rank(pivots: np.ndarray, shape: tuple[int, ...]) -> int:
    cutoff = max(shape) * np.finfo(np.float64).eps * pivots[0]
    return int(np.count_nonzero(pivots > cutoff))


def _literal_plane(
    indices: tuple[int, np.ndarray],
    *,
    images: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    anchor_index, neighbor_indices = indices
    points = images[neighbor_indices]
    reference = points[0]
    anchor_delta = images[anchor_index].astype(np.float64) - reference
    normal = anchor_delta.copy()
    rank = 0

    # Constant columns contribute nothing to the neighbors' row space.
    varying = np.any(points[1:] != reference, axis=0)
    if varying.any():
        differences = points[1:, varying].astype(np.float64) - reference[varying]
        q, r, _ = qr(differences.T, mode="economic", pivoting=True, check_finite=False)
        rank = _numerical_rank(np.abs(r.diagonal()), differences.shape)
        basis = q[:, :rank]
        active_delta = anchor_delta[varying]
        normal[varying] = active_delta - basis @ (basis.T @ active_delta)

        # Refit with SVD if the projected direction fails the plane residual.
        length = np.linalg.norm(normal)
        residual = np.max(np.abs(differences @ normal[varying]))
        if length > PLANE_TOLERANCE and residual > PLANE_TOLERANCE * length:
            _, singular_values, right = svd(differences, full_matrices=False, check_finite=False)
            rank = _numerical_rank(singular_values, differences.shape)
            basis = right[:rank].T
            normal[varying] = active_delta - basis @ (basis.T @ active_delta)
            length = np.linalg.norm(normal)
            if np.max(np.abs(differences @ normal[varying])) > PLANE_TOLERANCE * length:
                return np.full_like(normal, np.nan), np.nan, rank

    length = np.linalg.norm(normal)
    if length <= PLANE_TOLERANCE:
        return np.full_like(normal, np.nan), np.nan, rank
    normal /= length
    if anchor_delta @ normal <= PLANE_TOLERANCE:
        return np.full_like(normal, np.nan), np.nan, rank
    return normal, float(reference @ normal), rank


def literal_planes(
    images: np.ndarray,
    anchor_indices: np.ndarray,
    neighbors: np.ndarray,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return oriented unit normals, ancillary biases, and neighborhood ranks.

    A NaN normal and bias indicate that no usable direction was found. In
    particular, if the anchor lies in the neighbors' affine span, every
    hyperplane through the neighbors also contains the anchor.
    """
    count, dimension = len(anchor_indices), images.shape[1]
    normals = np.empty((count, dimension), dtype=np.float64)
    biases = np.empty(count, dtype=np.float64)
    ranks = np.empty(count, dtype=np.int32)
    fit = partial(_literal_plane, images=images)
    indices = zip(anchor_indices, neighbors, strict=True)

    with threadpool_limits(limits=1, user_api="blas"):
        if workers == 1:
            for i, (normal, bias, rank) in enumerate(map(fit, indices)):
                normals[i], biases[i], ranks[i] = normal, bias, rank
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, (normal, bias, rank) in enumerate(pool.map(fit, indices)):
                    normals[i], biases[i], ranks[i] = normal, bias, rank
    return normals, biases, ranks

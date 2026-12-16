"""Exact nearest other-class MNIST neighbors on CPU or CUDA."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def nearest_other_class(
    images: torch.Tensor,
    labels: np.ndarray,
    anchor_indices: np.ndarray,
    target: int,
    *,
    count: int = 784,
    batch_size: int = 512,
) -> np.ndarray:
    """Find nearest non-target row indices, ordered by Hamming distance then row index.

    Images must be 0/1 float32 rows on the desired device. Binary products and
    their MNIST-sized sums are exact in float32. Only one batch of distances to
    the other-class rows is materialized at a time.
    """
    if images.ndim != 2 or images.dtype != torch.float32:
        raise ValueError("Expected a two-dimensional float32 image tensor")
    row_count, features = images.shape
    if labels.shape != (row_count,) or anchor_indices.ndim != 1:
        raise ValueError("Expected one label per image and a vector of anchor indices")
    if batch_size <= 0:
        raise ValueError("Neighbor batch size must be positive")

    other_indices = np.flatnonzero(labels != target)
    if not 0 < count <= other_indices.size:
        raise ValueError(f"Requested {count} neighbors from {other_indices.size} other-class images")

    anchors = torch.as_tensor(anchor_indices, device=images.device, dtype=torch.long)
    others = torch.as_tensor(other_indices, device=images.device, dtype=torch.long)
    other_images = images.index_select(0, others)
    other_ones = other_images.sum(dim=1)
    key_dtype = torch.int32 if (features + 1) * row_count <= 2**31 else torch.int64
    other_keys = others.to(dtype=key_dtype)
    result = np.empty((len(anchor_indices), count), dtype=np.int32)

    for start in range(0, len(anchor_indices), batch_size):
        stop = min(start + batch_size, len(anchor_indices))
        queries = images.index_select(0, anchors[start:stop])
        with torch.autocast(device_type=images.device.type, enabled=False):
            distances = queries @ other_images.T
        distances.mul_(-2).add_(queries.sum(dim=1, keepdim=True)).add_(other_ones)

        # Each key is unique, so the top-k result is deterministic across ties.
        keys = distances.to(key_dtype).mul_(row_count).add_(other_keys)
        nearest = keys.topk(count, dim=1, largest=False, sorted=True).values
        result[start:stop] = nearest.remainder_(row_count).cpu().numpy()

    return result

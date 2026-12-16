"""Certify exact affine obstructions for two MNIST training anchors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_mnist
from .neighbors import nearest_other_class


ANCHOR_ROWS = (1420, 57404)
CUTOFF = 32


def binary_rank(matrix: np.ndarray) -> int:
    """Row rank over GF(2), using one bit per column."""
    basis: dict[int, int] = {}
    for packed_row in np.packbits(matrix % 2, axis=1, bitorder="little"):
        row = int.from_bytes(packed_row.tobytes(), "little")
        while row:
            pivot = row.bit_length()
            if pivot not in basis:
                basis[pivot] = row
                break
            row ^= basis[pivot]
    return len(basis)


def verify_anchors(data_dir: Path) -> list[dict]:
    train, labels, _, _ = load_mnist(data_dir, cutoff=CUTOFF)
    images = torch.as_tensor(train, dtype=torch.float32)
    results = []
    for row in ANCHOR_ROWS:
        label = int(labels[row])
        neighbors = nearest_other_class(images, labels, np.array([row]), label)[0]
        points = train[neighbors].astype(np.int8)
        differences = points[1:] - points[0]
        delta = train[row].astype(np.int8) - points[0]
        augmented = np.vstack((differences, delta))

        # Exact signed-column equivalence must hold for the anchor as well.
        first = np.argmax(augmented != 0, axis=0)
        signs = augmented[first, np.arange(augmented.shape[1])]
        columns = np.unique((augmented * signs).T, axis=0)
        columns = columns[np.any(columns != 0, axis=1)].T
        rank = binary_rank(columns[:-1])
        if rank != columns.shape[1]:
            raise RuntimeError(f"Could not certify affine containment for row {row}.")

        # A full-rank minor mod 2 has odd, nonzero integer determinant.
        # Full column rank therefore holds over the reals. The anchor
        # delta is in the row span, after applying the same signed expansion
        # to the reduced neighbor differences and anchor delta.
        results.append({
            "anchor_row": row,
            "label": label,
            "neighbor_rows": [int(neighbor) for neighbor in neighbors],
            "first_neighbor_labels": labels[neighbors[:3]].tolist(),
            "first_neighbor_distances": np.count_nonzero(
                train[neighbors[:3]] != train[row], axis=1
            ).tolist(),
            "varying_pixels": int(np.count_nonzero(np.any(differences != 0, axis=0))),
            "retained_columns": columns.shape[1],
            "rank_mod_2": rank,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("hw1_results/affine_witnesses.json"))
    args = parser.parse_args()
    results = verify_anchors(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cutoff": CUTOFF, "witnesses": results}, indent=2) + "\n")
    for sample in results:
        print(f"row {sample['anchor_row']}: exact affine containment, rank {sample['rank_mod_2']}")


if __name__ == "__main__":
    main()

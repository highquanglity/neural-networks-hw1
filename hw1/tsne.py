"""Plot t-SNE for binary MNIST pixels and saved HW1 class margins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tsne_plot import run

from .data import load_mnist
from .decoding import decode_class_scores


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def hw1_features(data: Path, model_dir: Path, device: torch.device) -> tuple:
    with np.load(model_dir / "model.npz") as bank:
        model = dict(bank)
    _, _, pixels, labels = load_mnist(data, cutoff=int(model["cutoff"]))
    images = torch.as_tensor(pixels, device=device, dtype=torch.float32)
    weights, biases, digits = (model[key] for key in ("weights", "biases", "plane_labels"))
    norms = np.linalg.norm(weights, axis=1)
    normal = torch.as_tensor(weights / norms[:, None], device=device)
    intercept = torch.as_tensor(biases / norms, device=device)
    groups = [torch.as_tensor(np.flatnonzero(digits == digit), device=device) for digit in range(10)]
    margins_by_batch = []
    for rows in images.split(1024):
        scores = rows.double() @ normal.T - intercept
        margins_by_batch.append(torch.stack([scores[:, group].amax(1) for group in groups], dim=1).cpu().numpy())
    margins = np.concatenate(margins_by_batch)
    decoder = decode_class_scores(
        images, weights, biases, digits, model["anchor_patterns"],
        anchor_weight=float(model["anchor_weight"]), anchor_neighbors=int(model["anchor_neighbors"]),
        shift_cost=float(model["shift_cost"]), view_weight=float(model["view_weight"]),
        literal_mask=model["plane_methods"] == "literal", literal_scale=float(model["literal_scale"]),
    )
    predictions = decoder.argmax(1)
    expected = json.loads((model_dir / "metrics.json").read_text())["test"]["correct"]
    assert np.count_nonzero(predictions == labels) == expected
    return labels, np.arange(len(labels)), (
        ("Binary MNIST pixels", pixels, predictions, "Refined hybrid decoder"),
        ("Refined hybrid class margins", margins, predictions, "Refined hybrid decoder"),
    )


def plot(data: Path, results: Path, figures: Path, device: str) -> None:
    torch.set_num_threads(8)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    run("hw1", hw1_features(data, results / "hybrid_improved", torch.device(device_name)), results, figures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/mnist")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "hw1_results")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "hw1_report/figures")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    plot(args.data_dir, args.results_dir, args.figure_dir, args.device)


if __name__ == "__main__":
    main()

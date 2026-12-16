"""Evaluate a frozen training-only candidate-pool cover on official MNIST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .data import load_mnist
from .decoding import decode_class_scores
from .evaluate import evaluate_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--results-dir", type=Path, default=Path("hw1_results"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    with np.load(args.results_dir / "candidate_pool_bank.npz") as bank:
        weights, biases, digits, anchors = (
            bank[key] for key in ("weights", "biases", "plane_labels", "anchor_patterns")
        )
    with np.load(args.results_dir / "centroid_improved" / "model.npz") as baseline:
        cutoff = int(baseline["cutoff"])
        decoder = {name: baseline[name].item() for name in (
            "anchor_weight", "anchor_neighbors", "shift_cost", "view_weight",
        )}

    x_fit, y_fit, x_test, y_test = load_mnist(args.data_dir, cutoff=cutoff)
    fit = torch.as_tensor(x_fit, device=device, dtype=torch.float32)
    test = torch.as_tensor(x_test, device=device, dtype=torch.float32)
    training = evaluate_split(fit, y_fit, weights, biases, digits)
    if (training["true_class_positive"] != len(y_fit)
            or training["other_class_rejection_failures"] != 0):
        raise ValueError("The frozen candidate-pool cover failed the training sign audit.")

    scores = decode_class_scores(test, weights, biases, digits, anchors, **decoder)
    evaluation = {
        "planes": len(weights),
        "training": training,
        "official_raw_margin": evaluate_split(test, y_test, weights, biases, digits),
        "official_frozen_decoder": evaluate_split(test, y_test, weights, biases, digits, decision_scores=scores),
    }
    with TemporaryDirectory(dir=args.results_dir) as temporary:
        record = Path(temporary) / "candidate_pool_evaluation.json"
        record.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n")
        record.replace(args.results_dir / record.name)
    print(f"Audited {len(weights):,} planes. Official test: "
          f"{evaluation['official_raw_margin']['correct']:,} raw / "
          f"{evaluation['official_frozen_decoder']['correct']:,} decoded out of {len(y_test):,}.")


if __name__ == "__main__":
    main()

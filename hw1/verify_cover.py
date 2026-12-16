"""Find exact minimum training covers within the two saved refined banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_mnist
from .decoding import decode_class_scores
from .evaluate import SIGN_TOLERANCE, evaluate_split


@torch.no_grad()
def audit(
    model: dict, train: torch.Tensor, labels: np.ndarray, test: torch.Tensor, test_labels: np.ndarray,
) -> dict:
    mandatory = np.zeros(len(model["plane_labels"]), dtype=np.bool_)
    per_digit = []
    for digit in range(10):
        indices = np.flatnonzero(model["plane_labels"] == digit)
        examples = train[labels == digit].double()
        weights = torch.as_tensor(model["weights"][indices], device=train.device)
        biases = torch.as_tensor(model["biases"][indices], device=train.device)
        norms = weights.norm(dim=1)
        incidence = (examples @ weights.T - biases) / norms > SIGN_TOLERANCE
        coverage_count = incidence.sum(dim=1)
        if not (coverage_count > 0).all():
            raise ValueError(f"The saved bank fails to cover digit {digit}.")
        first_plane = incidence.to(torch.int8).argmax(dim=1)
        gains = torch.bincount(first_plane, minlength=len(indices)).cpu().numpy()
        if not np.array_equal(gains, model["newly_covered"][indices]):
            raise ValueError(f"First-positive assignments do not reproduce the gains for digit {digit}.")
        # A plane with a private training image is mandatory in every subset.
        private = incidence[coverage_count == 1].sum(dim=0)
        required = private > 0
        # Here all mandatory planes already cover each class. The private
        # images give a lower bound equal to this feasible subset's size.
        if not incidence[:, required].any(dim=1).all():
            raise ValueError(f"Mandatory planes alone fail to cover digit {digit}.")
        mandatory[indices[required.cpu().numpy()]] = True
        per_digit.append({
            "digit": digit, "saved_planes": len(indices), "mandatory_planes": int(required.sum()),
            "private_images": int(private.sum()), "images_with_overlap": int((coverage_count > 1).sum()),
        })

    weights, biases, digits = (model[key][mandatory] for key in ("weights", "biases", "plane_labels"))
    certification = evaluate_split(train, labels, weights, biases, digits)
    if (certification["true_class_positive"] != len(train)
            or certification["other_class_rejection_failures"] != 0):
        raise ValueError("The reduced bank failed the full training sign check.")

    # The subset has already been fixed using only training labels at this point.
    literal = model["plane_methods"][mandatory] == "literal"
    decoder = decode_class_scores(
        test, weights, biases, digits, model["anchor_patterns"][mandatory],
        anchor_weight=float(model["anchor_weight"]), anchor_neighbors=int(model["anchor_neighbors"]),
        shift_cost=float(model["shift_cost"]), view_weight=float(model["view_weight"]),
        literal_mask=literal, literal_scale=float(model["literal_scale"]),
    )
    return {
        "saved_planes": len(mandatory), "minimum_subset_planes": int(mandatory.sum()),
        "retained_literal_planes": int(literal.sum()), "retained_plane_indices": np.flatnonzero(mandatory).tolist(),
        "training_images_covered": certification["true_class_positive"],
        "training_rejection_failures": certification["other_class_rejection_failures"],
        "saved_bank_images_with_overlap": sum(row["images_with_overlap"] for row in per_digit),
        "official_correct": int((decoder.argmax(1) == test_labels).sum()), "official_count": len(test_labels),
        "per_digit": per_digit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--results-dir", type=Path, default=Path("hw1_results"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    results = {}
    for run in ("centroid_improved", "hybrid_improved"):
        with np.load(args.results_dir / run / "model.npz") as bank:
            model = dict(bank)
        fit, fit_labels, test, test_labels = load_mnist(args.data_dir, cutoff=int(model["cutoff"]))
        train_images = torch.as_tensor(fit, dtype=torch.float32, device=device)
        test_images = torch.as_tensor(test, dtype=torch.float32, device=device)
        results[run] = audit(model, train_images, fit_labels, test_images, test_labels)
    output = args.results_dir / "cover_verification.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    for name, run in results.items():
        print(f"{name}: {run['saved_planes']} to {run['minimum_subset_planes']} planes, "
              f"{run['official_correct']}/{run['official_count']} official test predictions correct")


if __name__ == "__main__":
    main()

"""Run the Homework 1 experiment with `python -m hw1`."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from .data import load_mnist
from .decoding import decode_class_scores
from .evaluate import SIGN_TOLERANCE, evaluate_split
from .train import audit_training_patterns, fit_digit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("hw1_results"))
    parser.add_argument("--method", choices=("hybrid", "literal", "centroid"), default="hybrid",
                        help="Hybrid selects verified literal planes before using centroid planes for the remainder.")
    parser.add_argument("--power", type=float, default=1.0,
                        help="Exponent on the contrast between the anchor and its nearby negatives.")
    parser.add_argument("--hull-steps", type=int, default=0,
                        help="Iterations toward the closest point in the convex hull of the nearby negatives.")
    parser.add_argument("--decoder", choices=("margin", "anchor"), default="margin",
                        help="Use the raw margin or use nearby plane anchors to resolve ambiguous signs.")
    parser.add_argument("--anchor-weight", type=float, default=8 / 150,
                        help="Cost per Hamming pixel in the anchor decoder.")
    parser.add_argument("--anchor-neighbors", type=int, default=3,
                        help="Number of nearest plane anchors averaged for each class.")
    parser.add_argument("--shift-cost", type=float,
                        help="Allow one-pixel shifts for anchor comparison at this cost per axis.")
    parser.add_argument("--view-weight", type=float, default=0.0,
                        help="Weight on the median margin across eight one-pixel translated views.")
    parser.add_argument("--literal-scale", type=float, default=1.0,
                        help="Scale for positive literal scores in ambiguous anchor-decoder decisions.")
    parser.add_argument("--cutoff", type=int, default=32, help="Pixels strictly above this value are on.")
    parser.add_argument("--device", default="auto", help="PyTorch device, e.g. cpu, cuda:0, or auto.")
    parser.add_argument("--workers", type=int, default=12, help="CPU workers for local plane fits.")
    parser.add_argument("--batch-size", type=int, default=256, help="Anchor batch size for distances and scores.")
    parser.add_argument("--classes", type=int, choices=range(10), nargs="+", default=list(range(10)),
                        help="Digit subset for a pilot. Test accuracy is computed for a ten-digit run.")
    parser.add_argument("--validation-per-class", type=int, default=0,
                        help="Use this many training images per digit for validation instead of scoring the test split.")
    parser.add_argument("--validation-seed", type=int, default=2026,
                        help="Random seed for selecting a stratified training holdout.")
    args = parser.parse_args()
    if not 0 <= args.cutoff <= 255:
        parser.error("--cutoff must be between 0 and 255")
    if args.workers < 1 or args.batch_size < 1:
        parser.error("--workers and --batch-size must be positive")
    if not math.isfinite(args.power) or args.power < 0 or args.hull_steps < 0:
        parser.error("--power and --hull-steps must be finite and nonnegative")
    if not math.isfinite(args.anchor_weight) or args.anchor_weight < 0 or not 0 < args.literal_scale <= 1:
        parser.error("--anchor-weight must be finite and nonnegative, and --literal-scale must be above 0 and at most 1")
    if args.anchor_neighbors < 1 or (args.shift_cost is not None and (
        not math.isfinite(args.shift_cost) or args.shift_cost < 0
    )):
        parser.error("--anchor-neighbors must be positive and --shift-cost must be finite and nonnegative")
    if not math.isfinite(args.view_weight) or args.view_weight < 0:
        parser.error("--view-weight must be finite and nonnegative")
    if args.validation_per_class < 0 or args.validation_seed < 0:
        parser.error("--validation-per-class and --validation-seed must be nonnegative")
    return args


def save_results(directory: Path, metrics: dict, **model: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as output:
        model_path = Path(output.name)
        np.savez_compressed(output, **model)
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".json", encoding="utf-8", delete=False) as output:
        metrics_path = Path(output.name)
        json.dump(metrics, output, indent=2, allow_nan=False)
        output.write("\n")
    model_path.replace(directory / "model.npz")
    metrics_path.replace(directory / "metrics.json")


def main() -> None:
    args = parse_args()
    start = perf_counter()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.workers)

    train_x, train_y, test_x, test_y = load_mnist(args.data_dir, args.cutoff)
    fit_indices = np.arange(len(train_y))
    validation_indices = np.empty(0, dtype=np.int64)
    if args.validation_per_class:
        rng = np.random.default_rng(args.validation_seed)
        held_out = np.zeros(len(train_y), dtype=bool)
        for digit in range(10):
            digit_indices = np.flatnonzero(train_y == digit)
            if args.validation_per_class >= len(digit_indices):
                raise ValueError("Validation must leave at least one fit image per digit.")
            held_out[rng.choice(digit_indices, args.validation_per_class, replace=False)] = True
        fit_indices = np.flatnonzero(~held_out)
        validation_indices = np.flatnonzero(held_out)
        test_x, test_y = train_x[validation_indices], train_y[validation_indices]
        train_x, train_y = train_x[fit_indices], train_y[fit_indices]
    evaluation_split = "validation" if args.validation_per_class else "test"
    audit = audit_training_patterns(train_x, train_y)
    print(f"MNIST: {len(train_x):,} training images, {len(test_x):,} {evaluation_split} images, "
          f"pixel > {args.cutoff}.", flush=True)
    print(f"Device: {device}. Method: {args.method}. Binary label conflicts: {audit['conflicting_patterns']}.", flush=True)
    if audit["conflicting_patterns"]:
        raise ValueError(
            f"{audit['images_with_conflicting_labels']} training images share binary patterns with conflicting "
            "labels. At this cutoff a deterministic model cannot cover every image while rejecting every other class."
        )

    train_images = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    digits = sorted(set(args.classes))
    fits = []
    for digit in digits:
        print(f"Digit {digit}:", flush=True)
        fits.append(fit_digit(
            train_x, train_images, train_y, digit,
            method=args.method, batch_size=args.batch_size, workers=args.workers,
            power=args.power, hull_steps=args.hull_steps,
        ))

    weights = np.concatenate([fit.normals for fit in fits])
    biases = np.concatenate([fit.biases for fit in fits])
    plane_labels = np.repeat(digits, [len(fit.biases) for fit in fits]).astype(np.int64)
    methods = np.concatenate([fit.methods for fit in fits])
    anchor_indices = np.concatenate([fit.anchor_indices for fit in fits])
    gains = np.concatenate([fit.newly_covered for fit in fits])
    training = evaluate_split(train_images, train_y, weights, biases, plane_labels)
    if training["other_class_rejection_failures"] or training["true_class_positive"] != int(gains.sum()):
        raise RuntimeError("Independent evaluation disagrees with the verified training coverage or rejection counts.")
    if args.method != "literal" and any(fit.metrics["uncovered_by_greedy"] for fit in fits):
        raise RuntimeError("The verified centroid candidates left training images uncovered.")
    expected_train_coverage = int(np.isin(train_y, digits).sum())

    testing = None
    if len(digits) == 10:
        test_images = torch.as_tensor(test_x, dtype=torch.float32, device=device)
        decision_scores = None
        if args.decoder == "anchor":
            decision_scores = decode_class_scores(
                test_images, weights, biases, plane_labels, train_x[anchor_indices],
                anchor_weight=args.anchor_weight, anchor_neighbors=args.anchor_neighbors,
                shift_cost=args.shift_cost, view_weight=args.view_weight,
                literal_mask=methods == "literal", literal_scale=args.literal_scale,
            )
        testing = evaluate_split(test_images, test_y, weights, biases, plane_labels, decision_scores=decision_scores)

    metrics = {
        "method": args.method,
        "power": args.power,
        "hull_steps": args.hull_steps,
        "decoder": args.decoder,
        "anchor_weight": args.anchor_weight,
        "anchor_neighbors": args.anchor_neighbors,
        "shift_cost": args.shift_cost,
        "view_weight": args.view_weight,
        "literal_scale": args.literal_scale,
        "cutoff": args.cutoff,
        "pixel_rule": "value > cutoff",
        "nearest_nonclass_neighbors": train_x.shape[1],
        "distance_tie_break": "training row index",
        "sign_tolerance": SIGN_TOLERANCE,
        "trained_digits": digits,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "cpu_workers": args.workers,
        "anchor_batch_size": args.batch_size,
        "binary_audit": audit,
        "class_fits": [fit.metrics for fit in fits],
        "perceptrons": len(weights),
        "literal_perceptrons": int(np.count_nonzero(methods == "literal")),
        "centroid_perceptrons": int(np.count_nonzero(methods == "centroid")),
        "expected_training_coverage": expected_train_coverage,
        "validation_per_class": args.validation_per_class,
        "validation_seed": args.validation_seed,
        "training": training,
        "test": testing if evaluation_split == "test" else None,
        "validation": testing if evaluation_split == "validation" else None,
        "seconds": perf_counter() - start,
    }
    save_results(
        args.output_dir, metrics, weights=weights, biases=biases, plane_labels=plane_labels,
        plane_methods=methods, anchor_indices=fit_indices[anchor_indices], anchor_patterns=train_x[anchor_indices],
        fit_indices=fit_indices, validation_indices=validation_indices,
        newly_covered=gains, cutoff=np.asarray(args.cutoff), power=np.asarray(args.power),
        hull_steps=np.asarray(args.hull_steps), decoder=np.asarray(args.decoder),
        anchor_weight=np.asarray(args.anchor_weight), anchor_neighbors=np.asarray(args.anchor_neighbors),
        shift_cost=np.asarray(-1 if args.shift_cost is None else args.shift_cost),
        view_weight=np.asarray(args.view_weight), literal_scale=np.asarray(args.literal_scale),
    )
    print(f"Training coverage: {training['true_class_positive']:,}/{expected_train_coverage:,}; "
          f"other-class rejection failures: {training['other_class_rejection_failures']:,}.", flush=True)
    if testing is not None:
        print(f"{evaluation_split.title()} accuracy: {testing['accuracy']:.2%} "
              f"({testing['correct']:,}/{testing['samples']:,}).", flush=True)
    print(f"Saved {len(weights):,} perceptrons and metrics to {args.output_dir}.", flush=True)


if __name__ == "__main__":
    main()

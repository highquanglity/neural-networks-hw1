"""Bound the minimum cover over all certified six-step hull candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix

from .cover import greedy_cover
from .data import _load_split
from .geometry import centroid_normals
from .neighbors import nearest_other_class
from .train import certify_candidates

CUTOFF = 32
HULL_STEPS = 6
BATCH_SIZE = 256
DUAL_SCALE = 1_000_000


def relaxed_greedy(coverage: np.ndarray) -> np.ndarray:
    """Select by uncovered gain, then remove redundant planes in reverse order."""
    remaining = np.ones(coverage.shape[1], dtype=bool)
    gains = coverage.sum(axis=1, dtype=np.int32)
    selected = []
    while remaining.any():
        best = int(gains.argmax())
        newly_covered = coverage[best] & remaining
        selected.append(best)
        remaining[newly_covered] = False
        gains -= coverage[:, newly_covered].sum(axis=1, dtype=np.int32)

    multiplicity = coverage[selected].sum(axis=0, dtype=np.int32)
    retained = []
    for position in reversed(selected):
        covered = coverage[position]
        if (multiplicity[covered] > 1).all():
            multiplicity[covered] -= 1
        else:
            retained.append(position)
    return np.asarray(retained[::-1], dtype=np.int64)


def solve_cover(
    coverage: np.ndarray, anchor_positions: np.ndarray, seconds: float, upper_only: bool,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return a verified cover and a scaled feasible dual certificate."""
    if not coverage.any(axis=0).all():
        raise ValueError("Candidate family does not cover all images.")
    greedy, _, remaining = greedy_cover(coverage, anchor_positions, np.ones(coverage.shape[1], dtype=bool))
    if remaining.any():
        raise ValueError("Greedy replay left uncovered images.")
    selected = relaxed_greedy(coverage)
    if not coverage[selected].any(axis=0).all():
        raise ValueError("Relaxed greedy result does not cover all images.")
    if upper_only:
        summary = {"greedy_planes": len(greedy), "upper_bound": len(selected)}
        return summary, selected, np.zeros(coverage.shape[1], dtype=np.int64)

    # Columns index planes and rows index the training images they cover.
    incidence = csr_matrix(coverage.T, dtype=np.int64)
    images, planes = incidence.shape
    costs = np.ones(planes)
    lp = linprog(costs, A_ub=-incidence, b_ub=-np.ones(images), method="highs")
    if not lp.success:
        raise RuntimeError(f"Could not solve the linear relaxation: {lp.message}")
    # Clip the numerical dual to nonnegative values, round it down, then
    # choose a common denominator that makes every column load at most one.
    numerator = np.floor(np.maximum(-lp.ineqlin.marginals, 0) * DUAL_SCALE).astype(np.int64)
    load = incidence.T @ numerator
    denominator = max(DUAL_SCALE, int(load.max()))
    if (load > denominator).any() or (numerator < 0).any():
        raise ValueError("Rounded dual certificate is infeasible.")
    dual_lower_bound = (int(numerator.sum()) + denominator - 1) // denominator

    integer_lower_bound = dual_lower_bound
    status = "dual_matches_cover" if dual_lower_bound == len(selected) else "dual_bound"
    if seconds > 0 and dual_lower_bound < len(selected):
        fit = milp(
            costs, integrality=np.ones(planes), bounds=Bounds(0, 1),
            constraints=LinearConstraint(incidence, 1, np.inf),
            options={"time_limit": seconds, "mip_rel_gap": 0.0},
        )
        if fit.x is not None:
            picked = np.flatnonzero(fit.x > 0.5)
            if len(picked) < len(selected) and coverage[picked].any(axis=0).all():
                selected = picked
        if fit.status == 0 and fit.fun is not None and round(fit.fun) == len(selected):
            integer_lower_bound = len(selected)
            status = "solver_optimal"
        elif fit.status == 1:
            # Keep the independently verified LP bound even if branching
            # produced a stronger numerical bound before the time limit.
            status = "time_limit"
        else:
            raise RuntimeError(f"Unexpected integer solver result: {fit.message}")

    if not coverage[selected].any(axis=0).all() or integer_lower_bound > len(selected):
        raise ValueError("Inconsistent lower and upper bounds.")
    summary = {
        "greedy_planes": len(greedy),
        "upper_bound": len(selected),
        "lower_bound": integer_lower_bound,
        "dual_lower_bound": dual_lower_bound,
        "dual_numerator_sum": int(numerator.sum()),
        "dual_denominator": denominator,
        "status": status,
    }
    return summary, selected, numerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("hw1_results/candidate_pool_verification.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seconds-per-digit", type=float, default=0.0,
                        help="Optional per-digit MILP time limit in seconds after the dual certificate.")
    parser.add_argument("--upper-only", action="store_true", help="Skip the dual and report only feasible covers.")
    parser.add_argument("--bank", type=Path, help="Optionally save the selected planes as an NPZ bank.")
    args = parser.parse_args()
    if not np.isfinite(args.seconds_per_digit) or args.seconds_per_digit < 0:
        parser.error("--seconds-per-digit must be finite and nonnegative.")

    torch.set_num_threads(8)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    args.data_dir.mkdir(parents=True, exist_ok=True)
    fit, labels = _load_split(args.data_dir, "train", 60_000, CUTOFF)
    images = torch.as_tensor(fit, device=device, dtype=torch.float32)
    rows = []
    bank = {name: [] for name in ("weights", "biases", "plane_labels", "anchor_indices", "anchor_patterns")}
    for digit in range(10):
        anchor_indices = np.flatnonzero(labels == digit)
        neighbors = nearest_other_class(images, labels, anchor_indices, digit, batch_size=BATCH_SIZE)
        directions = centroid_normals(images, anchor_indices, neighbors, hull_steps=HULL_STEPS)
        local_anchors = np.arange(len(anchor_indices))
        candidates, counts = certify_candidates(
            directions, None, images[labels == digit].double(), images[labels != digit].double(),
            local_anchors, batch_size=BATCH_SIZE,
        )
        if counts["valid"] != len(anchor_indices):
            raise ValueError(f"Expected every anchor of digit {digit} to pass certification.")
        summary, selected, numerator = solve_cover(
            candidates.coverage, candidates.anchor_positions, args.seconds_per_digit, args.upper_only,
        )
        anchors = anchor_indices[candidates.anchor_positions[selected]]
        if args.bank:
            bank["weights"].append(candidates.normals[selected])
            bank["biases"].append(candidates.biases[selected])
            bank["plane_labels"].append(np.full(len(anchors), digit, dtype=np.int64))
            bank["anchor_indices"].append(anchors)
            bank["anchor_patterns"].append(fit[anchors])
        rows.append({
            "digit": digit, "candidate_planes": counts["valid"], **summary,
            "cover_anchor_rows": anchors.tolist(),
            "dual_nonzero": {int(row): int(weight) for row, weight in zip(anchor_indices, numerator) if weight},
        })
        if args.upper_only:
            print(f"Digit {digit}: greedy {summary['greedy_planes']}, feasible {summary['upper_bound']}.", flush=True)
        else:
            print(f"Digit {digit}: greedy {summary['greedy_planes']}, minimum in "
                  f"[{summary['lower_bound']}, {summary['upper_bound']}] "
                  f"(dual {summary['dual_lower_bound']}, {summary['status']}).", flush=True)
    output = {
        "cutoff": CUTOFF,
        "hull_steps": HULL_STEPS,
        "seconds_per_digit": args.seconds_per_digit,
        "candidate_planes": sum(row["candidate_planes"] for row in rows),
        "greedy_planes": sum(row["greedy_planes"] for row in rows),
        "upper_bound": sum(row["upper_bound"] for row in rows),
        "per_digit": rows,
    }
    if not args.upper_only:
        output["lower_bound"] = sum(row["lower_bound"] for row in rows)
        output["dual_lower_bound"] = sum(row["dual_lower_bound"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
            handle.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    if args.bank:
        args.bank.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.bank.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez_compressed(handle, **{name: np.concatenate(parts) for name, parts in bank.items()})
                handle.close()
                temporary.replace(args.bank)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

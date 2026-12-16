import numpy as np


def greedy_cover(
    coverage: np.ndarray,
    anchor_positions: np.ndarray,
    remaining: np.ndarray,
) -> tuple[list[int], list[int], np.ndarray]:
    """Select candidate rows by the number of as-yet uncovered positives."""
    coverage = np.asarray(coverage, dtype=np.bool_)
    anchor_positions = np.asarray(anchor_positions)
    remaining = np.array(remaining, dtype=np.bool_, copy=True)
    if coverage.ndim != 2 or remaining.shape != (coverage.shape[1],):
        raise ValueError("Coverage columns must match the remaining positive mask.")
    if anchor_positions.shape != (coverage.shape[0],) or not np.issubdtype(
        anchor_positions.dtype, np.integer
    ):
        raise ValueError("Each coverage row needs one integer anchor position.")
    if np.any((anchor_positions < 0) | (anchor_positions >= remaining.size)):
        raise ValueError("Anchor positions must index the class positives.")

    selected_rows: list[int] = []
    covered_counts: list[int] = []
    # A positive contributes to a row count until it is covered. Each column
    # is subtracted at most once, avoiding a rescan of the matrix each round.
    counts = coverage[:, remaining].sum(axis=1, dtype=np.int32)
    while counts.size:
        eligible_counts = np.where(remaining[anchor_positions], counts, 0)
        best_count = int(eligible_counts.max())
        if best_count == 0:
            break

        tied_rows = np.flatnonzero(eligible_counts == best_count)
        row = int(tied_rows[np.argmin(anchor_positions[tied_rows])])
        newly_covered = coverage[row] & remaining
        selected_rows.append(row)
        covered_counts.append(best_count)
        remaining[newly_covered] = False
        counts -= coverage[:, newly_covered].sum(axis=1, dtype=np.int32)

    return selected_rows, covered_counts, remaining

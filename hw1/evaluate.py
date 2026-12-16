import numpy as np
import torch


DIGITS = 10
SIGN_TOLERANCE = 1e-9


@torch.no_grad()
def evaluate_split(
    images: torch.Tensor,
    labels: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    plane_labels: np.ndarray,
    *,
    decision_scores: np.ndarray | None = None,
    batch_size: int = 2048,
) -> dict:
    """Score all examples, keeping argmax accuracy separate from sign checks."""
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=np.float64)
    biases = np.asarray(biases, dtype=np.float64)
    plane_labels = np.asarray(plane_labels)

    if images.ndim != 2 or labels.shape != (images.shape[0],):
        raise ValueError("Image rows and labels must match.")
    if weights.ndim != 2 or weights.shape[1] != images.shape[1]:
        raise ValueError("Plane weights must match the image dimensions.")
    if biases.shape != (len(weights),) or plane_labels.shape != biases.shape:
        raise ValueError("Each plane needs one bias and one digit label.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if decision_scores is not None and decision_scores.shape != (len(labels), DIGITS):
        raise ValueError("Decoder scores must contain one row per image and one column per digit.")
    for digit_labels in (labels, plane_labels):
        if not np.issubdtype(digit_labels.dtype, np.integer) or np.any(
            (digit_labels < 0) | (digit_labels >= DIGITS)
        ):
            raise ValueError("Labels must be integer digits 0 through 9.")
    labels = np.ascontiguousarray(labels, dtype=np.int64)
    plane_labels = plane_labels.astype(np.int64, copy=False)

    norms = np.linalg.norm(weights, axis=1)
    if np.any(~np.isfinite(norms) | (norms == 0)) or np.any(~np.isfinite(biases)):
        raise ValueError("Planes need finite, nonzero normals and finite biases.")

    # Group the planes once so every digit's maximum uses a contiguous block.
    plane_order = np.argsort(plane_labels, kind="stable")
    planes_per_digit = np.bincount(plane_labels, minlength=DIGITS)
    boundaries = np.concatenate(([0], np.cumsum(planes_per_digit)))
    groups = [
        (digit, int(boundaries[digit]), int(boundaries[digit + 1]))
        for digit in range(DIGITS)
        if boundaries[digit] < boundaries[digit + 1]
    ]
    normal_weights = torch.as_tensor(
        weights[plane_order] / norms[plane_order, None], device=images.device
    )
    normal_biases = torch.as_tensor(
        biases[plane_order] / norms[plane_order], device=images.device
    )

    predictions = np.empty(len(labels), dtype=np.int64)
    active_classes = np.empty(len(labels), dtype=np.int8)
    true_class_positive = np.empty(len(labels), dtype=np.bool_)
    wrong_positive = np.empty(len(labels), dtype=np.bool_)
    rejection_failure = np.empty(len(labels), dtype=np.bool_)

    for start in range(0, len(labels), batch_size):
        batch = slice(start, start + batch_size)
        targets = torch.as_tensor(labels[batch], dtype=torch.long, device=images.device)
        scores = torch.full(
            (len(targets), DIGITS), -torch.inf, dtype=torch.float64, device=images.device
        )
        if groups:
            plane_scores = images[batch].to(torch.float64) @ normal_weights.T - normal_biases
            for digit, first, last in groups:
                scores[:, digit] = plane_scores[:, first:last].amax(dim=1)

        predictions[batch] = (
            scores.argmax(dim=1).cpu().numpy() if decision_scores is None
            else decision_scores[batch].argmax(axis=1)
        )
        active_classes[batch] = (scores > SIGN_TOLERANCE).sum(dim=1).cpu().numpy()
        own_class_score = scores.gather(1, targets[:, None]).squeeze(1)
        true_class_positive[batch] = (own_class_score > SIGN_TOLERANCE).cpu().numpy()

        scores.scatter_(1, targets[:, None], -torch.inf)
        foreign_score = scores.amax(dim=1)
        wrong_positive[batch] = (foreign_score > SIGN_TOLERANCE).cpu().numpy()
        rejection_failure[batch] = (foreign_score >= -SIGN_TOLERANCE).cpu().numpy()

    confusion = np.bincount(
        labels * DIGITS + predictions,
        minlength=DIGITS * DIGITS,
    ).reshape(DIGITS, DIGITS)
    correct = int(np.trace(confusion))
    per_digit = []
    for digit in range(DIGITS):
        mask = labels == digit
        per_digit.append(
            {
                "digit": digit,
                "support": int(confusion[digit].sum()),
                "correct": int(confusion[digit, digit]),
                "true_class_positive": int(true_class_positive[mask].sum()),
                "wrong_positive": int(wrong_positive[mask].sum()),
                "other_class_rejection_failures": int(rejection_failure[mask].sum()),
            }
        )

    return {
        "samples": len(labels),
        "correct": correct,
        "accuracy": correct / len(labels) if len(labels) else None,
        "confusion_matrix": confusion.tolist(),
        "sign_outcomes": {
            "zero_positive_classes": int(np.count_nonzero(active_classes == 0)),
            "one_positive_class": int(np.count_nonzero(active_classes == 1)),
            "multiple_positive_classes": int(np.count_nonzero(active_classes > 1)),
        },
        "true_class_positive": int(true_class_positive.sum()),
        "wrong_positive": int(wrong_positive.sum()),
        "other_class_rejection_failures": int(rejection_failure.sum()),
        "per_digit": per_digit,
    }

"""Render reproducible paired t-SNE maps and summarize local neighborhoods."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


SEED = 2026
PER_CLASS = 150
PERPLEXITY = 30
NEIGHBORS = 10
COLORS = ("#007d9b", "#ba3627", "#6737bd", "#008669", "#c25194",
          "#bb7008", "#495ab8", "#748821", "#a34d31", "#56416e")
INK = "#231937"
EDGE = "#dcd4e6"


def paired_sample(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    by_class = [rng.choice(np.flatnonzero(labels == digit), PER_CLASS, replace=False) for digit in range(10)]
    return rng.permutation(np.concatenate(by_class))


def neighborhood_accuracy(points: np.ndarray, labels: np.ndarray) -> float:
    nearest = NearestNeighbors(n_neighbors=NEIGHBORS, algorithm="brute").fit(points).kneighbors(
        return_distance=False,
    )
    return float((labels[nearest] == labels[:, None]).mean())


def embed(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict]:
    # Use Euclidean neighborhoods in unscaled model coordinates.
    points = np.asarray(features, dtype=np.float64)
    embedding = TSNE(
        n_components=2, perplexity=PERPLEXITY, max_iter=1500, learning_rate="auto",
        init="pca", random_state=SEED, n_jobs=4,
    ).fit_transform(points)
    return embedding, {
        "dimensions": points.shape[1],
        "label_agreement_in_feature_space": neighborhood_accuracy(points, labels),
        "label_agreement_in_embedding": neighborhood_accuracy(embedding, labels),
        "trustworthiness": float(trustworthiness(points, embedding, n_neighbors=NEIGHBORS)),
    }


def draw(out: Path, panels: tuple) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.4,
        "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
        "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.67, 3.57), layout="constrained")
    for index, (ax, (title, xy, labels, errors)) in enumerate(zip(axes, panels)):
        ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=8, fontweight="semibold")
        ax.set_facecolor("#faf8fd")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.065)
        ax.scatter(xy[:, 0], xy[:, 1], c=np.asarray(COLORS)[labels], s=12.5,
                   linewidths=0, alpha=0.75, zorder=2)
        ax.scatter(xy[errors, 0], xy[errors, 1], s=20, facecolors="none", edgecolors=INK,
                   linewidths=0.37, alpha=0.70, zorder=3)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=5.2, markeredgewidth=0,
               color=color, label=str(index))
        for index, color in enumerate(COLORS)
    ]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=5.5, markeredgewidth=0.75,
                          markerfacecolor="none", color=INK, label="Misclassified"))
    fig.legend(handles=handles, loc="outside lower center", ncol=11, frameon=False,
               fontsize=8.2, columnspacing=0.80, handletextpad=0.34, handlelength=0.8)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def run(report: str, profile: tuple, results: Path, figures: Path) -> None:
    labels, source_ids, features = profile
    rows = paired_sample(labels)
    selected_labels = labels[rows]
    metrics = {
        "seed": SEED, "samples_per_digit": PER_CLASS, "perplexity": PERPLEXITY,
        "neighbors": NEIGHBORS, "pool_samples": len(labels), "panels": [],
    }
    arrays = {"source_indices": source_ids[rows], "true_labels": selected_labels}
    panels = []
    with threadpool_limits(limits=4):
        for index, (title, values, predictions, readout) in enumerate(features):
            xy, summary = embed(values[rows], selected_labels)
            errors = predictions[rows] != selected_labels
            panels.append((title, xy, selected_labels, errors))
            arrays[f"panel_{index + 1}_embedding"] = xy
            arrays[f"panel_{index + 1}_predictions"] = predictions[rows]
            metrics["panels"].append({
                "title": title, "readout_for_error_rings": readout,
                "sample_errors": int(errors.sum()), "pool_errors": int((predictions != labels).sum()),
                **summary,
            })
            print(report, title, metrics["panels"][-1], flush=True)
    figures.mkdir(parents=True, exist_ok=True)
    draw(figures / "tsne.pdf", tuple(panels))
    np.savez_compressed(results / "tsne.npz", **arrays)
    (results / "tsne.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")

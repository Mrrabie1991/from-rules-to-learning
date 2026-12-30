"""Unsupervised learning: find customer groups without any labels.

K-Means is written out step by step, so the animation shows its real iterations: assign
every point to the nearest centre, move each centre to the mean of its points, repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from rules_to_learning.demos import style

CLUSTER_COLORS = (style.BLUE, style.ORANGE, style.AQUA)
CLUSTER_MARKERS = ("o", "D", "s")

# Hidden customer groups: (visits per month, average basket). The model never sees them.
GROUPS = ((3.0, 80.0), (12.0, 25.0), (15.0, 65.0))
SPREAD = (1.5, 8.0)


@dataclass
class ClusteringResult:
    """Dataset and history of the K-Means demo, in the original units."""

    points: np.ndarray
    centers: list[np.ndarray]
    labels: list[np.ndarray]
    inertia: float
    silhouettes: dict[int, float]


def make_data(per_group: int = 100, seed: int = 42) -> np.ndarray:
    """Create synthetic customers and shuffle them, so the order reveals nothing."""
    rng = np.random.default_rng(seed)
    points = np.vstack([rng.normal(center, SPREAD, (per_group, 2)) for center in GROUPS])
    return rng.permutation(np.clip(points, 0, None))


def assign(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return the index of the nearest centre for every point."""
    distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    return distances.argmin(axis=1)


def k_means(
    points: np.ndarray, centers: np.ndarray, max_iterations: int = 50
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run K-Means from the given centres and return the centres and labels of each step."""
    center_history = [centers]
    label_history = [assign(points, centers)]
    for _ in range(max_iterations):
        labels = label_history[-1]
        # An empty cluster keeps its old centre instead of becoming undefined.
        centers = np.array(
            [
                points[labels == k].mean(axis=0) if np.any(labels == k) else center_history[-1][k]
                for k in range(len(centers))
            ]
        )
        if np.allclose(centers, center_history[-1]):
            break
        center_history.append(centers)
        label_history.append(assign(points, centers))
    return center_history, label_history


def train(seed: int = 42) -> ClusteringResult:
    """Cluster the customers and score different numbers of clusters."""
    points = make_data(seed=seed)
    # Standardise: otherwise the feature with the larger numbers dominates the distance.
    mean, std = points.mean(axis=0), points.std(axis=0)
    scaled = (points - mean) / std

    # Start from three neighbouring customers on purpose, to make the movement visible.
    corner = np.argsort(scaled.sum(axis=1))[:3]
    centers, labels = k_means(scaled, scaled[corner])

    silhouettes = {
        k: float(
            silhouette_score(
                scaled, KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(scaled)
            )
        )
        for k in range(2, 8)
    }
    return ClusteringResult(
        points=points,
        centers=[center * std + mean for center in centers],
        labels=labels,
        inertia=float(np.sum((scaled - centers[-1][labels[-1]]) ** 2)),
        silhouettes=silhouettes,
    )


def _draw_clusters(ax: Axes, result: ClusteringResult, step: int, title: str) -> None:
    for k, (color, marker) in enumerate(zip(CLUSTER_COLORS, CLUSTER_MARKERS, strict=True)):
        points = result.points[result.labels[step] == k]
        style.scatter(ax, points[:, 0], points[:, 1], color, marker=marker, size=28)
    centers = result.centers[step]
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        s=170,
        c=style.TEXT,
        marker="X",
        edgecolors=style.SURFACE,
        linewidths=1.5,
        label="Cluster centre",
        zorder=5,
    )
    ax.set(title=title, xlabel="Visits per month", xlim=(-0.5, 20.5), ylim=(-3, 108))


def draw(figure: Figure, result: ClusteringResult, step: int) -> None:
    """Draw the start, the current step and the score used to choose the cluster count."""
    start_ax, now_ax, score_ax = figure.subplots(1, 3, width_ratios=[1.2, 1.2, 1])
    _draw_clusters(start_ax, result, 0, "Start: arbitrary centres")
    start_ax.set_ylabel("Average basket (synthetic units)")
    start_ax.legend(loc="lower left")

    is_last = step == len(result.labels) - 1
    _draw_clusters(now_ax, result, step, f"Iteration {step}{' (converged)' if is_last else ''}")

    counts = list(result.silhouettes)
    scores = list(result.silhouettes.values())
    best = int(np.argmax(scores))
    score_ax.plot(counts, scores, color=style.BLUE, marker="o", markersize=7)
    score_ax.annotate(
        f"best: K = {counts[best]}",
        (counts[best], scores[best]),
        xytext=(9, 2),
        textcoords="offset points",
        fontsize=9,
    )
    score_ax.set(
        title="How many clusters?",
        xlabel="Number of clusters (K)",
        ylabel="Silhouette score (higher is better)",
        ylim=(0, 1),
    )


def run(save_path: Path | None = None) -> None:
    """Cluster the customers, print the centres and show or save the figure."""
    result = train()
    print(f"Converged after {len(result.centers) - 1} iterations")
    for k, (visits, basket) in enumerate(result.centers[-1]):
        size = int(np.sum(result.labels[-1] == k))
        print(f"Cluster {k}: {size} customers, {visits:.1f} visits, average basket {basket:.1f}")
    for k, score in result.silhouettes.items():
        print(f"K = {k}: silhouette = {score:.3f}")
    style.present(
        "Demo 3: K-Means clustering",
        (13, 4.6),
        lambda figure, step: draw(figure, result, step),
        frames=len(result.labels),
        interval_ms=900,
        save_path=save_path,
    )

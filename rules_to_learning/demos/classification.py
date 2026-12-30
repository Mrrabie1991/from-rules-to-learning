"""Supervised learning, part 2: predict a category.

The two classes are interleaved half-moons, so no straight line separates them. A linear
classifier and an SVM with an RBF kernel are trained on the same data and compared on
points that neither of them has seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from sklearn.base import ClassifierMixin
from sklearn.datasets import make_moons
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from rules_to_learning.demos import style

# Training set sizes shown in the animation; the last one uses every training point.
TRAINING_SIZES = (10, 15, 20, 30, 40, 60, 80, 120, 160, 200, 280)


@dataclass
class ClassificationResult:
    """Dataset, fitted models and test scores of the classification demo."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    models: dict[str, list[ClassifierMixin]]
    accuracy: dict[str, list[float]]
    confusion: np.ndarray


def train(samples: int = 400, noise: float = 0.2, seed: int = 42) -> ClassificationResult:
    """Fit both classifiers on training sets of growing size."""
    x, y = make_moons(n_samples=samples, noise=noise, random_state=seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=seed
    )

    kernels = {"Straight line (linear SVM)": "linear", "Curved boundary (RBF SVM)": "rbf"}
    models = {
        name: [SVC(kernel=kernel).fit(x_train[:n], y_train[:n]) for n in TRAINING_SIZES]
        for name, kernel in kernels.items()
    }
    accuracy = {
        name: [float(model.score(x_test, y_test)) for model in fitted]
        for name, fitted in models.items()
    }
    best = models["Curved boundary (RBF SVM)"][-1]
    return ClassificationResult(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        models=models,
        accuracy=accuracy,
        confusion=confusion_matrix(y_test, best.predict(x_test)),
    )


def _draw_boundary(ax: Axes, model: ClassifierMixin) -> None:
    xx, yy = np.meshgrid(np.linspace(-1.8, 2.8, 300), np.linspace(-1.3, 1.8, 300))
    regions = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    colors = ListedColormap([style.BLUE, style.ORANGE])
    ax.pcolormesh(xx, yy, regions, cmap=colors, alpha=0.13, vmin=0, vmax=1, rasterized=True)
    ax.contour(xx, yy, regions, levels=[0.5], colors=style.TEXT, linewidths=1.5)


def draw(figure: Figure, result: ClassificationResult, step: int) -> None:
    """Draw both decision boundaries for one training set size, over the unseen points."""
    size = TRAINING_SIZES[step]
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for ax, (name, fitted) in zip(axes, result.models.items(), strict=True):
        _draw_boundary(ax, fitted[step])
        for label, color, marker in ((0, style.BLUE, "o"), (1, style.ORANGE, "D")):
            points = result.x_test[result.y_test == label]
            style.scatter(ax, points[:, 0], points[:, 1], color, f"Class {label}", marker, 34)
        ax.set(
            title=f"{name}\nTest accuracy {result.accuracy[name][step]:.1%}",
            xlabel="Feature 1",
            xlim=(-1.8, 2.8),
            ylim=(-1.3, 1.8),
        )
        ax.grid(False)
    axes[0].set_ylabel("Feature 2")
    axes[0].legend(loc="lower left", ncols=2)
    figure.supxlabel(
        f"Trained on {size} points; the points shown are the {len(result.y_test)} unseen ones",
        fontsize=9,
        color=style.MUTED,
    )


def run(save_path: Path | None = None) -> None:
    """Train the classifiers, print the scores and show or save the figure."""
    result = train()
    for name, scores in result.accuracy.items():
        print(f"{name}: test accuracy = {scores[-1]:.1%}")
    print("Confusion matrix of the RBF model (rows: true class, columns: predicted class)")
    print(result.confusion)
    style.present(
        "Demo 2: Classification",
        (11, 4.8),
        lambda figure, step: draw(figure, result, step),
        frames=len(TRAINING_SIZES),
        interval_ms=600,
        save_path=save_path,
    )

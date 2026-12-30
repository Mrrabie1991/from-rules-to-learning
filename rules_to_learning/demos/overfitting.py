"""The main trap of machine learning: memorising the data instead of learning the pattern.

Polynomials of growing degree are fitted to a few noisy points. The training error keeps
falling, while the error on unseen points starts to rise. Two remedies are then tried on
the most complex model: regularisation and more data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from rules_to_learning.demos import style

MAX_DEGREE = 15
TRAIN_SAMPLES = 20
NOISE = 0.2


@dataclass
class OverfittingResult:
    """Dataset, fitted polynomials and errors of the overfitting demo."""

    x_train: np.ndarray
    y_train: np.ndarray
    models: dict[int, Pipeline]
    train_errors: dict[int, float]
    test_errors: dict[int, float]
    ridge_error: float
    more_data_error: float

    @property
    def best_degree(self) -> int:
        """Degree with the lowest error on unseen points."""
        return min(self.test_errors, key=self.test_errors.get)


def true_pattern(x: np.ndarray) -> np.ndarray:
    """The hidden pattern behind the noisy points."""
    return np.sin(1.5 * np.pi * x)


def make_data(samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample noisy observations of the hidden pattern, spread over the whole range."""
    x = (np.arange(samples) + rng.uniform(0, 1, samples)) / samples
    return x, true_pattern(x) + rng.normal(0, NOISE, samples)


def legendre_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Return polynomial features up to ``degree`` for ``x`` between 0 and 1.

    Legendre polynomials describe the same curves as x, x^2, x^3, ... but keep the
    least-squares problem numerically stable at high degrees.
    """
    return np.polynomial.legendre.legvander(2 * x[:, 0] - 1, degree)[:, 1:]


def _polynomial(degree: int, regressor) -> Pipeline:
    features = FunctionTransformer(legendre_features, kw_args={"degree": degree})
    return make_pipeline(features, regressor)


def train(seed: int = 3) -> OverfittingResult:
    """Fit all degrees, then try both remedies on the most complex one."""
    rng = np.random.default_rng(seed)
    x_train, y_train = make_data(TRAIN_SAMPLES, rng)
    x_test, y_test = make_data(500, rng)
    x_more, y_more = make_data(TRAIN_SAMPLES * 25, rng)

    def test_error(model: Pipeline) -> float:
        return float(mean_squared_error(y_test, model.predict(x_test[:, None])))

    models = {
        degree: _polynomial(degree, LinearRegression()).fit(x_train[:, None], y_train)
        for degree in range(1, MAX_DEGREE + 1)
    }
    ridge = _polynomial(MAX_DEGREE, Ridge(alpha=0.01)).fit(x_train[:, None], y_train)
    more_data = _polynomial(MAX_DEGREE, LinearRegression()).fit(x_more[:, None], y_more)
    return OverfittingResult(
        x_train=x_train,
        y_train=y_train,
        models=models,
        train_errors={
            degree: float(mean_squared_error(y_train, model.predict(x_train[:, None])))
            for degree, model in models.items()
        },
        test_errors={degree: test_error(model) for degree, model in models.items()},
        ridge_error=test_error(ridge),
        more_data_error=test_error(more_data),
    )


def _draw_fit(ax: Axes, result: OverfittingResult, degree: int, title: str) -> None:
    grid = np.linspace(0, 1, 500)
    ax.plot(grid, true_pattern(grid), color="#a3a3a3", linewidth=1.5, label="True pattern")
    ax.plot(grid, result.models[degree].predict(grid[:, None]), color=style.ORANGE, label="Model")
    style.scatter(ax, result.x_train, result.y_train, style.BLUE, "Training points")
    ax.set(title=title, xlabel="x", ylim=(-1.8, 1.8), xlim=(0, 1))


def draw(figure: Figure, result: OverfittingResult, step: int) -> None:
    """Draw an underfitted, a good and the current model, plus both error curves."""
    degree = step + 1
    axes = figure.subplots(2, 2)
    best = result.best_degree
    _draw_fit(axes[0, 0], result, 1, "Too simple: degree 1")
    axes[0, 0].legend(loc="upper right")
    _draw_fit(axes[0, 1], result, best, f"Good balance: degree {best}")
    word = "Too complex" if degree == MAX_DEGREE else "Current model"
    _draw_fit(axes[1, 0], result, degree, f"{word}: degree {degree}")

    error_ax = axes[1, 1]
    degrees = np.arange(1, degree + 1)
    for errors, color, marker, label in (
        (result.train_errors, style.BLUE, "o", "Training points"),
        (result.test_errors, style.ORANGE, "D", "Unseen points"),
    ):
        values = [errors[d] for d in degrees]
        error_ax.plot(degrees, values, color=color, marker=marker, markersize=5, label=label)
    error_ax.set(
        title="Error against model complexity",
        xlabel="Polynomial degree",
        ylabel="Mean squared error (log scale)",
        yscale="log",
        xlim=(0.5, MAX_DEGREE + 0.5),
        ylim=(min(result.train_errors.values()) * 0.5, max(result.test_errors.values()) * 2),
    )
    error_ax.legend(loc="upper left")


def run(save_path: Path | None = None) -> None:
    """Fit the polynomials, print the errors and show or save the figure."""
    result = train()
    print("Degree  Training error  Unseen error")
    for degree, train_error in result.train_errors.items():
        print(f"{degree:>6}  {train_error:>14.4f}  {result.test_errors[degree]:>12.4f}")
    print(f"Degree {MAX_DEGREE} with regularisation: unseen error = {result.ridge_error:.4f}")
    print(f"Degree {MAX_DEGREE} with 25x more data : unseen error = {result.more_data_error:.4f}")
    style.present(
        "Demo 4: Overfitting",
        (10.5, 7.4),
        lambda figure, step: draw(figure, result, step),
        frames=MAX_DEGREE,
        interval_ms=700,
        save_path=save_path,
    )

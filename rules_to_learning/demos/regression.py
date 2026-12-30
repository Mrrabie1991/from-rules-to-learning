"""Supervised learning, part 1: predict a number (house price) from a labelled dataset.

A straight line is fitted with gradient descent, so every animation frame is a real
training step. The result is compared with the exact least-squares solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from rules_to_learning.demos import style

TRUE_SLOPE = 0.9
TRUE_INTERCEPT = 20.0
NOISE = 12.0


@dataclass
class RegressionResult:
    """Dataset, training history and final scores of the regression demo."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    slopes: np.ndarray
    intercepts: np.ndarray
    losses: np.ndarray
    test_r2: float
    test_mae: float
    exact_slope: float
    exact_intercept: float

    def predict(self, area: np.ndarray | float, epoch: int = -1) -> np.ndarray | float:
        """Predict the price of a house, using the line as it was after ``epoch``."""
        return self.slopes[epoch] * area + self.intercepts[epoch]


def make_data(samples: int = 80, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create synthetic houses: price grows linearly with area, plus random noise."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(50, 200, samples)
    price = TRUE_SLOPE * area + TRUE_INTERCEPT + rng.normal(0, NOISE, samples)
    return area, price


def train(epochs: int = 60, learning_rate: float = 0.05, seed: int = 42) -> RegressionResult:
    """Fit ``price = slope * area + intercept`` with gradient descent."""
    x, y = make_data(seed=seed)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=seed)

    # Gradient descent converges quickly only when the input is standardised.
    mean, std = x_train.mean(), x_train.std()
    z = (x_train - mean) / std

    weight, bias = 0.0, 0.0
    slopes, intercepts, losses = [], [], []
    for _ in range(epochs + 1):
        error = weight * z + bias - y_train
        # Convert the parameters back to the original units before storing them.
        slopes.append(weight / std)
        intercepts.append(bias - weight * mean / std)
        losses.append(np.mean(error**2))
        weight -= learning_rate * 2 * np.mean(error * z)
        bias -= learning_rate * 2 * np.mean(error)

    exact = LinearRegression().fit(x_train[:, None], y_train)
    prediction = slopes[-1] * x_test + intercepts[-1]
    return RegressionResult(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        slopes=np.array(slopes),
        intercepts=np.array(intercepts),
        losses=np.array(losses),
        test_r2=float(r2_score(y_test, prediction)),
        test_mae=float(np.mean(np.abs(y_test - prediction))),
        exact_slope=float(exact.coef_[0]),
        exact_intercept=float(exact.intercept_),
    )


def draw(figure: Figure, result: RegressionResult, epoch: int) -> None:
    """Draw the fitted line and the loss curve after ``epoch`` training steps."""
    data_ax, loss_ax = figure.subplots(1, 2, width_ratios=[1.5, 1])

    line_x = np.array([45.0, 205.0])
    for past in (0, 3, 8, 16):
        if past < epoch:
            data_ax.plot(line_x, result.predict(line_x, past), color="#c9c9c9", linewidth=1.2)
            data_ax.annotate(
                f"epoch {past}",
                (205, result.predict(205.0, past)),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=style.MUTED,
            )
    style.scatter(data_ax, result.x_train, result.y_train, style.BLUE, "Training houses")
    style.scatter(data_ax, result.x_test, result.y_test, style.ORANGE, "Unseen houses", "D", 32)
    data_ax.plot(line_x, result.predict(line_x, epoch), color=style.TEXT, label="Learned line")
    data_ax.set(
        title=f"House price prediction, epoch {epoch}",
        xlabel="Area (square metres)",
        ylabel="Price (synthetic units)",
        xlim=(45, 226),
        ylim=(-8, 235),
    )
    data_ax.legend(loc="upper left")

    loss_ax.plot(result.losses[: epoch + 1], color=style.BLUE)
    loss_ax.set(
        title="Training error",
        xlabel="Epoch",
        ylabel="Mean squared error (log scale)",
        yscale="log",
        xlim=(0, len(result.losses) - 1),
        ylim=(result.losses.min() * 0.6, result.losses.max() * 1.6),
    )


def run(save_path: Path | None = None) -> None:
    """Train the model, print the scores and show or save the figure."""
    result = train()
    print(f"Learned line : price = {result.slopes[-1]:.3f} * area + {result.intercepts[-1]:.2f}")
    print(f"Exact line   : price = {result.exact_slope:.3f} * area + {result.exact_intercept:.2f}")
    print(f"Unseen houses: R2 = {result.test_r2:.3f}, mean error = {result.test_mae:.2f}")
    print(f"Predicted price of a 120 m2 house: {result.predict(120.0):.1f}")
    style.present(
        "Demo 1: Linear regression",
        (11, 4.6),
        lambda figure, epoch: draw(figure, result, epoch),
        frames=len(result.losses),
        interval_ms=80,
        save_path=save_path,
    )

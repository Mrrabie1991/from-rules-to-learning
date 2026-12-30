"""Command-line training and evaluation of the cart-pole agent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from rules_to_learning.cartpole.agent import load_network, save_network
from rules_to_learning.cartpole.config import EnvSettings, TrainSettings
from rules_to_learning.cartpole.evaluation import (
    evaluate,
    random_policy,
    simple_rule,
    tuned_rule,
)
from rules_to_learning.cartpole.training import EpisodeReport, train
from rules_to_learning.demos import style

# The agent is trained in wind, so that it also learns to recover from disturbances.
TRAINING_WIND = 0.05


def history_path(model_path: Path) -> Path:
    """Return the path of the training history that belongs to a model."""
    return model_path.with_name(f"{model_path.stem}_history.json")


def train_command(output: Path, episodes: int, seed: int) -> None:
    """Train a new agent, then save the best network and the training history."""

    def report_progress(report: EpisodeReport) -> None:
        if report.evaluation is not None:
            print(
                f"Episode {report.episode:>4} | exploration {report.epsilon:.2f} "
                f"| steps without exploration {report.evaluation:6.1f}",
                flush=True,
            )

    result = train(
        EnvSettings(wind_probability=TRAINING_WIND),
        TrainSettings(episodes=episodes, seed=seed),
        on_episode=report_progress,
    )
    save_network(result.network, output)
    history_path(output).write_text(json.dumps(result.history_as_dicts(), indent=1) + "\n")
    print(f"Best evaluation: {result.best_evaluation:.1f} steps. Saved {output}")


def evaluate_command(model_path: Path, episodes: int) -> dict[str, dict[str, np.ndarray]]:
    """Compare the trained agent with random play and with two hand-written rules."""
    policies = {
        "Random pushes": random_policy(),
        "Simple rule": simple_rule,
        "Tuned rule": tuned_rule,
        "Trained agent": load_network(model_path).best_action,
    }
    conditions = {
        "calm": EnvSettings(),
        "wind": EnvSettings(wind_probability=TRAINING_WIND),
        "wind, 2000 steps": EnvSettings(wind_probability=TRAINING_WIND, max_steps=2000),
    }
    # The seed differs from the ones used in training, so these episodes are new to the agent.
    results = {
        condition: {
            name: evaluate(policy, settings, episodes, seed=1234)
            for name, policy in policies.items()
        }
        for condition, settings in conditions.items()
    }
    for condition, scores in results.items():
        print(f"\n{condition}: steps survived in {episodes} episodes")
        for name, steps in scores.items():
            print(f"  {name:<14} mean {steps.mean():7.1f}   worst {steps.min():>5}")
    return results


def figure_command(model_path: Path, save_path: Path | None, episodes: int = 100) -> None:
    """Show or save the learning curve next to the comparison in wind."""
    history = json.loads(history_path(model_path).read_text())
    scores = evaluate_command(model_path, episodes)["wind"]

    def draw(figure: Figure, _: int) -> None:
        curve_ax, bar_ax = figure.subplots(1, 2, width_ratios=[1.35, 1])
        played = [row["episode"] for row in history]
        evaluated = [row for row in history if row["evaluation"] is not None]
        curve_ax.plot(
            played,
            [row["steps"] for row in history],
            color="#c2c2c2",
            linewidth=0.9,
            label="Training episode (with exploration)",
        )
        curve_ax.plot(
            [row["episode"] for row in evaluated],
            [row["evaluation"] for row in evaluated],
            color=style.BLUE,
            marker="o",
            markersize=4.5,
            label="Evaluation (no exploration)",
        )
        best = max(evaluated, key=lambda row: row["evaluation"])
        curve_ax.annotate(
            f"kept model: {best['evaluation']:.0f}",
            (best["episode"], best["evaluation"]),
            xytext=(-8, 5),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            bbox={"facecolor": style.SURFACE, "edgecolor": "none", "pad": 1.5},
        )
        curve_ax.set(
            title="Learning to balance, in wind",
            xlabel="Training episode",
            ylabel="Steps survived (limit: 500)",
            ylim=(0, 620),
            xlim=(0, len(history) * 1.015),
            yticks=range(0, 501, 100),
        )
        curve_ax.legend(loc="upper left", ncols=2, fontsize=8.5)

        names = list(scores)[::-1]
        means = [scores[name].mean() for name in names]
        bar_ax.barh(names, means, height=0.45, color=style.BLUE)
        for row, mean in enumerate(means):
            bar_ax.text(mean + 8, row, f"{mean:.0f}", va="center")
        bar_ax.set(
            title=f"Mean of {episodes} new episodes, in wind",
            xlabel="Steps survived (limit: 500)",
            xlim=(0, 560),
        )
        bar_ax.grid(False, axis="y")
        bar_ax.tick_params(axis="y", length=0)

    style.present("Cart-pole training", (12, 4.6), draw, 1, 1000, save_path)

"""Training loop of the cart-pole agent. It knows nothing about the user interface."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from rules_to_learning.cartpole.agent import DoubleDQNAgent, QNetwork
from rules_to_learning.cartpole.config import EnvSettings, TrainSettings
from rules_to_learning.cartpole.environment import CartPole
from rules_to_learning.cartpole.evaluation import evaluate


@dataclass
class EpisodeReport:
    """Summary of one training episode."""

    episode: int
    steps: int
    reward: float
    epsilon: float
    # Mean steps without exploration; only set in episodes that end with an evaluation.
    evaluation: float | None = None


@dataclass
class TrainingResult:
    """Best network of a run and the history that led to it."""

    network: QNetwork
    best_evaluation: float
    history: list[EpisodeReport] = field(default_factory=list)

    def history_as_dicts(self) -> list[dict]:
        """Return the history in a form that can be written to JSON."""
        return [asdict(report) for report in self.history]


def train(
    env_settings: EnvSettings,
    settings: TrainSettings,
    start_from: QNetwork | None = None,
    on_step: Callable[[np.ndarray, int], None] = lambda state, steps: None,
    on_episode: Callable[[EpisodeReport], None] = lambda report: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> TrainingResult:
    """Train a Double DQN agent and return the best version seen during training.

    The agent can get worse again late in training, so the network is evaluated regularly
    without exploration and the best one is kept. ``should_stop`` is checked every step.
    """
    torch.manual_seed(settings.seed)
    env = CartPole(env_settings, seed=settings.seed)
    agent = DoubleDQNAgent(settings)
    best_network = agent.network
    best_score = -1.0

    def score(network: QNetwork) -> float:
        episodes = settings.evaluation_episodes
        steps = evaluate(network.best_action, env_settings, episodes, settings.seed + 1)
        return float(steps.mean())

    if start_from is not None:
        agent.resume_from(start_from)
        # The starting model is the one to beat, so further training never makes it worse.
        best_network = copy.deepcopy(start_from)
        best_score = score(best_network)

    history: list[EpisodeReport] = []
    for episode in range(1, settings.episodes + 1):
        state = env.reset()
        total_reward = 0.0
        fallen = timed_out = False
        while not (fallen or timed_out):
            if should_stop():
                break
            action = agent.act(state)
            next_state, reward, fallen, timed_out = env.step(action)
            # Reaching the time limit is not a failure, so only a fall ends the future reward.
            agent.memory.add(state, action, reward, next_state, fallen)
            agent.learn()
            state = next_state
            total_reward += reward
            on_step(state, env.steps)

        stopped = not (fallen or timed_out)
        if stopped and best_score >= 0:
            break
        report = EpisodeReport(episode, env.steps, total_reward, agent.epsilon)
        # A run stopped before its first evaluation is scored once, so it is never lost.
        if stopped or episode % settings.evaluate_every == 0 or episode == settings.episodes:
            report.evaluation = score(agent.network)
            if report.evaluation > best_score:
                best_score = report.evaluation
                best_network = copy.deepcopy(agent.network)
        if stopped:
            break
        history.append(report)
        on_episode(report)
        agent.end_episode()

    best_network.eval()
    return TrainingResult(best_network, best_score, history)

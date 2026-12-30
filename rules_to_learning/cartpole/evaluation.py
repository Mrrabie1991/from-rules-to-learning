"""Measure how long different ways of controlling the cart keep the pole up."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from rules_to_learning.cartpole.config import EnvSettings
from rules_to_learning.cartpole.environment import CartPole

Policy = Callable[[np.ndarray], int]


def random_policy(seed: int = 0) -> Policy:
    """Push left or right at random."""
    rng = np.random.default_rng(seed)
    return lambda state: int(rng.integers(2))


def simple_rule(state: np.ndarray) -> int:
    """The first rule that comes to mind: push towards the side the pole leans to."""
    return int(state[2] > 0)


def tuned_rule(state: np.ndarray) -> int:
    """A better hand-written rule that also looks at how fast the pole is turning."""
    return int(state[2] + state[3] > 0)


def evaluate(policy: Policy, settings: EnvSettings, episodes: int, seed: int = 0) -> np.ndarray:
    """Play complete episodes and return the number of steps survived in each one."""
    env = CartPole(settings, seed=seed)
    survived = np.zeros(episodes, dtype=int)
    for episode in range(episodes):
        state = env.reset()
        fallen = timed_out = False
        while not (fallen or timed_out):
            state, _, fallen, timed_out = env.step(policy(state))
        survived[episode] = env.steps
    return survived

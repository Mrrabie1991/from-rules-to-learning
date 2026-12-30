"""Cart-pole environment with adjustable limits, wind and a "no push" action."""

from __future__ import annotations

import numpy as np
from gymnasium.envs.classic_control import CartPoleEnv

from rules_to_learning.cartpole.config import EnvSettings

FALL_PENALTY = -10.0
CENTRE_PENALTY = 0.1


class CartPole:
    """Thin layer over Gymnasium's cart-pole physics.

    The physics class is used directly, without ``gymnasium.make``, because the registered
    environment always ends an episode after 500 steps, whatever limit the user selects.
    """

    def __init__(self, settings: EnvSettings | None = None, seed: int | None = None) -> None:
        self.settings = settings or EnvSettings()
        self._physics = CartPoleEnv()
        self._push_force = self._physics.force_mag
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self.steps = 0
        self.last_gust = 0.0

    @property
    def state(self) -> np.ndarray:
        """Cart position, cart velocity, pole angle (radians) and pole angular velocity."""
        return np.array(self._physics.state, dtype=np.float32)

    @property
    def time_step(self) -> float:
        """Simulated seconds per step."""
        return self._physics.tau

    def reset(self) -> np.ndarray:
        """Start a new episode and return its first state."""
        self._physics.reset(seed=self._seed)
        self._seed = None  # seed only once, otherwise all episodes would be identical
        self.steps = 0
        self.last_gust = 0.0
        return self.state

    def push(self, velocity_change: float) -> None:
        """Apply a gust of wind: change the cart velocity at once."""
        x, velocity, angle, angular_velocity = self._physics.state
        self._physics.state = np.array([x, velocity + velocity_change, angle, angular_velocity])
        self.last_gust = velocity_change

    def step(self, action: int | None) -> tuple[np.ndarray, float, bool, bool]:
        """Advance one step.

        ``action`` is 0 (push left), 1 (push right) or ``None`` (no push). Returns the new
        state, the reward, whether the pole fell, and whether the time limit was reached.
        """
        settings = self.settings
        self._physics.theta_threshold_radians = np.radians(settings.angle_limit_deg)
        self._physics.x_threshold = settings.distance_limit

        self._physics.force_mag = 0.0 if action is None else self._push_force
        _, _, fallen, _, _ = self._physics.step(1 if action is None else action)
        self.steps += 1

        self.last_gust = 0.0
        if self._rng.random() < settings.wind_probability:
            self.push(self._rng.uniform(-settings.wind_strength, settings.wind_strength))

        state = self.state
        reward = FALL_PENALTY if fallen else 1.0 - CENTRE_PENALTY * abs(float(state[0]))
        timed_out = not fallen and self.steps >= settings.max_steps
        return state, reward, bool(fallen), timed_out

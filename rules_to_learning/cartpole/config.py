"""Settings of the cart-pole environment and of the training run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL = MODELS_DIR / "cartpole_dqn.pt"

STATE_SIZE = 4  # cart position, cart velocity, pole angle, pole angular velocity
ACTION_SIZE = 2  # push left, push right
HIDDEN_SIZE = 128


@dataclass
class EnvSettings:
    """Rules of one episode."""

    angle_limit_deg: float = 15.0
    distance_limit: float = 2.4
    max_steps: int = 500
    # In every step a random gust changes the cart velocity with this probability.
    wind_probability: float = 0.0
    wind_strength: float = 1.0


@dataclass
class TrainSettings:
    """Hyperparameters of the Double DQN agent and of the training loop."""

    episodes: int = 400
    learning_rate: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 128
    memory_size: int = 50_000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.98
    # Exploration used when an already trained model is trained further.
    epsilon_resume: float = 0.05
    target_update_steps: int = 500
    # Every ``evaluate_every`` episodes the agent plays without exploration, and the best
    # version seen so far is the one that is kept.
    evaluate_every: int = 10
    evaluation_episodes: int = 10
    seed: int = 1

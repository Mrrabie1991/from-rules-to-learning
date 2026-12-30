"""Double DQN agent: Q-network, replay memory, learning step and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from rules_to_learning.cartpole.config import (
    ACTION_SIZE,
    HIDDEN_SIZE,
    STATE_SIZE,
    TrainSettings,
)

# The network is tiny: one thread is faster than sharing the work between several, and it
# leaves the other CPU cores free for the interface.
torch.set_num_threads(1)


class QNetwork(nn.Module):
    """Estimate the future reward of both actions from the current state."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, ACTION_SIZE),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

    @torch.no_grad()
    def best_action(self, state: np.ndarray) -> int:
        """Return the action with the highest estimated value."""
        return int(self(torch.from_numpy(state).unsqueeze(0)).argmax())


class ReplayMemory:
    """Fixed-size store of past transitions; the oldest ones are overwritten first."""

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.fallen = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.size = 0
        self._next = 0
        self._rng = rng

    def add(self, state, action: int, reward: float, next_state, fallen: bool) -> None:
        """Store one transition."""
        i = self._next
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.fallen[i] = fallen
        self._next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Return a random batch as tensors."""
        rows = self._rng.integers(self.size, size=batch_size)
        arrays = (self.states, self.actions, self.rewards, self.next_states, self.fallen)
        return tuple(torch.from_numpy(array[rows]) for array in arrays)


class DoubleDQNAgent:
    """Learn to balance the pole from rewards alone."""

    def __init__(self, settings: TrainSettings) -> None:
        self.settings = settings
        self.epsilon = settings.epsilon_start
        self.network = QNetwork()
        self.target_network = QNetwork()
        self.target_network.load_state_dict(self.network.state_dict())
        self._optimizer = torch.optim.Adam(self.network.parameters(), lr=settings.learning_rate)
        self._loss = nn.SmoothL1Loss()
        self._rng = np.random.default_rng(settings.seed)
        self.memory = ReplayMemory(settings.memory_size, self._rng)
        self._updates = 0

    def resume_from(self, network: QNetwork) -> None:
        """Continue from an already trained network, with little exploration."""
        self.network.load_state_dict(network.state_dict())
        self.target_network.load_state_dict(network.state_dict())
        self.epsilon = self.settings.epsilon_resume

    def act(self, state: np.ndarray) -> int:
        """Choose an action: usually the best known one, sometimes a random one."""
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(ACTION_SIZE))
        return self.network.best_action(state)

    def learn(self) -> None:
        """Improve the network with one random batch of past experience."""
        settings = self.settings
        if self.memory.size < settings.batch_size:
            return

        states, actions, rewards, next_states, fallen = self.memory.sample(settings.batch_size)
        with torch.no_grad():
            # Double DQN: one network selects the next action, the other one rates it.
            next_actions = self.network(next_states).argmax(dim=1, keepdim=True)
            next_values = self.target_network(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + settings.gamma * next_values * (1.0 - fallen)

        values = self.network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self._loss(values, targets)
        self._optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self._optimizer.step()

        self._updates += 1
        if self._updates % settings.target_update_steps == 0:
            self.target_network.load_state_dict(self.network.state_dict())

    def end_episode(self) -> None:
        """Explore a little less in the next episode."""
        settings = self.settings
        self.epsilon = max(settings.epsilon_min, self.epsilon * settings.epsilon_decay)


def save_network(network: QNetwork, path: Path) -> None:
    """Save the weights of a network."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": network.state_dict()}, path)


def load_network(path: Path) -> QNetwork:
    """Load a network saved by ``save_network``.

    ``weights_only`` stops a downloaded file from running code while it is being loaded.
    Raises ``ValueError`` when the file is not a model of this project.
    """
    network = QNetwork()
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        network.load_state_dict(checkpoint["model"])
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ValueError(f"{Path(path).name} is not a compatible cart-pole model") from error
    network.eval()
    return network

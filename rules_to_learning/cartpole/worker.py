"""Background thread that trains the agent while the window stays responsive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from rules_to_learning.cartpole.agent import QNetwork, save_network
from rules_to_learning.cartpole.config import EnvSettings, TrainSettings
from rules_to_learning.cartpole.training import train

LIVE_VIEW_EVERY = 2  # steps between two live pictures
LIVE_VIEW_PAUSE_MS = 12


class TrainingWorker(QThread):
    """Run one training session and save the best model."""

    state_ready = pyqtSignal(np.ndarray, int)
    episode_done = pyqtSignal(object)
    model_saved = pyqtSignal(Path, float)
    failed = pyqtSignal(str)

    def __init__(
        self,
        env_settings: EnvSettings,
        train_settings: TrainSettings,
        output: Path,
        start_from: QNetwork | None,
    ) -> None:
        super().__init__()
        self._env_settings = env_settings
        self._train_settings = train_settings
        self._output = output
        self._start_from = start_from
        self.live_view = False  # can be switched on and off during training

    def _on_step(self, state: np.ndarray, steps: int) -> None:
        if self.live_view and steps % LIVE_VIEW_EVERY == 0:
            self.state_ready.emit(state, steps)
            self.msleep(LIVE_VIEW_PAUSE_MS)

    def run(self) -> None:
        """Train until all episodes are played or an interruption is requested."""
        try:
            result = train(
                self._env_settings,
                self._train_settings,
                start_from=self._start_from,
                on_step=self._on_step,
                on_episode=self.episode_done.emit,
                should_stop=self.isInterruptionRequested,
            )
            save_network(result.network, self._output)
        except Exception as error:  # an error in a thread would otherwise close the whole app
            self.failed.emit(str(error))
        else:
            self.model_saved.emit(self._output, result.best_evaluation)

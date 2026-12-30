"""Desktop app: balance the pole by hand, train an agent and watch it take over."""

from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QCloseEvent, QKeyEvent
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rules_to_learning.cartpole.agent import QNetwork, load_network
from rules_to_learning.cartpole.config import (
    DEFAULT_MODEL,
    MODELS_DIR,
    EnvSettings,
    TrainSettings,
)
from rules_to_learning.cartpole.environment import CartPole
from rules_to_learning.cartpole.training import EpisodeReport
from rules_to_learning.cartpole.widgets import LearningCurve, SceneWidget
from rules_to_learning.cartpole.worker import TrainingWorker

MANUAL, AGENT = "You (arrow keys)", "Trained agent"
SPEEDS = {"Slow (0.4x)": 0.4, "Real time (1x)": 1.0, "Fast (2x)": 2.0}
WIND_PROBABILITY = 0.05

STYLE_SHEET = """
QMainWindow, QWidget { background: #1c1f26; color: #eceef2; font-size: 13px; }
QGroupBox { border: 1px solid #323743; border-radius: 8px; margin-top: 11px; padding: 9px 9px 7px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #9aa1ad; }
QFrame#tile { background: #14161b; border-radius: 8px; }
QFrame#tile QLabel { background: transparent; }
QLabel#tileName { color: #9aa1ad; font-size: 12px; }
QLabel#tileValue { font-size: 22px; font-weight: 600; }
QLabel#status, QLabel#hint { color: #9aa1ad; }
QPushButton { background: #323743; border: none; border-radius: 6px; padding: 8px 12px; }
QPushButton:hover { background: #3d4351; }
QPushButton:disabled { background: #262a33; color: #636a77; }
QPushButton#primary { background: #1f6fcb; font-weight: 600; }
QPushButton#primary:hover { background: #2b7fdf; }
QPushButton#primary:disabled { background: #262a33; color: #636a77; }
QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox {
    background: #14161b; border: 1px solid #323743; border-radius: 5px; padding: 4px 7px; }
QCheckBox::indicator {
    width: 14px; height: 14px; border: 1px solid #636a77; border-radius: 4px; background: #14161b; }
QCheckBox::indicator:checked { background: #338ced; border-color: #338ced; }
QCheckBox:disabled { color: #636a77; }
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus { border-color: #338ced; }
"""


class StatTile(QFrame):
    """A small box with a name and a large value."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setObjectName("tile")
        title = QLabel(name)
        title.setObjectName("tileName")
        self._value = QLabel("0")
        self._value.setObjectName("tileValue")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(0)
        layout.addWidget(title)
        layout.addWidget(self._value)

    def set_value(self, text: str) -> None:
        """Show a new value."""
        self._value.setText(text)


class MainWindow(QMainWindow):
    """Main window with the scene on the left and the controls on the right."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Cart-Pole: from rules to learning")
        self.resize(1120, 760)

        self._env = CartPole()
        self._state = self._env.reset()
        self._network: QNetwork | None = None
        self._worker: TrainingWorker | None = None
        self._running = False
        self._finished = False
        self._best = 0
        self._held_keys: set[int] = set()

        self._build_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)

        self._change_speed()
        if DEFAULT_MODEL.exists():
            self._load_model(DEFAULT_MODEL)
        self.reset()

    # Building the window

    def _build_ui(self) -> None:
        self._scene = SceneWidget()
        self._steps_tile = StatTile("Steps survived")
        self._best_tile = StatTile("Best in this mode")
        self._angle_tile = StatTile("Pole angle")
        tiles = QHBoxLayout()
        for tile in (self._steps_tile, self._best_tile, self._angle_tile):
            tiles.addWidget(tile)
        self._curve = LearningCurve()

        left = QVBoxLayout()
        left.addWidget(self._scene, stretch=1)
        left.addLayout(tiles)
        left.addWidget(self._curve)

        right = QVBoxLayout()
        right.addWidget(self._build_play_group())
        right.addWidget(self._build_environment_group())
        right.addWidget(self._build_training_group())
        right.addStretch(1)
        self._status = QLabel("Ready")
        self._status.setObjectName("status")
        self._status.setWordWrap(True)
        self._status.setMinimumHeight(38)
        right.addWidget(self._status)
        panel = QWidget()
        panel.setLayout(right)
        panel.setFixedWidth(330)
        right.setContentsMargins(0, 0, 0, 0)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)
        layout.addLayout(left, stretch=1)
        layout.addWidget(panel)
        self.setCentralWidget(central)

        # Buttons must not take the keyboard focus, or Space and the arrows stop working.
        for button in self.findChildren(QPushButton) + self.findChildren(QCheckBox):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for box in self.findChildren(QAbstractSpinBox):
            # The style sheet hides the small arrows; typing, the wheel and up/down keys work.
            box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        for field in self.findChildren(QAbstractSpinBox) + self.findChildren(QLineEdit):
            field.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._scene.setFocus()

    def _build_play_group(self) -> QGroupBox:
        self._driver_box = QComboBox()
        self._driver_box.addItems([MANUAL, AGENT])
        self._driver_box.currentTextChanged.connect(self._change_driver)
        self._speed_box = QComboBox()
        self._speed_box.addItems(SPEEDS)
        self._speed_box.currentTextChanged.connect(self._change_speed)
        self._start_button = QPushButton("Start")
        self._start_button.setObjectName("primary")
        self._start_button.clicked.connect(self.toggle_running)
        self._reset_button = QPushButton("Reset")
        self._reset_button.clicked.connect(self.reset)
        self._load_button = QPushButton("Load model...")
        self._load_button.clicked.connect(self._choose_model)
        self._hint = QLabel()
        self._hint.setObjectName("hint")
        self._hint.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addWidget(self._start_button, stretch=2)
        buttons.addWidget(self._reset_button, stretch=1)
        form = QFormLayout()
        form.addRow("Driver", self._driver_box)
        form.addRow("Speed", self._speed_box)
        group = QGroupBox("Play")
        layout = QVBoxLayout(group)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self._load_button)
        layout.addWidget(self._hint)
        return group

    def _build_environment_group(self) -> QGroupBox:
        defaults = EnvSettings()
        self._angle_box = self._number_box(5, 45, defaults.angle_limit_deg, 1, "°")
        self._distance_box = self._number_box(1, 4, defaults.distance_limit, 0.1)
        self._wind_box = self._number_box(0.1, 2, defaults.wind_strength, 0.1)
        self._steps_box = QSpinBox()
        self._steps_box.setRange(100, 5000)
        self._steps_box.setSingleStep(100)
        self._steps_box.setValue(defaults.max_steps)
        self._steps_box.valueChanged.connect(self._apply_settings)
        self._wind_check = QCheckBox("Random wind")
        self._wind_check.toggled.connect(self._apply_settings)

        group = QGroupBox("Environment")
        form = QFormLayout(group)
        form.addRow("Angle limit", self._angle_box)
        form.addRow("Distance limit", self._distance_box)
        form.addRow("Step limit", self._steps_box)
        form.addRow("Wind strength", self._wind_box)
        form.addRow(self._wind_check)
        return group

    def _number_box(
        self, low: float, high: float, value: float, step: float, suffix: str = ""
    ) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setDecimals(1)
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setValue(value)
        box.setSuffix(suffix)
        box.valueChanged.connect(self._apply_settings)
        return box

    def _build_training_group(self) -> QGroupBox:
        self._episodes_box = QSpinBox()
        self._episodes_box.setRange(1, 5000)
        self._episodes_box.setValue(100)
        self._name_box = QLineEdit("my_agent")
        self._continue_check = QCheckBox("Continue from the loaded model")
        self._live_check = QCheckBox("Show the training live (slower)")
        self._live_check.setChecked(True)
        self._live_check.toggled.connect(self._toggle_live_view)
        self._train_button = QPushButton("Train")
        self._train_button.setObjectName("primary")
        self._train_button.clicked.connect(self.start_training)
        self._stop_button = QPushButton("Stop and keep the best")
        self._stop_button.setEnabled(False)
        self._stop_button.clicked.connect(self.stop_training)

        form = QFormLayout()
        form.addRow("Episodes", self._episodes_box)
        form.addRow("Model name", self._name_box)
        buttons = QHBoxLayout()
        buttons.addWidget(self._train_button, stretch=1)
        buttons.addWidget(self._stop_button, stretch=2)
        group = QGroupBox("Training")
        layout = QVBoxLayout(group)
        layout.addLayout(form)
        layout.addWidget(self._continue_check)
        layout.addWidget(self._live_check)
        layout.addLayout(buttons)
        return group

    # Playing

    @property
    def is_training(self) -> bool:
        """Whether a training session is running."""
        return self._worker is not None

    @property
    def _agent_drives(self) -> bool:
        return self._driver_box.currentText() == AGENT

    def _settings(self) -> EnvSettings:
        return EnvSettings(
            angle_limit_deg=self._angle_box.value(),
            distance_limit=self._distance_box.value(),
            max_steps=self._steps_box.value(),
            wind_probability=WIND_PROBABILITY if self._wind_check.isChecked() else 0.0,
            wind_strength=self._wind_box.value(),
        )

    def _apply_settings(self) -> None:
        # A running training session keeps the settings it was started with.
        if not self.is_training:
            self._env.settings = self._settings()
            self._scene.set_limits(self._angle_box.value(), self._distance_box.value())

    def _change_speed(self) -> None:
        speed = SPEEDS[self._speed_box.currentText()]
        self._timer.setInterval(round(1000 * self._env.time_step / speed))

    def _change_driver(self) -> None:
        self._best = 0
        self._best_tile.set_value("0")
        self.reset()

    def toggle_running(self) -> None:
        """Start, pause or continue the current episode."""
        if self.is_training:
            return
        if self._agent_drives and self._network is None:
            self._status.setText("Load or train a model first.")
            return
        if self._finished:
            self.reset()
        self._running = not self._running
        self._start_button.setText("Pause" if self._running else "Continue")
        self._scene.show_message("" if self._running else "Paused")
        self._scene.setFocus()
        if self._running:
            self._timer.start()
        else:
            self._timer.stop()

    def reset(self) -> None:
        """Start a new episode and wait for the user."""
        if self.is_training:
            return
        self._timer.stop()
        self._running = self._finished = False
        self._held_keys.clear()
        self._apply_settings()
        self._state = self._env.reset()
        self._start_button.setText("Start")
        self._scene.show_state(self._state)
        self._scene.show_message("Press Space to start")
        self._show_numbers(self._state, 0)
        self._hint.setText(
            "Space: start or pause. Left and right arrows: "
            + ("send a gust of wind." if self._agent_drives else "push the cart.")
        )

    def _manual_action(self) -> int | None:
        left = Qt.Key.Key_Left in self._held_keys
        right = Qt.Key.Key_Right in self._held_keys
        if left == right:
            return None  # no key, or both keys: do not push at all
        return 0 if left else 1

    def _advance(self) -> None:
        if self._agent_drives:
            action = self._network.best_action(self._state)
        else:
            action = self._manual_action()
        self._state, _, fallen, timed_out = self._env.step(action)
        self._scene.show_state(self._state, self._env.last_gust)
        self._show_numbers(self._state, self._env.steps)

        if self._env.steps > self._best:
            self._best = self._env.steps
            self._best_tile.set_value(str(self._best))
        if fallen or timed_out:
            self._timer.stop()
            self._running = False
            self._finished = True
            self._start_button.setText("Start again")
            result = "Balanced until the end!" if timed_out else "The balance was lost."
            self._scene.show_message(f"{result} Press Space to try again")

    def _show_numbers(self, state: np.ndarray, steps: int) -> None:
        self._steps_tile.set_value(str(steps))
        self._angle_tile.set_value(f"{np.degrees(state[2]):+.1f}°")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt naming)
        key = event.key()
        if event.isAutoRepeat():
            return
        if key == Qt.Key.Key_Space:
            self.toggle_running()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self._held_keys.add(key)
            if self._running and self._agent_drives:
                direction = 1 if key == Qt.Key.Key_Right else -1
                gust = direction * self._wind_box.value()
                self._env.push(gust)
                self._state = self._env.state
                self._scene.show_state(self._state, gust)
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt naming)
        if not event.isAutoRepeat():
            self._held_keys.discard(event.key())
        super().keyReleaseEvent(event)

    # Models and training

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a trained model", str(MODELS_DIR), "PyTorch models (*.pt *.pth)"
        )
        if path:
            self._load_model(Path(path))

    def _load_model(self, path: Path) -> None:
        try:
            self._network = load_network(path)
        except (OSError, ValueError) as error:
            self._status.setText(f"Could not load the model: {error}")
            return
        self._status.setText(f"Loaded model: {path.name}")

    def start_training(self) -> None:
        """Train in the background with the current settings."""
        if self.is_training:
            return
        self.reset()
        name = re.sub(r"[^\w-]+", "_", self._name_box.text()).strip("_") or "agent"
        output = MODELS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.pt"
        settings = TrainSettings(episodes=self._episodes_box.value())
        start_from = self._network if self._continue_check.isChecked() else None

        self._worker = TrainingWorker(self._settings(), settings, output, start_from)
        self._worker.live_view = self._live_check.isChecked()
        self._worker.state_ready.connect(self._show_training_state)
        self._worker.episode_done.connect(self._show_episode)
        self._worker.model_saved.connect(self._training_saved)
        self._worker.failed.connect(self._training_failed)
        self._worker.finished.connect(self._training_finished)
        self._curve.start(settings.episodes, self._steps_box.value())
        self._set_controls_enabled(False)
        self._scene.show_message("Training")
        self._status.setText("Training started.")
        self._worker.start()

    def stop_training(self) -> None:
        """Ask the training session to stop; the best model so far is still saved."""
        if self._worker is not None:
            self._worker.requestInterruption()
            self._stop_button.setEnabled(False)
            self._status.setText("Stopping...")

    def _toggle_live_view(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.live_view = enabled

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self._start_button,
            self._reset_button,
            self._load_button,
            self._driver_box,
            self._train_button,
        ):
            widget.setEnabled(enabled)
        self._stop_button.setEnabled(not enabled)

    def _show_training_state(self, state: np.ndarray, steps: int) -> None:
        self._scene.show_state(state)
        self._show_numbers(state, steps)

    def _show_episode(self, report: EpisodeReport) -> None:
        self._curve.add(report.steps, report.evaluation)
        self._status.setText(
            f"Episode {report.episode}: {report.steps} steps, exploration {report.epsilon:.0%}"
        )

    def _training_saved(self, path: Path, best_evaluation: float) -> None:
        self._load_model(path)
        self._driver_box.setCurrentText(AGENT)
        self._status.setText(
            f"Saved {path.name}. It survives {best_evaluation:.0f} steps on average."
        )

    def _training_failed(self, message: str) -> None:
        self._status.setText(f"Training failed: {message}")

    def _training_finished(self) -> None:
        self._worker = None
        self._set_controls_enabled(True)
        self.reset()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt naming)
        self._timer.stop()
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait()
        super().closeEvent(event)


def run() -> int:
    """Open the app and return its exit code."""
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE_SHEET)
    window = MainWindow()
    window.show()
    return app.exec()

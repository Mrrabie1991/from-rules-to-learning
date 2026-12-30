import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from rules_to_learning.cartpole import app as app_module  # noqa: E402


@pytest.fixture(scope="module")
def application():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path)
    window = app_module.MainWindow()
    window.show()
    yield window
    window.close()


def wait_until(condition, timeout_ms=30_000):
    """Process Qt events until the condition holds."""
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: condition() and loop.quit())
    poll.start(20)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    assert condition()


def test_manual_mode_pushes_only_while_a_key_is_held(window):
    assert window._manual_action() is None
    QTest.keyPress(window._scene, Qt.Key.Key_Right)
    assert window._manual_action() == 1
    QTest.keyRelease(window._scene, Qt.Key.Key_Right)
    assert window._manual_action() is None


def test_space_starts_and_pauses(window):
    QTest.keyClick(window._scene, Qt.Key.Key_Space)
    assert window._running
    QTest.keyClick(window._scene, Qt.Key.Key_Space)
    assert not window._running


def test_arrow_key_is_wind_when_the_agent_drives(window):
    window._driver_box.setCurrentText(app_module.AGENT)
    window.toggle_running()
    before = window._env.state[1]
    QTest.keyClick(window._scene, Qt.Key.Key_Right)
    assert window._env.state[1] - before == pytest.approx(window._wind_box.value(), abs=1e-5)


def test_training_saves_and_loads_a_model(window, tmp_path):
    window._episodes_box.setValue(3)
    window._name_box.setText("../bad name")
    window.start_training()
    assert window.is_training
    wait_until(lambda: not window.is_training)
    saved = list(tmp_path.glob("bad_name_*.pt"))
    assert len(saved) == 1
    assert window._agent_drives
    assert window._train_button.isEnabled()


def test_training_can_be_stopped(window, tmp_path):
    window._episodes_box.setValue(5000)
    window.start_training()
    QTimer.singleShot(300, window.stop_training)
    wait_until(lambda: not window.is_training)
    assert list(tmp_path.glob("*.pt"))


def test_closing_during_training_is_safe(window):
    window._episodes_box.setValue(5000)
    window.start_training()
    window.close()
    assert window._worker is None or window._worker.isFinished()

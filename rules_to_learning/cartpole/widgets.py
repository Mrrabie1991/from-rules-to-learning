"""Custom-painted widgets of the desktop app: the cart-pole scene and the learning curve."""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

BACKGROUND = "#14161b"
GRID = "#2a2e37"
TEXT = "#eceef2"
MUTED = "#9aa1ad"
BLUE = "#338ced"
ORANGE = "#e76624"
RED = "#eb6263"

POLE_LENGTH = 1.0  # full length in the units of the physics engine


class SceneWidget(QWidget):
    """Draw the cart, the pole, the limits and the last gust of wind."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(560, 330)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._state = np.zeros(4, dtype=np.float32)
        self._angle_limit = 15.0
        self._distance_limit = 2.4
        self._message = ""
        self._gust = 0.0

    def set_limits(self, angle_limit_deg: float, distance_limit: float) -> None:
        """Set the limits that end an episode."""
        self._angle_limit = angle_limit_deg
        self._distance_limit = distance_limit
        self.update()

    def show_state(self, state: np.ndarray, gust: float = 0.0) -> None:
        """Draw a new state. A gust stays visible for a moment and then fades."""
        self._state = state
        self._gust = gust if gust else self._gust * 0.88
        self.update()

    def show_message(self, message: str) -> None:
        """Show a message at the top of the scene; an empty text removes it."""
        self._message = message
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(BACKGROUND))

        scale = min(self.width() / (2 * self._distance_limit + 1.6), self.height() / 1.9)
        track_y = self.height() * 0.72
        centre_x = self.width() / 2
        x, _, angle, _ = (float(value) for value in self._state)

        self._draw_track(painter, centre_x, track_y, scale)
        self._draw_cart(painter, centre_x + x * scale, track_y, angle, scale)
        if abs(self._gust) > 0.05:
            self._draw_gust(painter, centre_x + x * scale, track_y, scale)
        if self._message:
            painter.setPen(QColor(TEXT))
            painter.setFont(self._font(13, bold=True))
            area = QRectF(0, 14, self.width(), 30)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self._message)

    def _font(self, size: int, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPointSize(size)
        font.setBold(bold)
        return font

    def _draw_track(self, painter: QPainter, centre: float, y: float, scale: float) -> None:
        painter.setPen(QPen(QColor(GRID), 3))
        painter.drawLine(QPointF(0, y), QPointF(self.width(), y))
        painter.setFont(self._font(9))
        for side in (-1, 1):
            limit_x = centre + side * self._distance_limit * scale
            painter.setPen(QPen(QColor(RED), 2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(limit_x, y - 34), QPointF(limit_x, y + 14))
            painter.setPen(QColor(MUTED))
            label = QRectF(limit_x - 40, y + 18, 80, 18)
            painter.drawText(
                label, Qt.AlignmentFlag.AlignCenter, f"{side * self._distance_limit:g}"
            )

    def _draw_cart(self, painter: QPainter, x: float, y: float, angle: float, scale: float) -> None:
        width, height = 0.5 * scale, 0.24 * scale
        wheel = 0.07 * scale
        axle = QPointF(x, y - wheel - height)
        length = POLE_LENGTH * scale

        # Light wedge: the angles that still count as balanced.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(51, 140, 237, 26))
        reach = length * 1.08
        circle = QRectF(axle.x() - reach, axle.y() - reach, 2 * reach, 2 * reach)
        start = int((90 - self._angle_limit) * 16)
        painter.drawPie(circle, start, int(2 * self._angle_limit * 16))

        painter.setBrush(QColor(BLUE))
        body = QRectF(x - width / 2, y - wheel - height, width, height)
        painter.drawRoundedRect(body, 6, 6)
        painter.setBrush(QColor("#c9ced8"))
        for side in (-1, 1):
            painter.drawEllipse(QPointF(x + side * width * 0.3, y - wheel), wheel, wheel)

        tip = QPointF(axle.x() + length * math.sin(angle), axle.y() - length * math.cos(angle))
        pen = QPen(QColor(ORANGE), max(5.0, 0.07 * scale))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(axle, tip)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(TEXT))
        painter.drawEllipse(axle, 0.035 * scale, 0.035 * scale)

    def _draw_gust(self, painter: QPainter, x: float, y: float, scale: float) -> None:
        direction = 1 if self._gust > 0 else -1
        color = QColor(TEXT)
        color.setAlpha(int(min(1.0, abs(self._gust)) * 220))
        painter.setPen(QPen(color, 2.5))
        for row in (0.1, 0.19, 0.28):
            tail = x - direction * scale * (0.78 + row / 2)
            head = x - direction * scale * 0.36
            row_y = y - row * scale
            painter.drawLine(QPointF(tail, row_y), QPointF(head, row_y))
            for offset in (-5, 5):
                painter.drawLine(
                    QPointF(head, row_y), QPointF(head - direction * 8, row_y + offset)
                )


class LearningCurve(QWidget):
    """Plot the steps survived in every training episode, live."""

    MARGIN_LEFT, MARGIN_TOP, MARGIN_RIGHT, MARGIN_BOTTOM = 46, 40, 16, 26

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(170)
        self._episodes = 1
        self._limit = 500
        self._steps: list[int] = []
        self._evaluations: list[tuple[int, float]] = []

    def start(self, episodes: int, limit: int) -> None:
        """Clear the plot for a new training run."""
        self._episodes = episodes
        self._limit = limit
        self._steps = []
        self._evaluations = []
        self.update()

    def add(self, steps: int, evaluation: float | None) -> None:
        """Add one finished episode."""
        self._steps.append(steps)
        if evaluation is not None:
            self._evaluations.append((len(self._steps), evaluation))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(BACKGROUND))
        plot = QRectF(self.rect()).adjusted(
            self.MARGIN_LEFT, self.MARGIN_TOP, -self.MARGIN_RIGHT, -self.MARGIN_BOTTOM
        )

        def point(episode: int, steps: float) -> QPointF:
            across = (episode - 1) / max(1, self._episodes - 1)
            return QPointF(
                plot.left() + across * plot.width(),
                plot.bottom() - min(1.0, steps / self._limit) * plot.height(),
            )

        if not self._steps:
            painter.setPen(QColor(MUTED))
            painter.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                "The learning curve appears here during training",
            )
            return
        self._draw_axes(painter, plot)
        every = [point(i, steps) for i, steps in enumerate(self._steps, start=1)]
        self._draw_line(painter, every, QColor("#6b7280"), 1.2)
        evaluated = [point(episode, steps) for episode, steps in self._evaluations]
        self._draw_line(painter, evaluated, QColor(BLUE), 2.2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BLUE))
        for dot in evaluated:
            painter.drawEllipse(dot, 3.5, 3.5)

    def _draw_axes(self, painter: QPainter, plot: QRectF) -> None:
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        for value in (0, self._limit // 2, self._limit):
            y = plot.bottom() - value / self._limit * plot.height()
            painter.setPen(QPen(QColor(GRID), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(MUTED))
            label = QRectF(0, y - 9, plot.left() - 8, 18)
            painter.drawText(
                label, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(value)
            )
        below = QRectF(plot.left(), plot.bottom() + 5, plot.width(), 18)
        painter.drawText(below, Qt.AlignmentFlag.AlignRight, f"episode {self._episodes}")
        painter.drawText(below, Qt.AlignmentFlag.AlignLeft, "episode 1")

        x = plot.left()
        for color, text in (("#6b7280", "Steps per episode"), (BLUE, "Without exploration")):
            painter.setPen(QPen(QColor(color), 2.5))
            painter.drawLine(QPointF(x, 19), QPointF(x + 18, 19))
            painter.setPen(QColor(TEXT))
            painter.drawText(QPointF(x + 25, 23), text)
            x += 180

    @staticmethod
    def _draw_line(painter: QPainter, points: list[QPointF], color: QColor, width: float) -> None:
        if len(points) < 2:
            return
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        painter.setPen(QPen(color, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

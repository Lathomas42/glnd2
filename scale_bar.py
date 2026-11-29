"""Scale bar: a round-number length drawn bottom-right, on screen and in exports."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen

_NICE_STEPS = (1, 2, 5)


def nice_length_um(um_per_px: float, target_px: float) -> float:
    """The largest 1/2/5 × 10^k µm length no longer than `target_px` pixels
    (never less than the smallest such length)."""
    target_um = max(um_per_px * target_px, 1e-9)
    exp = math.floor(math.log10(target_um))
    best = _NICE_STEPS[0] * 10.0 ** exp
    for step in _NICE_STEPS:
        if step * 10.0 ** exp <= target_um:
            best = step * 10.0 ** exp
    return best


def format_length(um: float) -> str:
    if um >= 1000:
        return f"{um / 1000:g} mm"
    return f"{um:g} µm"


def paint(painter: QPainter, width: float, height: float, um_per_px: float,
          margin: float | None = None, fraction: float = 0.15):
    """Paint a scale bar into the bottom-right of a `width`×`height` area
    whose pixels are `um_per_px` µm wide, about `fraction` of the width long.
    Sizes scale with the area, so exports look the same at any resolution."""
    if not um_per_px or width < 20 or height < 20:
        return
    unit = max(min(width, height) / 100.0, 1.0)  # 1% of the short side
    margin = 3 * unit if margin is None else margin
    length_um = nice_length_um(um_per_px, fraction * width)
    bar_w = length_um / um_per_px
    bar_h = max(unit * 0.9, 2.0)
    x1 = width - margin
    x0 = x1 - bar_w
    y1 = height - margin
    y0 = y1 - bar_h

    font = QFont()
    font.setPixelSize(max(int(round(unit * 2.6)), 10))
    font.setBold(True)
    label = format_length(length_um)
    fm = QFontMetricsF(font)

    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(255, 255, 255))
    painter.drawRect(QRectF(x0, y0, bar_w, bar_h))
    painter.setFont(font)
    text_x = x0 + (bar_w - fm.horizontalAdvance(label)) / 2
    text_y = y0 - unit * 0.8 - fm.descent()
    # A soft dark outline keeps the label readable over bright tissue.
    painter.setPen(QPen(QColor(0, 0, 0, 160)))
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        painter.drawText(QPointF(text_x + dx, text_y + dy), label)
    painter.setPen(QPen(QColor(255, 255, 255)))
    painter.drawText(QPointF(text_x, text_y), label)
    painter.restore()


def burn_in(rgb: np.ndarray, um_per_px: float) -> np.ndarray:
    """Return a copy of an (H, W, 3) uint8 image with a scale bar drawn on it."""
    h, w = rgb.shape[:2]
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    img = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)
    painter = QPainter(img)
    paint(painter, w, h, um_per_px)
    painter.end()
    return rgba[..., :3].copy()

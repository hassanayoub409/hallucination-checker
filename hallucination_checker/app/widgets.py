"""Small painted widgets: token chips, heatmaps, bars, line charts, vector strips."""

from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from . import theme


_LUTS = {}


def to_image(values, colour, signed=False):
    """Colour a 2-D array of values in [0, 1] (or [-1, 1] if signed) through a 256-entry table."""
    key = (colour, signed)
    if key not in _LUTS:
        ts = np.linspace(-1, 1, 256) if signed else np.linspace(0, 1, 256)
        _LUTS[key] = np.array([[*colour(t).getRgb()[:3]] for t in ts], dtype=np.uint8)
    lut = _LUTS[key]
    v = np.nan_to_num(np.asarray(values, dtype=float))
    idx = np.clip(((v + 1) / 2 if signed else v) * 255, 0, 255).astype(np.uint8)
    rgb = lut[idx]
    rows, cols = idx.shape
    argb = np.empty((rows, cols, 4), dtype=np.uint8)
    argb[..., 0], argb[..., 1], argb[..., 2], argb[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
    img = QImage(argb.tobytes(), cols, rows, cols * 4, QImage.Format.Format_RGB32)
    return img.copy()


def scaled_font(font, factor):
    """A copy of `font` scaled by `factor` (style sheets set sizes in pixels, not points)."""
    f = QFont(font)
    if f.pointSizeF() > 0:
        f.setPointSizeF(f.pointSizeF() * factor)
    elif f.pixelSize() > 0:
        f.setPixelSize(max(1, round(f.pixelSize() * factor)))
    return f


def card(*widgets, margins=14, spacing=10):
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(margins, margins, margins, margins)
    lay.setSpacing(spacing)
    for w in widgets:
        # Labels keep their natural height; charts and text areas share the rest.
        lay.addWidget(w, 0 if isinstance(w, QLabel) else 1)
    return frame


def label(text="", name=None, wrap=True):
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    lab.setTextFormat(Qt.TextFormat.RichText)
    lab.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    return lab


class TokenFlow(QWidget):
    """Tokens laid out like text, as rounded chips. Click selects; colours are per token."""

    clicked = pyqtSignal(int)

    PAD_X, PAD_Y, GAP, LINE = 5, 3, 3, 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tokens, self.colours, self.tips = [], [], []
        self.selected = -1
        self.outline = set()
        self._rects = []
        self.font_ = QFont(self.font())
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_tokens(self, tokens, colours, tips=None, selected=-1, outline=()):
        self.tokens, self.colours = list(tokens), list(colours)
        self.tips = list(tips) if tips else [""] * len(tokens)
        self.selected, self.outline = selected, set(outline)
        self._layout(self.width() or 600)
        self.updateGeometry()
        self.update()

    def _layout(self, width):
        fm = QFontMetrics(self.font_)
        h = fm.height() + 2 * self.PAD_Y
        x = y = 0
        self._rects = []
        for t in self.tokens:
            w = fm.horizontalAdvance(t) + 2 * self.PAD_X
            if x + w > width and x > 0:
                x, y = 0, y + h + self.LINE
            self._rects.append(QRectF(x, y, w, h))
            x += w + self.GAP
        self._height = (y + h) if self._rects else h

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        self._layout(w)
        return int(self._height) + 2

    def sizeHint(self):
        return QSize(600, self.heightForWidth(self.width() or 600))

    def resizeEvent(self, e):
        self._layout(e.size().width())
        self.setMinimumHeight(int(self._height) + 2)
        super().resizeEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(self.font_)
        for i, (r, t) in enumerate(zip(self._rects, self.tokens)):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(self.colours[i]))
            p.drawRoundedRect(r, 4, 4)
            if i == self.selected or i in self.outline:
                p.setPen(QPen(QColor(theme.TEXT if i == self.selected else theme.GREEN), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(0.8, 0.8, -0.8, -0.8), 4, 4)
            p.setPen(QColor(theme.TEXT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, t)

    def _hit(self, pos):
        for i, r in enumerate(self._rects):
            if r.contains(QPointF(pos)):
                return i
        return -1

    def mouseMoveEvent(self, e):
        i = self._hit(e.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if i >= 0 else Qt.CursorShape.ArrowCursor)
        if i >= 0 and self.tips[i]:
            QToolTip.showText(e.globalPosition().toPoint(), self.tips[i], self)
        else:
            QToolTip.hideText()

    def mousePressEvent(self, e):
        i = self._hit(e.position())
        if i >= 0:
            self.clicked.emit(i)


class Heatmap(QWidget):
    """A matrix drawn as coloured cells. Hover shows the value; click emits (row, col)."""

    clicked = pyqtSignal(int, int)

    def __init__(self, colour=theme.sequential, vmin=0.0, vmax=1.0, parent=None):
        super().__init__(parent)
        self.colour, self.vmin, self.vmax = colour, vmin, vmax
        self.data = np.zeros((1, 1))
        self.row_labels = self.col_labels = None
        self.highlight_row = self.highlight_col = -1
        self.x_title = self.y_title = ""
        self.tip: Callable[..., str] = lambda *cell: f"{cell[-1]:.3f}"   # (row, col, value) -> text
        self.aspect: Optional[float] = None   # None = fill; otherwise cell width / height
        self._image = None
        self.setMouseTracking(True)
        self.setMinimumHeight(120)

    def set_data(self, data, vmin=None, vmax=None, row_labels=None, col_labels=None):
        self.data = np.asarray(data, dtype=float)
        if vmin is not None:
            self.vmin = vmin
        if vmax is not None:
            self.vmax = vmax
        self.row_labels, self.col_labels = row_labels, col_labels
        span = (self.vmax - self.vmin) or 1.0
        if self.colour is theme.diverging:
            img = to_image(self.data / max(abs(self.vmin), abs(self.vmax), 1e-9), self.colour, True)
        else:
            img = to_image((self.data - self.vmin) / span, self.colour)
        self._image = img
        self.update()

    def _plot_rect(self):
        left = 8 + (14 if self.y_title else 0)
        bottom = 8 + (16 if self.x_title else 0)
        r = QRectF(left, 4, self.width() - left - 6, self.height() - bottom - 4)
        if self.aspect:
            rows, cols = self.data.shape
            cw = min(r.width() / cols, r.height() / rows * self.aspect)
            r.setWidth(cw * cols)
            r.setHeight(cw / self.aspect * rows)
        return r

    def paintEvent(self, _):
        if self._image is None:
            return
        p = QPainter(self)
        r = self._plot_rect()
        p.drawImage(r, self._image)
        rows, cols = self.data.shape
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.drawRect(r)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.highlight_row >= 0:
            h = r.height() / rows
            p.setPen(QPen(QColor(theme.TEXT), 1.4))
            p.drawRect(QRectF(r.left(), r.top() + self.highlight_row * h, r.width(), h))
        if self.highlight_col >= 0:
            w = r.width() / cols
            p.setPen(QPen(QColor(theme.TEXT), 1.4))
            p.drawRect(QRectF(r.left() + self.highlight_col * w, r.top(), w, r.height()))
        p.setPen(QColor(theme.MUTED))
        p.setFont(scaled_font(self.font(), 0.85))
        if self.x_title:
            p.drawText(QRectF(r.left(), r.bottom() + 2, r.width(), 16),
                       Qt.AlignmentFlag.AlignCenter, self.x_title)
        if self.y_title:
            p.save()
            p.translate(10, r.center().y())
            p.rotate(-90)
            p.drawText(QRectF(-r.height() / 2, -8, r.height(), 16), Qt.AlignmentFlag.AlignCenter, self.y_title)
            p.restore()

    def _cell(self, pos):
        r = self._plot_rect()
        if not r.contains(QPointF(pos)):
            return None
        rows, cols = self.data.shape
        return (min(int((pos.y() - r.top()) / r.height() * rows), rows - 1),
                min(int((pos.x() - r.left()) / r.width() * cols), cols - 1))

    def mouseMoveEvent(self, e):
        cell = self._cell(e.position())
        if cell:
            QToolTip.showText(e.globalPosition().toPoint(), self.tip(*cell, self.data[cell]), self)
        else:
            QToolTip.hideText()

    def mousePressEvent(self, e):
        cell = self._cell(e.position())
        if cell:
            self.clicked.emit(*cell)


class Bars(QWidget):
    """Horizontal bars: [(label, value, colour, value_text)], values in [0, vmax]."""

    def __init__(self, parent=None, vmax=1.0, label_width=150):
        super().__init__(parent)
        self.items, self.vmax, self.label_width = [], vmax, label_width
        self.row_h = 24

    def set_items(self, items, vmax=None):
        self.items = items
        if vmax is not None:
            self.vmax = vmax
        self.setMinimumHeight(self.row_h * len(items) + 4)
        self.update()

    def sizeHint(self):
        return QSize(400, self.row_h * max(len(self.items), 1) + 4)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = QFontMetrics(self.font())
        value_w = 64
        bar_w = max(self.width() - self.label_width - value_w - 12, 10)
        for i, (name, value, colour, text) in enumerate(self.items):
            y = i * self.row_h + 2
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, y, self.label_width - 8, self.row_h - 4),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(name, Qt.TextElideMode.ElideRight, self.label_width - 10))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SOFT))
            p.drawRoundedRect(QRectF(self.label_width, y + 5, bar_w, self.row_h - 14), 3, 3)
            p.setBrush(QColor(colour))
            w = bar_w * max(0.0, min(1.0, value / (self.vmax or 1)))
            p.drawRoundedRect(QRectF(self.label_width, y + 5, max(w, 2), self.row_h - 14), 3, 3)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(self.label_width + bar_w + 8, y, value_w, self.row_h - 4),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class PairBars(QWidget):
    """Rows of two bars side by side: entailment (green) and contradiction (red), 0 to 1."""

    def __init__(self, parent=None, label_width=130):
        super().__init__(parent)
        self.rows, self.label_width, self.row_h = [], label_width, 24

    def set_rows(self, rows):
        """rows: [(label, entailment, contradiction)]"""
        self.rows = rows
        self.setMinimumHeight(self.row_h * (len(rows) + 1) + 4)
        self.update()

    def sizeHint(self):
        return QSize(600, self.row_h * (len(self.rows) + 1) + 4)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col_w = (self.width() - self.label_width - 16) / 2
        bar_w = max(col_w - 56, 10)
        p.setPen(QColor(theme.MUTED))
        for c, name in enumerate(("entailment", "contradiction")):
            p.drawText(QRectF(self.label_width + c * (col_w + 16), 0, col_w, self.row_h - 4),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        for i, (name, ent, con) in enumerate(self.rows):
            y = (i + 1) * self.row_h + 2
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, y, self.label_width - 10, self.row_h - 4),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, name)
            for c, (v, colour) in enumerate(((ent, theme.GREEN), (con, theme.RED))):
                x = self.label_width + c * (col_w + 16)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.SOFT))
                p.drawRoundedRect(QRectF(x, y + 5, bar_w, self.row_h - 14), 3, 3)
                p.setBrush(QColor(colour))
                p.drawRoundedRect(QRectF(x, y + 5, max(bar_w * v, 2), self.row_h - 14), 3, 3)
                p.setPen(QColor(theme.MUTED))
                p.drawText(QRectF(x + bar_w + 6, y, 50, self.row_h - 4),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{100 * v:.0f}%")


class LineChart(QWidget):
    """A few series over a shared x axis, labelled at their last point (no legend box)."""

    clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.series, self.x_labels, self.ymax, self.y_title = [], [], 1.0, ""
        self.marker = -1
        self.setMinimumHeight(200)

    def set_series(self, series, x_labels, ymax=1.0, y_title=""):
        """series: [(name, values, colour, dashed)]"""
        self.series, self.x_labels, self.ymax, self.y_title = series, x_labels, ymax, y_title
        self.update()

    def _rect(self):
        return QRectF(46, 10, self.width() - 46 - 120, self.height() - 10 - 28)

    def paintEvent(self, _):
        if not self.series:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._rect()
        n = len(self.x_labels)
        xs = [r.left() + (r.width() * i / max(n - 1, 1)) for i in range(n)]
        p.setFont(scaled_font(self.font(), 0.9))
        for frac in (0, 0.25, 0.5, 0.75, 1.0):
            y = r.bottom() - r.height() * frac
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(0, y - 8, 40, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{frac * self.ymax:.0%}" if self.ymax == 1.0 else f"{frac * self.ymax:.2g}")
        for i, x in enumerate(xs):
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(x - 40, r.bottom() + 6, 80, 18), Qt.AlignmentFlag.AlignCenter, self.x_labels[i])
        if 0 <= self.marker < n:
            p.setPen(QPen(QColor(theme.MUTED), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(xs[self.marker], r.top()), QPointF(xs[self.marker], r.bottom()))
        ends = []
        for name, values, colour, dashed in self.series:
            path = QPainterPath()
            pts = [QPointF(x, r.bottom() - r.height() * min(v / self.ymax, 1.0)) for x, v in zip(xs, values)]
            path.moveTo(pts[0])
            for pt in pts[1:]:
                path.lineTo(pt)
            pen = QPen(QColor(colour), 2.4)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setBrush(QColor(colour))
            for pt in pts:
                p.drawEllipse(pt, 3.2, 3.2)
            ends.append([pts[-1].y(), name, colour, values[-1]])
        # Spread end labels so they do not overlap.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 16)
        for y, name, colour, v in ends:
            p.setPen(QColor(colour))
            p.drawText(QRectF(r.right() + 8, y - 8, 116, 16),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{name} {v:.0%}" if self.ymax == 1.0 else name)

    def mousePressEvent(self, e):
        r = self._rect()
        n = len(self.x_labels)
        if n and r.adjusted(-10, 0, 10, 0).contains(e.position()):
            i = round((e.position().x() - r.left()) / r.width() * (n - 1))
            self.clicked.emit(int(max(0, min(n - 1, i))))


class VectorStrip(QWidget):
    """One or more vectors drawn as rows of coloured cells, with a row label each."""

    def __init__(self, parent=None, label_width=120):
        super().__init__(parent)
        self.rows, self.label_width, self.scale = [], label_width, 1.0
        self.setMinimumHeight(40)

    def set_rows(self, rows, scale=None):
        """rows: [(label, vector)]; values are drawn on a diverging scale of +-scale."""
        self.rows = rows
        if scale is None:
            scale = max((np.abs(v).max() for _, v in rows), default=1.0) or 1.0
        self.scale = scale
        self.setMinimumHeight(len(rows) * 26 + 6)
        self.update()

    def sizeHint(self):
        return QSize(600, len(self.rows) * 26 + 6)

    def paintEvent(self, _):
        p = QPainter(self)
        fm = QFontMetrics(self.font())
        w = self.width() - self.label_width - 4
        for i, (name, vec) in enumerate(self.rows):
            y = i * 26 + 3
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, y, self.label_width - 8, 20),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(name, Qt.TextElideMode.ElideRight, self.label_width - 10))
            img = to_image(np.asarray(vec)[np.newaxis] / self.scale, theme.diverging, True)
            rect = QRectF(self.label_width, y, w, 20)
            p.drawImage(rect, img)
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.drawRect(rect)

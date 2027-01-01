"""Colours and the application style sheet."""

from PyQt6.QtGui import QColor

GREEN = "#4F7D32"
YELLOW = "#FFD16A"
AMBER = "#F5B52E"
RED = "#D9361E"

BG = "#F7F6F2"
PANEL = "#FFFFFF"
BORDER = "#E2E0D8"
TEXT = "#23251F"
MUTED = "#6B6E63"
SOFT = "#EFEDE6"

VERDICT_COLOURS = {"supported": GREEN, "not mentioned": AMBER, "contradicted": RED}
VERDICT_TINTS = {"supported": "#E3ECDC", "not mentioned": "#FCEBC4", "contradicted": "#F6D3CC"}
SEGMENT_TINTS = {0: "#DAD7CE", 1: "#DDE8D3", 2: "#FFE7A3"}   # special, evidence, claim
SEGMENT_NAMES = {0: "special", 1: "evidence", 2: "claim"}


def mix(a, b, t):
    """Linear blend of two colours, t in [0, 1]."""
    a, b = QColor(a), QColor(b)
    t = max(0.0, min(1.0, float(t)))
    return QColor(round(a.red() + (b.red() - a.red()) * t),
                  round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t))


def sequential(t):
    """0 -> white, 0.5 -> yellow, 1 -> red-orange: attention weights, probabilities."""
    t = max(0.0, min(1.0, float(t)))
    if t < 0.5:
        return mix("#FFFFFF", YELLOW, t * 2)
    return mix(YELLOW, RED, (t - 0.5) * 2)


def diverging(t):
    """-1 -> red, 0 -> white, +1 -> green: signed vector values."""
    t = max(-1.0, min(1.0, float(t)))
    return mix("#FFFFFF", GREEN, t) if t >= 0 else mix("#FFFFFF", RED, -t)


STYLE = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, #page {{ background: {BG}; }}
#sidebar {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
#title {{ font-size: 22px; font-weight: 600; }}
#subtitle {{ color: {MUTED}; font-size: 13px; }}
#section {{ font-size: 12px; font-weight: 600; color: {MUTED}; letter-spacing: 0.5px; }}
#note {{ background: #FFF8E6; border: 1px solid #F3DFA8; border-radius: 8px; padding: 10px 12px; }}
#muted {{ color: {MUTED}; }}
#appname {{ font-size: 15px; font-weight: 700; }}
QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px;
    selection-background-color: {YELLOW}; selection-color: {TEXT}; font-size: 13px;
}}
QPlainTextEdit:focus, QTextEdit:focus {{ border: 1px solid {GREEN}; }}
QPushButton {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 7px; padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {GREEN}; }}
QPushButton:disabled {{ color: #A9AAA2; }}
QPushButton#primary {{ background: {GREEN}; color: white; border: none; font-weight: 600; padding: 8px 18px; }}
QPushButton#primary:hover {{ background: #446C2A; }}
QPushButton#primary:disabled {{ background: #A7BB99; }}
QPushButton#step {{
    text-align: left; border: none; border-radius: 8px; padding: 9px 10px; background: transparent;
}}
QPushButton#step:hover {{ background: {SOFT}; }}
QPushButton#step:checked {{ background: #E3ECDC; font-weight: 600; }}
QPushButton#step:disabled {{ color: #B2B3AB; }}
QComboBox, QSpinBox {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 8px; min-height: 18px;
}}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: #E3ECDC; selection-color: {TEXT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {GREEN}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::sub-page:horizontal {{ background: {GREEN}; border-radius: 2px; }}
QProgressBar {{ background: {SOFT}; border: none; border-radius: 4px; height: 8px; text-align: center; font-size: 1px; color: transparent; }}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 4px; }}
QScrollArea {{ border: none; background: transparent; }}
QToolTip {{ background: {TEXT}; color: white; border: none; padding: 5px 7px; border-radius: 4px; }}
QListWidget {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; outline: none; }}
QListWidget::item {{ border-radius: 6px; padding: 8px 6px; margin: 1px 0; }}
QListWidget::item:selected {{ background: #F1EFE8; color: {TEXT}; }}
QListWidget::item:hover {{ background: #F6F5F0; }}
"""

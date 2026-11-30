# gui/theme.py
"""Technical Neo-Brutalism Theme for Distributed Processing Benchmark Suite."""

BG_MAIN = "#F7F5F0"        # Warm off-white canvas
BG_CARD = "#FFFFFF"        # Crisp white cards
BORDER = "#111111"         # Thick brutalist black border
TEXT_MAIN = "#111111"
TEXT_MUTED = "#4B5563"

# High-contrast functional accents
ACCENT_YELLOW = "#FFD100"  # Primary / Highlights
ACCENT_GREEN = "#4ADE80"   # Multiprocessing / Start / Success
ACCENT_PURPLE = "#A78BFA"  # Dask Distributed
ACCENT_PINK = "#FF6B9E"    # Stop / Fault Tolerance / Alerts
ACCENT_BLUE = "#60A5FA"    # Info / Metrics

APP_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {BG_MAIN};
    color: {TEXT_MAIN};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-weight: bold;
}}

QLabel {{
    background-color: transparent;
    color: {TEXT_MAIN};
    font-weight: bold;
}}

/* Neo-Brutalist Buttons with Hard Offset Border */
QPushButton {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border-top: 2px solid {BORDER};
    border-left: 2px solid {BORDER};
    border-right: 4px solid {BORDER};
    border-bottom: 4px solid {BORDER};
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: {ACCENT_YELLOW};
}}
QPushButton:pressed {{
    border-right: 2px solid {BORDER};
    border-bottom: 2px solid {BORDER};
}}
QPushButton:disabled {{
    background-color: #E5E7EB;
    color: #9CA3AF;
    border-color: #9CA3AF;
}}

/* Inputs */
QComboBox, QLineEdit {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: bold;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    selection-background-color: {ACCENT_YELLOW};
    selection-color: {TEXT_MAIN};
    border: 2px solid {BORDER};
}}

/* SpinBox with High-Contrast Neo-Brutalist Up/Down Arrows */
QSpinBox {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 6px;
    padding: 6px 28px 6px 10px;
    font-weight: bold;
}}
QSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 24px;
    background-color: {ACCENT_YELLOW};
    border-left: 2px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    border-top-right-radius: 4px;
}}
QSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 24px;
    background-color: {ACCENT_YELLOW};
    border-left: 2px solid {BORDER};
    border-top: 1px solid {BORDER};
    border-bottom-right-radius: 4px;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
    background-color: {ACCENT_GREEN};
}}
QSpinBox::up-button:disabled, QSpinBox::down-button:disabled {{
    background-color: #E5E7EB;
    border-color: #9CA3AF;
}}
QSpinBox::up-arrow {{
    width: 0px;
    height: 0px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-bottom: 6px solid {BORDER};
}}
QSpinBox::down-arrow {{
    width: 0px;
    height: 0px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {BORDER};
}}

/* Tables */
QTableWidget {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    gridline-color: #D1D5DB;
    border-top: 2px solid {BORDER};
    border-left: 2px solid {BORDER};
    border-right: 4px solid {BORDER};
    border-bottom: 4px solid {BORDER};
    border-radius: 8px;
    font-weight: bold;
}}
QHeaderView::section {{
    background-color: {ACCENT_YELLOW};
    color: {TEXT_MAIN};
    padding: 8px;
    border: 1px solid {BORDER};
    font-weight: bold;
}}

/* Progress Bar */
QProgressBar {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 8px;
    text-align: center;
    font-weight: bold;
    font-size: 13px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT_GREEN};
    border-right: 2px solid {BORDER};
    border-radius: 5px;
}}

/* Log Box */
QTextEdit {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border-top: 2px solid {BORDER};
    border-left: 2px solid {BORDER};
    border-right: 4px solid {BORDER};
    border-bottom: 4px solid {BORDER};
    border-radius: 8px;
    font-family: Consolas, monospace;
    font-weight: bold;
    font-size: 12px;
    padding: 10px;
}}
"""


def brutal_card_style(bg_color: str = BG_CARD, header_accent: str | None = None) -> str:
    """Reusable Neo-Brutalist card style with hard shadow border."""
    top_border = f"6px solid {header_accent}" if header_accent else f"2px solid {BORDER}"
    return f"""
        QFrame {{
            background-color: {bg_color};
            border-top: {top_border};
            border-left: 2px solid {BORDER};
            border-right: 4px solid {BORDER};
            border-bottom: 4px solid {BORDER};
            border-radius: 10px;
            padding: 12px;
        }}
    """
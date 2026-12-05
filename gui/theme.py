# gui/theme.py
"""Technical Neo-Brutalism Theme for Distributed Processing Benchmark Suite."""

from pathlib import Path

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


def _ensure_icons() -> tuple[str, str, str]:
    """Generate crisp vector SVG icons for arrows and checkmark."""
    icon_dir = Path(__file__).resolve().parent / "_icons"
    icon_dir.mkdir(exist_ok=True)

    svgs = {
        "arrow_up.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
            '<polygon points="5,2 9,8 1,8" fill="#111111"/>'
            "</svg>"
        ),
        "arrow_down.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
            '<polygon points="1,2 9,2 5,8" fill="#111111"/>'
            "</svg>"
        ),
        "check.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
            '<polyline points="2.5,7.5 5.5,10.5 11.5,3.5" fill="none" stroke="#111111" '
            'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
            "</svg>"
        ),
    }

    paths = {}
    for name, content in svgs.items():
        p = icon_dir / name
        p.write_text(content, encoding="utf-8")
        paths[name] = p.as_posix()

    return paths["arrow_up.svg"], paths["arrow_down.svg"], paths["check.svg"]


ICON_UP, ICON_DOWN, ICON_CHECK = _ensure_icons()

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

/* LineEdit */
QLineEdit {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: bold;
    selection-background-color: {ACCENT_YELLOW};
    selection-color: {TEXT_MAIN};
}}

/* ComboBox with Matching Yellow Drop-Down & Black Triangle */
QComboBox {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 6px;
    padding: 6px 34px 6px 10px;
    font-weight: bold;
    selection-background-color: {ACCENT_YELLOW};
    selection-color: {TEXT_MAIN};
}}
QComboBox::drop-down {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 28px;
    background-color: {ACCENT_YELLOW};
    border-left: 2px solid {BORDER};
    border-top: 2px solid {BORDER};
    border-right: 2px solid {BORDER};
    border-bottom: 2px solid {BORDER};
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}
QComboBox::drop-down:hover {{
    background-color: {ACCENT_GREEN};
}}
QComboBox::drop-down:disabled {{
    background-color: #E5E7EB;
    border-color: #9CA3AF;
}}
QComboBox::down-arrow {{
    image: url("{ICON_DOWN}");
    width: 10px;
    height: 10px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    selection-background-color: {ACCENT_YELLOW};
    selection-color: {TEXT_MAIN};
    border: 2px solid {BORDER};
}}

/* SpinBox with Crisp Up/Down Black Triangles & Readable Selection */
QSpinBox {{
    background-color: {BG_CARD};
    color: {TEXT_MAIN};
    border: 2px solid {BORDER};
    border-radius: 6px;
    padding: 6px 32px 6px 10px;
    font-weight: bold;
    selection-background-color: {ACCENT_YELLOW};
    selection-color: {TEXT_MAIN};
}}
QSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 28px;
    background-color: {ACCENT_YELLOW};
    border-left: 2px solid {BORDER};
    border-top: 2px solid {BORDER};
    border-right: 2px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    border-top-right-radius: 6px;
}}
QSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 28px;
    background-color: {ACCENT_YELLOW};
    border-left: 2px solid {BORDER};
    border-top: 1px solid {BORDER};
    border-right: 2px solid {BORDER};
    border-bottom: 2px solid {BORDER};
    border-bottom-right-radius: 6px;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
    background-color: {ACCENT_GREEN};
}}
QSpinBox::up-button:disabled, QSpinBox::down-button:disabled {{
    background-color: #E5E7EB;
    border-color: #9CA3AF;
}}
QSpinBox::up-arrow {{
    image: url("{ICON_UP}");
    width: 10px;
    height: 10px;
}}
QSpinBox::down-arrow {{
    image: url("{ICON_DOWN}");
    width: 10px;
    height: 10px;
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
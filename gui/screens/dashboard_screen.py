import os
import psutil
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.theme import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    ACCENT_YELLOW,
    BG_CARD,
    TEXT_MAIN,
    TEXT_MUTED,
    brutal_card_style,
)


class StatCard(QFrame):
    """Centered, bold Neo-Brutalist metric card."""

    def __init__(self, title: str, value: str, subtitle: str = "", accent: str = ACCENT_YELLOW):
        super().__init__()
        self.setStyleSheet(brutal_card_style(BG_CARD, header_accent=accent))
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(6)

        title_lbl = QLabel(title.upper())
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 800; border: none; padding: 0;")

        self.value_lbl = QLabel(value)
        self.value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_lbl.setStyleSheet(f"color: {TEXT_MAIN}; font-size: 26px; font-weight: 900; border: none; padding: 0;")

        layout.addWidget(title_lbl)
        layout.addWidget(self.value_lbl)

        if subtitle:
            sub_lbl = QLabel(subtitle)
            sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: bold; border: none; padding: 0;")
            layout.addWidget(sub_lbl)


class DashboardScreen(QWidget):
    """Screen 1: Main Dashboard."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)

        # Header
        header = QLabel("Distributed Processing Benchmark Suite")
        header.setStyleSheet(f"font-size: 26px; font-weight: 900; color: {TEXT_MAIN};")
        sub = QLabel("Compare Sequential, Multi-Core, and Dask Distributed performance on large-scale workloads.")
        sub.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED};")
        layout.addWidget(header)
        layout.addWidget(sub)

        # System Specs Cards (Real Hardware Info)
        physical_cores = psutil.cpu_count(logical=False) or 1
        logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        mem = psutil.virtual_memory()
        total_ram_gb = mem.total / (1024 ** 3)
        avail_ram_gb = mem.available / (1024 ** 3)

        cards_layout = QGridLayout()
        cards_layout.setSpacing(14)
        cards_layout.addWidget(
            StatCard("CPU Cores", f"{logical_cores} Logical", f"{physical_cores} Physical cores", ACCENT_BLUE), 0, 0
        )
        cards_layout.addWidget(
            StatCard("System Memory (RAM)", f"{total_ram_gb:.1f} GB", f"{avail_ram_gb:.1f} GB available", ACCENT_GREEN), 0, 1
        )
        cards_layout.addWidget(
            StatCard("Available Algorithms", "3", "K-Means • Graph • Monte Carlo", ACCENT_YELLOW), 0, 2
        )
        cards_layout.addWidget(
            StatCard("Execution Modes", "3", "Sequential • Multiprocessing • Dask", ACCENT_PURPLE), 0, 3
        )
        layout.addLayout(cards_layout)

        # Info Row: Algorithms & Execution Modes summary
        info_row = QHBoxLayout()
        info_row.setSpacing(14)

        algos_box = self._create_info_box(
            "Supported Algorithms",
            [
                "• Large-Scale K-Means Clustering (10k – 1M points)",
                "• Large-Scale Graph Processing (BFS, Shortest Path, PageRank, Centrality)",
                "• Large-Scale Monte Carlo Simulation (100k – 10M portfolios)",
            ],
        )
        modes_box = self._create_info_box(
            "Execution Modes",
            [
                "• Mode 1: Sequential Processing (Single process baseline)",
                "• Mode 2: Multi-Core Processing (Python multiprocessing)",
                "• Mode 3: Distributed Processing (Dask Distributed LocalCluster)",
            ],
        )
        info_row.addWidget(algos_box)
        info_row.addWidget(modes_box)
        layout.addLayout(info_row)

        # Recent Experiments Table
        recent_lbl = QLabel("Recent Experiments")
        recent_lbl.setStyleSheet(f"font-size: 16px; font-weight: 900; color: {TEXT_MAIN}; margin-top: 6px;")
        layout.addWidget(recent_lbl)

        self.recent_table = QTableWidget(0, 6)
        self.recent_table.setHorizontalHeaderLabels(
            ["Algorithm", "Mode", "Dataset Size", "Workers", "Time (s)", "Speedup"]
        )
        self.recent_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.recent_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.recent_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.recent_table, stretch=1)

    def _create_info_box(self, title: str, items: list[str]) -> QFrame:
        box = QFrame()
        box.setStyleSheet(brutal_card_style(BG_CARD))
        v = QVBoxLayout(box)
        v.setSpacing(6)
        t = QLabel(title.upper())
        t.setStyleSheet(f"font-size: 13px; font-weight: 900; color: {TEXT_MAIN}; border: none; padding: 0;")
        v.addWidget(t)
        for text in items:
            lbl = QLabel(text)
            lbl.setStyleSheet(f"font-size: 12px; font-weight: bold; color: {TEXT_MUTED}; border: none; padding: 0;")
            lbl.setWordWrap(True)
            v.addWidget(lbl)
        return box

    def add_recent_experiment(self, algo: str, mode: str, size: int, workers: int, wall_time: float, speedup: float) -> None:
        """Called by MainWindow whenever an experiment finishes."""
        self.recent_table.insertRow(0)
        values = [algo, mode, f"{size:,}", str(workers), f"{wall_time:.3f}", f"{speedup:.2f}x"]
        for col, val in enumerate(values):
            item = QTableWidgetItem(val)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.recent_table.setItem(0, col, item)
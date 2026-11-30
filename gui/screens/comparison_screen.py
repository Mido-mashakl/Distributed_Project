from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from gui.engine_adapter import ExperimentResult
from gui.theme import ACCENT_GREEN, ACCENT_PURPLE, ACCENT_YELLOW, BG_CARD, BG_MAIN, BORDER, TEXT_MAIN, TEXT_MUTED


class ComparisonScreen(QWidget):
    """Screen 5: Performance Comparison Charts (Neo-Brutalist Matplotlib)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history: list[ExperimentResult] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        # Header + Filter
        top_row = QHBoxLayout()
        title_box = QVBoxLayout()
        header = QLabel("Performance Comparison")
        header.setStyleSheet(f"font-size: 26px; font-weight: 900; color: {TEXT_MAIN};")
        sub = QLabel("Compare Sequential, Multiprocessing, and Dask Distributed metrics across runs.")
        sub.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED};")
        title_box.addWidget(header)
        title_box.addWidget(sub)
        top_row.addLayout(title_box)
        top_row.addStretch()

        self.algo_filter = QComboBox()
        self.algo_filter.addItems(["All Algorithms", "kmeans", "graph", "monte_carlo"])
        self.algo_filter.currentTextChanged.connect(self.refresh_charts)

        self.refresh_btn = QPushButton("↻ Refresh")
        self.refresh_btn.clicked.connect(self.refresh_charts)

        top_row.addWidget(self.algo_filter)
        top_row.addWidget(self.refresh_btn)
        layout.addLayout(top_row)

        # Matplotlib Figure Canvas (Neo-Brutalist Light Theme)
        self.figure = Figure(figsize=(10, 6), facecolor=BG_MAIN)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, stretch=1)

        self.refresh_charts()

    def update_history(self, history: list[ExperimentResult]) -> None:
        self._history = history
        self.refresh_charts()

    def refresh_charts(self) -> None:
        self.figure.clear()
        selected_algo = self.algo_filter.currentText()

        data = [
            r for r in self._history
            if selected_algo == "All Algorithms" or r.config.algorithm == selected_algo
        ]

        if not data:
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(BG_CARD)
            ax.text(
                0.5, 0.5,
                "No experiments recorded yet.\n\n"
                "Run Sequential, Multiprocessing, and Dask experiments\n"
                "to see comparison charts here.",
                color=TEXT_MAIN,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                linespacing=1.6,
            )
            for spine in ax.spines.values():
                spine.set_color(BORDER)
                spine.set_linewidth(2)
            ax.set_xticks([])
            ax.set_yticks([])
            self.figure.tight_layout(pad=1.5)
            self.canvas.draw()
            return

        modes = ["sequential", "multiprocessing", "dask"]
        mode_labels = ["Sequential", "Multiprocessing", "Dask"]
        colors = [ACCENT_YELLOW, ACCENT_GREEN, ACCENT_PURPLE]

        times, speedups, efficiencies, memories = [], [], [], []
        for m in modes:
            runs = [r for r in data if r.config.mode == m]
            if runs:
                latest = runs[-1]
                times.append(latest.wall_time)
                speedups.append(latest.speedup)
                efficiencies.append(latest.efficiency)
                memories.append(latest.memory_mb)
            else:
                times.append(0.0)
                speedups.append(0.0)
                efficiencies.append(0.0)
                memories.append(0.0)

        charts = [
            ("Execution Time (s)", times, "Seconds"),
            ("Speedup (x)", speedups, "Speedup Factor"),
            ("Parallel Efficiency (%)", efficiencies, "Efficiency (%)"),
            ("Memory Consumption (MB)", memories, "RAM (MB)"),
        ]

        for idx, (title, values, ylabel) in enumerate(charts, start=1):
            ax = self.figure.add_subplot(2, 2, idx)
            ax.set_facecolor(BG_CARD)
            bars = ax.bar(mode_labels, values, color=colors, edgecolor=BORDER, linewidth=2, width=0.5)
            ax.set_title(title, color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=8)
            ax.set_ylabel(ylabel, color=TEXT_MAIN, fontsize=9, fontweight="bold")
            ax.tick_params(colors=TEXT_MAIN, labelsize=9)

            # Add 22% headroom so value labels never touch the top border
            max_val = max(values) if values else 0.0
            if max_val > 0:
                ax.set_ylim(0, max_val * 1.22)
            else:
                ax.set_ylim(0, 1.0)

            for spine in ax.spines.values():
                spine.set_color(BORDER)
                spine.set_linewidth(2)

            offset = max_val * 0.03 if max_val > 0 else 0.02
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + offset,
                        f"{val:.2f}",
                        ha="center",
                        va="bottom",
                        color=TEXT_MAIN,
                        fontsize=9,
                        fontweight="bold",
                    )

        self.figure.tight_layout(pad=2.2)
        self.canvas.draw()
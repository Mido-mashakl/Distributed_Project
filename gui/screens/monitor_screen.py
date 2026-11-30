from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from gui.engine_adapter import ExperimentConfig, ExperimentResult
from gui.theme import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_PINK,
    ACCENT_PURPLE,
    ACCENT_YELLOW,
    BG_CARD,
    BORDER,
    TEXT_MAIN,
    TEXT_MUTED,
    brutal_card_style,
)


class MonitorMetricCard(QFrame):
    def __init__(self, title: str, initial: str = "--", accent: str = ACCENT_YELLOW):
        super().__init__()
        self.setStyleSheet(brutal_card_style(BG_CARD, header_accent=accent))
        v = QVBoxLayout(self)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.setSpacing(6)

        t = QLabel(title.upper())
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 800; border: none; padding: 0;")

        self.val = QLabel(initial)
        self.val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.val.setStyleSheet(f"color: {TEXT_MAIN}; font-size: 24px; font-weight: 900; border: none; padding: 0;")

        v.addWidget(t)
        v.addWidget(self.val)

    def set_value(self, text: str) -> None:
        self.val.setText(text)


class MonitorScreen(QWidget):
    """Screen 4: Live Execution Monitoring."""

    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)

        # Header + Stop Button
        top_row = QHBoxLayout()
        title_box = QVBoxLayout()
        header = QLabel("Execution Monitoring")
        header.setStyleSheet(f"font-size: 24px; font-weight: 900; color: {TEXT_MAIN};")
        self.status_lbl = QLabel("Idle — Configure and start an experiment in Screen 3.")
        self.status_lbl.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED};")
        title_box.addWidget(header)
        title_box.addWidget(self.status_lbl)
        top_row.addLayout(title_box)
        top_row.addStretch()

        self.stop_btn = QPushButton("■  Stop Experiment")
        self.stop_btn.setFixedHeight(42)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT_PINK};
                color: {TEXT_MAIN};
                font-size: 13px;
                font-weight: 900;
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 0 20px;
            }}
            QPushButton:disabled {{
                background-color: #E5E7EB;
                color: #9CA3AF;
                border-color: #9CA3AF;
            }}
        """)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        top_row.addWidget(self.stop_btn)
        layout.addLayout(top_row)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(28)
        layout.addWidget(self.progress_bar)

        # Live Metrics Grid
        grid = QGridLayout()
        grid.setSpacing(14)
        self.card_mode = MonitorMetricCard("Execution Mode", "--", ACCENT_PURPLE)
        self.card_workers = MonitorMetricCard("Active Workers", "0", ACCENT_BLUE)
        self.card_done = MonitorMetricCard("Completed Tasks", "0 / 0", ACCENT_GREEN)
        self.card_failed = MonitorMetricCard("Failed Tasks", "0", ACCENT_PINK)
        self.card_cpu = MonitorMetricCard("CPU Usage", "0.0%", ACCENT_YELLOW)
        self.card_ram = MonitorMetricCard("RAM Usage", "0.0%", ACCENT_BLUE)
        self.card_time = MonitorMetricCard("Execution Time", "0.00 s", ACCENT_GREEN)

        grid.addWidget(self.card_mode, 0, 0)
        grid.addWidget(self.card_workers, 0, 1)
        grid.addWidget(self.card_done, 0, 2)
        grid.addWidget(self.card_failed, 0, 3)
        grid.addWidget(self.card_cpu, 1, 0)
        grid.addWidget(self.card_ram, 1, 1)
        grid.addWidget(self.card_time, 1, 2, 1, 2)
        layout.addLayout(grid)

        # Fault Tolerance & Execution Log
        log_lbl = QLabel("Live Execution & Fault Tolerance Events")
        log_lbl.setStyleSheet(f"font-size: 15px; font-weight: 900; color: {TEXT_MAIN};")
        layout.addWidget(log_lbl)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box, stretch=1)

    def reset_for_run(self, config: ExperimentConfig) -> None:
        self.progress_bar.setValue(0)
        self.card_mode.set_value(config.mode.upper())
        self.card_workers.set_value(str(config.workers))
        self.card_done.set_value("0 / ?")
        self.card_failed.set_value("0")
        self.card_time.set_value("0.00 s")
        self.status_lbl.setText(f"Running {config.algorithm} ({config.mode}) with {config.workers} worker(s)...")
        self.stop_btn.setEnabled(True)
        self.log_box.clear()
        self.log_box.append(
            f"[START] Algorithm={config.algorithm} | Mode={config.mode} | Size={config.dataset_size:,} | Chunk={config.chunk_size:,}"
        )

    def update_progress(self, data: dict) -> None:
        self.progress_bar.setValue(int(data.get("progress", 0)))
        self.card_workers.set_value(str(data.get("active_workers", 0)))
        self.card_done.set_value(f"{data.get('tasks_done', 0)} / {data.get('tasks_total', 0)}")
        self.card_failed.set_value(str(data.get("tasks_failed", 0)))
        self.card_cpu.set_value(f"{data.get('cpu_percent', 0.0):.1f}%")
        self.card_ram.set_value(f"{data.get('ram_percent', 0.0):.1f}%")
        self.card_time.set_value(f"{data.get('elapsed', 0.0):.2f} s")

    def log_worker_event(self, event: dict) -> None:
        ev_type = event.get("type", "event").upper()
        worker = event.get("worker", "unknown")
        t = event.get("time", 0.0)
        active = event.get("active_workers", "?")
        self.log_box.append(f"[{t:.2f}s] ⚠ {ev_type}: {worker} | Active workers: {active} (Rescheduling tasks...)")

    def on_finished(self, result: ExperimentResult) -> None:
        self.stop_btn.setEnabled(False)
        status = result.metrics.get("status", "completed")
        self.status_lbl.setText(f"Finished ({status}) in {result.wall_time:.3f}s — Speedup: {result.speedup:.2f}x")
        self.log_box.append(
            f"[DONE] Status={status} | Wall Time={result.wall_time:.3f}s | Speedup={result.speedup:.2f}x | Efficiency={result.efficiency:.1f}%"
        )

    def on_error(self, message: str) -> None:
        self.stop_btn.setEnabled(False)
        self.status_lbl.setText("Error occurred during execution.")
        self.log_box.append(f"[ERROR] {message}")
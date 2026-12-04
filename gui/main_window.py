from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.engine_adapter import EngineAdapter, ExperimentConfig, ExperimentResult
from gui.screens.algorithm_screen import AlgorithmScreen
from gui.screens.comparison_screen import ComparisonScreen
from gui.screens.config_screen import ConfigScreen
from gui.screens.dashboard_screen import DashboardScreen
from gui.screens.history_screen import HistoryScreen
from gui.screens.monitor_screen import MonitorScreen
from gui.theme import ACCENT_YELLOW, APP_STYLESHEET, BG_CARD, BORDER
from gui.worker_thread import ExperimentWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DIST-BENCH | Distributed Processing Suite")
        self.resize(1240, 780)
        self.setStyleSheet(APP_STYLESHEET)

        self.adapter = EngineAdapter(use_mock=False)  # Set to True for testing without actual engines
        self.history: list[ExperimentResult] = []
        self.worker: ExperimentWorker | None = None

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left Sidebar Container (Neo-Brutalist Panel)
        sidebar_container = QFrame()
        sidebar_container.setFixedWidth(250)
        sidebar_container.setStyleSheet(f"""
            QFrame {{
                background-color: {BG_CARD};
                border-right: 3px solid {BORDER};
            }}
        """)
        side_layout = QVBoxLayout(sidebar_container)
        side_layout.setContentsMargins(14, 18, 14, 18)
        side_layout.setSpacing(14)

        # App Identity Badge
        brand_box = QFrame()
        brand_box.setStyleSheet(f"""
            QFrame {{
                background-color: {ACCENT_YELLOW};
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 10px;
            }}
        """)
        brand_v = QVBoxLayout(brand_box)
        brand_v.setSpacing(2)
        brand_title = QLabel("DIST-BENCH")
        brand_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_title.setStyleSheet("font-size: 18px; font-weight: 900; border: none;")
        brand_sub = QLabel("Seq • Multi-Core • Dask")
        brand_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_sub.setStyleSheet("font-size: 11px; font-weight: bold; border: none;")
        brand_v.addWidget(brand_title)
        brand_v.addWidget(brand_sub)
        side_layout.addWidget(brand_box)

        # Sidebar navigation list
        self.sidebar = QListWidget()
        self.sidebar.setStyleSheet(f"""
            QListWidget {{
                background-color: transparent;
                border: none;
                font-size: 13px;
                font-weight: bold;
                outline: none;
            }}
            QListWidget::item {{
                padding: 12px 14px;
                margin-bottom: 6px;
                border: 2px solid transparent;
                border-radius: 8px;
                color: {BORDER};
            }}
            QListWidget::item:hover {{
                background-color: #F3F4F6;
                border: 2px solid {BORDER};
            }}
            QListWidget::item:selected {{
                background-color: {ACCENT_YELLOW};
                color: {BORDER};
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
            }}
        """)
        side_layout.addWidget(self.sidebar, stretch=1)

        self.stack = QStackedWidget()

        # All 6 Screens
        self.dashboard_screen = DashboardScreen()
        self.algorithm_screen = AlgorithmScreen()
        self.config_screen = ConfigScreen()
        self.monitor_screen = MonitorScreen()
        self.comparison_screen = ComparisonScreen()
        self.history_screen = HistoryScreen()

        self.algorithm_screen.algorithm_selected.connect(self._on_algorithm_selected)
        self.config_screen.start_requested.connect(self._start_experiment)
        self.monitor_screen.stop_requested.connect(self._stop_experiment)

        screens = [
            ("01  Main Dashboard", self.dashboard_screen),
            ("02  Algorithm Select", self.algorithm_screen),
            ("03  Experiment Config", self.config_screen),
            ("04  Execution Monitor", self.monitor_screen),
            ("05  Performance Charts", self.comparison_screen),
            ("06  History & Reports", self.history_screen),
        ]

        for name, widget in screens:
            self.sidebar.addItem(name)
            self.stack.addWidget(widget)

        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)

        main_layout.addWidget(sidebar_container)
        main_layout.addWidget(self.stack, stretch=1)

    def _on_algorithm_selected(self, algo_key: str) -> None:
        self.config_screen.set_algorithm(algo_key)
        self.sidebar.setCurrentRow(2)

    def _start_experiment(self, config: ExperimentConfig) -> None:
        if self.worker and self.worker.isRunning():
            return

        self.monitor_screen.reset_for_run(config)
        self.sidebar.setCurrentRow(3)

        self.worker = ExperimentWorker(self.adapter, config, self)
        self.worker.progress_updated.connect(self.monitor_screen.update_progress)
        self.worker.worker_event.connect(self.monitor_screen.log_worker_event)
        self.worker.finished_result.connect(self._on_experiment_finished)
        self.worker.error_occurred.connect(self.monitor_screen.on_error)
        self.worker.start()

    def _stop_experiment(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.stop()

    def _on_experiment_finished(self, result: ExperimentResult) -> None:
        self.history.append(result)
        self.monitor_screen.on_finished(result)
        self.dashboard_screen.add_recent_experiment(
            algo=result.config.algorithm,
            mode=result.config.mode,
            size=result.config.dataset_size,
            workers=result.config.workers,
            wall_time=result.wall_time,
            speedup=result.speedup,
        )
        self.comparison_screen.update_history(self.history)
        self.history_screen.add_result(result)
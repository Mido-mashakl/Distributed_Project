import os
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.engine_adapter import ExperimentConfig
from gui.theme import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    ACCENT_YELLOW,
    BG_CARD,
    BORDER,
    ICON_CHECK,
    TEXT_MAIN,
)


class ConfigScreen(QWidget):
    """Screen 3: Experiment Configuration (CSV upload for K-Means, Synthetic for Monte Carlo)."""

    start_requested = Signal(object)  # Emits ExperimentConfig

    def __init__(self, parent=None):
        super().__init__(parent)
        self._algo_key = "kmeans"
        self._build_ui()
        self.set_algorithm("kmeans")

    def _create_spinbox(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return spin

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        header = QLabel("Experiment Configuration")
        header.setStyleSheet(f"font-size: 26px; font-weight: 900; color: {TEXT_MAIN};")
        self.algo_badge = QLabel("Selected Algorithm: K-Means Clustering")
        self.algo_badge.setStyleSheet(f"""
            background-color: {ACCENT_YELLOW};
            color: {TEXT_MAIN};
            border: 2px solid {BORDER};
            border-radius: 6px;
            padding: 5px 12px;
            font-size: 13px;
            font-weight: 900;
        """)
        self.algo_badge.setFixedWidth(340)

        layout.addWidget(header)
        layout.addWidget(self.algo_badge)

        # Two-column layout: Left (Execution), Right (Data & Algorithm Params)
        columns = QHBoxLayout()
        columns.setSpacing(18)

        left_card = self._create_card("General & Execution Settings", ACCENT_BLUE)
        left_form = QFormLayout()
        left_form.setSpacing(12)

        # Execution Mode
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["sequential", "multiprocessing", "dask"])
        self.mode_combo.setCurrentText("dask")
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        left_form.addRow("Execution Mode:", self.mode_combo)

        # Workers
        self.workers_spin = self._create_spinbox(1, max(2, os.cpu_count() or 8), 4)
        left_form.addRow("Number of Workers:", self.workers_spin)

        # Chunk Size
        self.chunk_combo = QComboBox()
        self.chunk_combo.setEditable(True)
        self.chunk_combo.addItems(["1000", "5000", "10000", "50000"])
        self.chunk_combo.setCurrentText("10000")
        left_form.addRow("Chunk Size:", self.chunk_combo)

        # Scheduling
        self.sched_combo = QComboBox()
        self.sched_combo.addItems(["dynamic", "static"])
        left_form.addRow("Task Scheduling:", self.sched_combo)

        # Repetitions & Seed
        self.reps_spin = self._create_spinbox(1, 20, 1)
        left_form.addRow("Repetitions:", self.reps_spin)

        self.seed_spin = self._create_spinbox(0, 999_999, 42)
        left_form.addRow("Random Seed:", self.seed_spin)

        # Fault Tolerance Simulation (Neo-Brutalist Checkbox with Crisp Checkmark)
        self.failure_chk = QCheckBox("Simulate worker failure mid-run (Dask only)")
        self.failure_chk.setStyleSheet(f"""
            QCheckBox {{
                background-color: transparent;
                color: #B91C1C;
                font-size: 12px;
                font-weight: 900;
                spacing: 10px;
            }}
            QCheckBox::indicator {{
                width: 20px;
                height: 20px;
                border: 2px solid {BORDER};
                border-radius: 4px;
                background-color: {BG_CARD};
            }}
            QCheckBox::indicator:hover {{
                background-color: {ACCENT_YELLOW};
            }}
            QCheckBox::indicator:checked {{
                background-color: {ACCENT_YELLOW};
                border: 2px solid {BORDER};
                image: url("{ICON_CHECK}");
            }}
            QCheckBox:disabled {{
                color: #9CA3AF;
            }}
            QCheckBox::indicator:disabled {{
                border: 2px solid #9CA3AF;
                background-color: #E5E7EB;
            }}
        """)
        left_form.addRow("Fault Tolerance:", self.failure_chk)

        left_card.layout().addLayout(left_form)
        left_card.layout().addStretch()
        columns.addWidget(left_card, stretch=1)

        # Right Card: Data & Algorithm Params
        right_card = self._create_card("Dataset & Algorithm Parameters", ACCENT_PURPLE)
        right_form = QFormLayout()
        right_form.setSpacing(12)

        # Dataset Source (K-Means only)
        self.source_label = QLabel("Dataset Source:")
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Generate Synthetic Dataset", "Upload CSV File"])
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        right_form.addRow(self.source_label, self.source_combo)

        # Upload CSV row (K-Means only)
        self.file_label = QLabel("CSV File Path:")
        self.file_container = QWidget()
        self.file_container.setStyleSheet("background-color: transparent;")
        file_row = QHBoxLayout(self.file_container)
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.setSpacing(8)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("No CSV file selected...")
        self.file_edit.setReadOnly(True)
        self.file_edit.setEnabled(False)
        self.browse_btn = QPushButton("Upload CSV")
        self.browse_btn.setEnabled(False)
        self.browse_btn.clicked.connect(self._browse_csv)
        file_row.addWidget(self.file_edit, stretch=1)
        file_row.addWidget(self.browse_btn)
        right_form.addRow(self.file_label, self.file_container)

        # Dataset Size / Simulations Count
        self.size_label = QLabel("Dataset Size (Points):")
        self.size_combo = QComboBox()
        self.size_combo.setEditable(True)
        self.size_combo.addItems(["10000", "100000", "1000000"])
        right_form.addRow(self.size_label, self.size_combo)

        right_card.layout().addLayout(right_form)

        sub_lbl = QLabel("ALGORITHM-SPECIFIC PARAMETERS")
        sub_lbl.setStyleSheet(f"font-size: 12px; font-weight: 900; color: {TEXT_MAIN}; margin-top: 8px; border: none;")
        right_card.layout().addWidget(sub_lbl)

        # Algorithm-specific stacked parameters (0 = K-Means, 1 = Monte Carlo)
        self.params_stack = QStackedWidget()
        self.params_stack.setStyleSheet("background-color: transparent;")
        self.params_stack.addWidget(self._build_kmeans_params())      # index 0
        self.params_stack.addWidget(self._build_montecarlo_params())  # index 1
        right_card.layout().addWidget(self.params_stack)
        right_card.layout().addStretch()

        columns.addWidget(right_card, stretch=1)
        layout.addLayout(columns, stretch=1)

        # Start Button
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.start_btn = QPushButton("▶  Start Experiment")
        self.start_btn.setFixedHeight(48)
        self.start_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT_GREEN};
                color: {TEXT_MAIN};
                font-size: 15px;
                font-weight: 900;
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 0 28px;
            }}
            QPushButton:hover {{ background-color: {ACCENT_YELLOW}; }}
        """)
        self.start_btn.clicked.connect(self._emit_start)
        btn_row.addWidget(self.start_btn)
        layout.addLayout(btn_row)

    def _create_card(self, title: str, accent: str) -> QFrame:
        card = QFrame()
        card.setObjectName("configCard")
        card.setStyleSheet(f"""
            QFrame#configCard {{
                background-color: {BG_CARD};
                border-top: 6px solid {accent};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 10px;
                padding: 16px;
            }}
        """)
        v = QVBoxLayout(card)
        v.setSpacing(14)
        lbl = QLabel(title.upper())
        lbl.setStyleSheet(f"font-size: 14px; font-weight: 900; color: {TEXT_MAIN}; border: none;")
        v.addWidget(lbl)
        return card

    def _build_kmeans_params(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background-color: transparent;")
        f = QFormLayout(w)
        f.setContentsMargins(0, 4, 0, 0)
        f.setSpacing(12)
        self.k_spin = self._create_spinbox(2, 100, 5)
        self.dims_spin = self._create_spinbox(2, 50, 2)
        self.max_iter_spin = self._create_spinbox(10, 500, 100)
        f.addRow("Clusters (K):", self.k_spin)
        f.addRow("Dimensions:", self.dims_spin)
        f.addRow("Max Iterations:", self.max_iter_spin)
        return w

    def _build_montecarlo_params(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background-color: transparent;")
        f = QFormLayout(w)
        f.setContentsMargins(0, 4, 0, 0)
        f.setSpacing(12)
        self.mc_capital_spin = self._create_spinbox(1_000, 100_000_000, 100_000)
        self.mc_capital_spin.setSingleStep(10_000)
        self.mc_years_spin = self._create_spinbox(1, 50, 1)
        self.mc_assets_spin = self._create_spinbox(3, 50, 3)
        self.mc_var_combo = QComboBox()
        self.mc_var_combo.addItems(["95%", "99%"])
        f.addRow("Initial Capital ($):", self.mc_capital_spin)
        f.addRow("Investment Horizon (Years):", self.mc_years_spin)
        f.addRow("Portfolio Assets (≥ 3):", self.mc_assets_spin)
        f.addRow("VaR Confidence:", self.mc_var_combo)
        return w

    def set_algorithm(self, algo_key: str) -> None:
        self._algo_key = algo_key
        is_kmeans = algo_key != "monte_carlo"

        # Show CSV upload controls ONLY for K-Means
        self.source_label.setVisible(is_kmeans)
        self.source_combo.setVisible(is_kmeans)
        self.file_label.setVisible(is_kmeans)
        self.file_container.setVisible(is_kmeans)

        if not is_kmeans:
            self.algo_badge.setText("Selected Algorithm: Monte Carlo Simulation")
            self.size_label.setText("Simulations Count:")
            self.params_stack.setCurrentIndex(1)
            self.size_combo.clear()
            self.size_combo.addItems(["100000", "1000000", "10000000"])
            self.size_combo.setEnabled(True)
        else:
            self._algo_key = "kmeans"
            self.algo_badge.setText("Selected Algorithm: K-Means Clustering")
            self.size_label.setText("Dataset Size (Points):")
            self.params_stack.setCurrentIndex(0)
            self.size_combo.clear()
            self.size_combo.addItems(["10000", "100000", "1000000"])
            self._on_source_changed(self.source_combo.currentIndex())

    def _on_source_changed(self, index: int) -> None:
        is_upload = (self._algo_key == "kmeans") and (index == 1)
        self.file_edit.setEnabled(is_upload)
        self.browse_btn.setEnabled(is_upload)
        self.size_combo.setEnabled(not is_upload)
        self.dims_spin.setEnabled(not is_upload)

    def _browse_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Dataset CSV", "", "CSV Files (*.csv *.csv.gz);;All Files (*)"
        )
        if path:
            self.file_edit.setText(path)

    def _on_mode_changed(self, mode: str) -> None:
        is_seq = mode == "sequential"
        self.workers_spin.setEnabled(not is_seq)
        self.sched_combo.setEnabled(not is_seq)
        self.failure_chk.setEnabled(mode == "dask")
        if mode != "dask":
            self.failure_chk.setChecked(False)

    def _emit_start(self) -> None:
        try:
            dataset_size = int(self.size_combo.currentText().replace(",", "").strip())
        except ValueError:
            dataset_size = 10_000
        try:
            chunk_size = int(self.chunk_combo.currentText().replace(",", "").strip())
        except ValueError:
            chunk_size = 10_000

        params: dict = {}
        if self._algo_key == "kmeans":
            if self.source_combo.currentIndex() == 1:
                csv_path = self.file_edit.text().strip()
                if not csv_path or not os.path.isfile(csv_path):
                    QMessageBox.warning(
                        self,
                        "CSV File Required",
                        "Please click 'Upload CSV' to select a valid dataset file before starting.",
                    )
                    return
                params["dataset_path"] = csv_path

            params.update({
                "k": self.k_spin.value(),
                "dims": self.dims_spin.value(),
                "max_iter": self.max_iter_spin.value(),
            })
        elif self._algo_key == "monte_carlo":
            conf = 0.99 if self.mc_var_combo.currentText() == "99%" else 0.95
            params.update({
                "initial_capital": float(self.mc_capital_spin.value()),
                "years": float(self.mc_years_spin.value()),
                "n_assets": self.mc_assets_spin.value(),
                "confidence_level": conf,
            })

        config = ExperimentConfig(
            algorithm=self._algo_key,
            mode=self.mode_combo.currentText(),
            dataset_size=dataset_size,
            chunk_size=chunk_size,
            workers=1 if self.mode_combo.currentText() == "sequential" else self.workers_spin.value(),
            scheduling=self.sched_combo.currentText(),
            repetitions=self.reps_spin.value(),
            seed=self.seed_spin.value(),
            params=params,
            simulate_failure=self.failure_chk.isChecked(),
        )
        self.start_requested.emit(config)
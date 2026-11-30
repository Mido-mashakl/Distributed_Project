import csv
from datetime import datetime
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from gui.engine_adapter import ExperimentResult
from gui.theme import ACCENT_GREEN, ACCENT_PURPLE, ACCENT_YELLOW, BORDER, TEXT_MAIN, TEXT_MUTED


class HistoryScreen(QWidget):
    """Screen 6: Experiment History, CSV Export, and PDF Report Generation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history: list[ExperimentResult] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        # Header + Export Buttons
        top_row = QHBoxLayout()
        title_box = QVBoxLayout()
        header = QLabel("Experiment History & Reports")
        header.setStyleSheet(f"font-size: 26px; font-weight: 900; color: {TEXT_MAIN};")
        sub = QLabel("Inspect completed runs, export raw data to CSV, or generate a PDF performance report.")
        sub.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED};")
        title_box.addWidget(header)
        title_box.addWidget(sub)
        top_row.addLayout(title_box)
        top_row.addStretch()

        csv_btn = QPushButton("⬇ Export CSV")
        csv_btn.setFixedHeight(40)
        csv_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT_GREEN};
                color: {TEXT_MAIN};
                font-weight: 900;
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 0 18px;
            }}
            QPushButton:hover {{ background-color: {ACCENT_YELLOW}; }}
        """)
        csv_btn.clicked.connect(self._export_csv)

        pdf_btn = QPushButton("📄 Generate PDF Report")
        pdf_btn.setFixedHeight(40)
        pdf_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT_PURPLE};
                color: {TEXT_MAIN};
                font-weight: 900;
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 0 18px;
            }}
            QPushButton:hover {{ background-color: {ACCENT_YELLOW}; }}
        """)
        pdf_btn.clicked.connect(self._export_pdf)

        top_row.addWidget(csv_btn)
        top_row.addWidget(pdf_btn)
        layout.addLayout(top_row)

        # History Table (inherits Neo-Brutalist style from theme.py)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "#", "Algorithm", "Mode", "Dataset Size", "Chunk Size",
            "Workers", "Time (s)", "Speedup", "Efficiency (%)"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table, stretch=1)

    def add_result(self, result: ExperimentResult) -> None:
        self._history.append(result)
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [
            str(row + 1),
            result.config.algorithm,
            result.config.mode,
            f"{result.config.dataset_size:,}",
            f"{result.config.chunk_size:,}",
            str(result.config.workers),
            f"{result.wall_time:.3f}",
            f"{result.speedup:.2f}x",
            f"{result.efficiency:.1f}%",
        ]
        for col, val in enumerate(values):
            item = QTableWidgetItem(val)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, col, item)

    def _export_csv(self) -> None:
        if not self._history:
            QMessageBox.information(self, "No Data", "Run at least one experiment before exporting CSV.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "experiment_history.csv", "CSV Files (*.csv)")
        if not path:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "algorithm", "mode", "dataset_size", "chunk_size", "workers",
                "scheduling", "seed", "wall_time_s", "speedup", "efficiency_pct",
                "memory_mb", "tasks_done", "tasks_failed"
            ])
            for r in self._history:
                writer.writerow([
                    r.config.algorithm, r.config.mode, r.config.dataset_size, r.config.chunk_size,
                    r.config.workers, r.config.scheduling, r.config.seed,
                    r.wall_time, r.speedup, r.efficiency, r.memory_mb, r.tasks_done, r.tasks_failed
                ])

        QMessageBox.information(self, "Exported", f"CSV saved successfully to:\n{path}")

    def _export_pdf(self) -> None:
        if not self._history:
            QMessageBox.information(self, "No Data", "Run at least one experiment before generating a PDF report.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save PDF Report", "performance_report.pdf", "PDF Files (*.pdf)")
        if not path:
            return

        doc = SimpleDocTemplate(path, pagesize=letter)
        styles = getSampleStyleSheet()
        elements = [
            Paragraph("Distributed Processing Benchmark — Performance Report", styles["Title"]),
            Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
            Spacer(1, 16),
        ]

        table_data = [["Algo", "Mode", "Size", "Chunk", "Workers", "Time (s)", "Speedup", "Eff (%)"]]
        for r in self._history:
            table_data.append([
                r.config.algorithm, r.config.mode, f"{r.config.dataset_size:,}",
                f"{r.config.chunk_size:,}", str(r.config.workers),
                f"{r.wall_time:.3f}", f"{r.speedup:.2f}x", f"{r.efficiency:.1f}%"
            ])

        tbl = Table(table_data)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111111")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey]),
        ]))
        elements.append(tbl)
        doc.build(elements)

        QMessageBox.information(self, "Report Generated", f"PDF report saved successfully to:\n{path}")
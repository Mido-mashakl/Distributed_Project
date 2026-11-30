from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.theme import (
    ACCENT_GREEN,
    ACCENT_YELLOW,
    BG_CARD,
    BORDER,
    TEXT_MAIN,
    TEXT_MUTED,
    brutal_card_style,
)


ALGORITHMS = {
    "kmeans": {
        "title": "Large-Scale K-Means Clustering",
        "tag": "Unsupervised ML • Iterative",
        "short": "Partition large numerical datasets into K clusters using manual distance & centroid updates.",
        "details": (
            "• Operations: Initialize K centers, assign points in parallel chunks, aggregate partial sums & counts, "
            "and repeat until convergence.\n"
            "• Recommended Dataset Sizes: 10,000 | 100,000 | 1,000,000 points.\n"
            "• Validation: Manual implementation validated against scikit-learn inertia."
        ),
    },
    "graph": {
        "title": "Large-Scale Graph Processing",
        "tag": "Network Analysis • Dependencies",
        "short": "Analyze large social, transport, or communication networks across multiple graph algorithms.",
        "details": (
            "• Operations: Breadth-First Search (BFS), Shortest-Path computation, PageRank, and Degree Centrality.\n"
            "• Experiments: Compare execution time across varying node counts, edge densities, and communication overhead.\n"
            "• Challenge: Investigates parallelizing algorithms with inter-node dependencies."
        ),
    },
    "monte_carlo": {
        "title": "Large-Scale Monte Carlo Simulation",
        "tag": "Financial Risk • Embarrassingly Parallel",
        "short": "Execute millions of independent financial market scenarios to estimate portfolio risk.",
        "details": (
            "• Operations: Generate random market scenarios, simulate portfolio values, compute Average Return, "
            "Loss Probability, Value at Risk (VaR), and Worst-Case outcomes.\n"
            "• Recommended Runs: 100,000 | 1,000,000 | 10,000,000 simulations.\n"
            "• Seeding Rule: Independent deterministic seed per chunk."
        ),
    },
}


class AlgorithmScreen(QWidget):
    """Screen 2: Algorithm Selection."""

    algorithm_selected = Signal(str)  # Emits "kmeans" | "graph" | "monte_carlo"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selected_key = "kmeans"
        self._cards: dict[str, QPushButton] = {}
        self._build_ui()
        self._select_algorithm("kmeans")

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)

        header = QLabel("Select Computational Algorithm")
        header.setStyleSheet(f"font-size: 26px; font-weight: 900; color: {TEXT_MAIN};")
        sub = QLabel("Choose one of the three benchmark problems to inspect its details and configure an experiment.")
        sub.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED};")
        layout.addWidget(header)
        layout.addWidget(sub)

        # 3 Selectable Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(16)

        for key, info in ALGORITHMS.items():
            btn = QPushButton(f"{info['title']}\n\n{info['tag']}")
            btn.setCheckable(True)
            btn.setMinimumHeight(130)
            btn.clicked.connect(lambda checked, k=key: self._select_algorithm(k))
            self._cards[key] = btn
            cards_row.addWidget(btn)

        layout.addLayout(cards_row)

        # Description Panel
        desc_frame = QFrame()
        desc_frame.setStyleSheet(brutal_card_style(BG_CARD, header_accent=ACCENT_YELLOW))
        desc_layout = QVBoxLayout(desc_frame)
        desc_layout.setContentsMargins(18, 18, 18, 18)
        desc_layout.setSpacing(12)

        self.desc_title = QLabel()
        self.desc_title.setStyleSheet(f"font-size: 20px; font-weight: 900; color: {TEXT_MAIN}; border: none; padding: 0;")

        self.desc_short = QLabel()
        self.desc_short.setWordWrap(True)
        self.desc_short.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {TEXT_MAIN}; border: none; padding: 0;")

        self.desc_details = QLabel()
        self.desc_details.setWordWrap(True)
        self.desc_details.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {TEXT_MUTED}; border: none; padding: 0;")

        desc_layout.addWidget(self.desc_title)
        desc_layout.addWidget(self.desc_short)
        desc_layout.addWidget(self.desc_details)
        desc_layout.addStretch()
        layout.addWidget(desc_frame, stretch=1)

        # Proceed Button
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        proceed_btn = QPushButton("Configure This Algorithm  →")
        proceed_btn.setFixedHeight(46)
        proceed_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT_GREEN};
                color: {TEXT_MAIN};
                font-size: 14px;
                font-weight: 900;
                border-top: 2px solid {BORDER};
                border-left: 2px solid {BORDER};
                border-right: 4px solid {BORDER};
                border-bottom: 4px solid {BORDER};
                border-radius: 8px;
                padding: 0 24px;
            }}
            QPushButton:hover {{ background-color: {ACCENT_YELLOW}; }}
        """)
        proceed_btn.clicked.connect(lambda: self.algorithm_selected.emit(self._selected_key))
        btn_row.addWidget(proceed_btn)
        layout.addLayout(btn_row)

    def _select_algorithm(self, key: str) -> None:
        self._selected_key = key
        for k, btn in self._cards.items():
            is_active = k == key
            btn.setChecked(is_active)
            bg = ACCENT_YELLOW if is_active else BG_CARD
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {bg};
                    color: {TEXT_MAIN};
                    border-top: 2px solid {BORDER};
                    border-left: 2px solid {BORDER};
                    border-right: 4px solid {BORDER};
                    border-bottom: 4px solid {BORDER};
                    border-radius: 10px;
                    font-size: 14px;
                    font-weight: 900;
                    padding: 14px;
                    text-align: center;
                }}
                QPushButton:hover {{
                    background-color: {ACCENT_YELLOW};
                }}
            """)

        info = ALGORITHMS[key]
        self.desc_title.setText(info["title"])
        self.desc_short.setText(info["short"])
        self.desc_details.setText(info["details"])
from PySide6.QtCore import QThread, Signal

from gui.engine_adapter import EngineAdapter, ExperimentConfig, ExperimentResult


class ExperimentWorker(QThread):
    """Runs experiments off the GUI thread to keep the UI responsive."""

    progress_updated = Signal(dict)
    worker_event = Signal(dict)
    finished_result = Signal(object)   # ExperimentResult
    error_occurred = Signal(str)

    def __init__(self, adapter: EngineAdapter, config: ExperimentConfig, parent=None):
        super().__init__(parent)
        self.adapter = adapter
        self.config = config

    def run(self) -> None:
        try:
            result: ExperimentResult = self.adapter.run_experiment(
                config=self.config,
                on_progress=self.progress_updated.emit,
                on_event=self.worker_event.emit,
            )
            self.finished_result.emit(result)
        except Exception as exc:
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")

    def stop(self) -> None:
        self.adapter.request_cancel()
"""Off-UI-thread QThread workers for score inspection and conversion."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..config import AppConfig
from ..models import JobOptions
from ..omr import OMRCancelledError
from ..pipeline import convert_input, convert_musicxml, inspect_musicxml


class InspectWorker(QThread):
    """Inspect a MusicXML file without blocking the Qt event loop."""

    inspected = Signal(object)  # ParsedScore
    failed = Signal(str)

    def __init__(self, input_path: Path, expand_repeats: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.input_path = Path(input_path)
        self.expand_repeats = expand_repeats

    def run(self) -> None:
        try:
            parsed = inspect_musicxml(self.input_path, expand_repeats=self.expand_repeats)
            self.inspected.emit(parsed)
        except Exception as exc:
            self.failed.emit(str(exc))


class ConversionWorker(QThread):
    """Run OMR + symbolic conversion (or MusicXML re-export) off the UI thread."""

    log_line = Signal(str)
    completed = Signal(object)  # RunSummary
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        input_path: Path,
        options: JobOptions,
        config: AppConfig,
        reexport_only: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.input_path = Path(input_path)
        self.options = options
        self.config = config
        self.reexport_only = reexport_only
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the running conversion."""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self.reexport_only:
                self.log_line.emit(f"Re-exporting MIDI from MusicXML: {self.input_path}")
                summary = convert_musicxml(
                    input_path=self.input_path,
                    options=self.options,
                    engine_label="musicxml-reexport",
                    input_mode="musicxml",
                )
            else:
                summary = convert_input(
                    input_path=self.input_path,
                    options=self.options,
                    config=self.config,
                    log_callback=self.log_line.emit,
                    cancel_event=self._cancel_event,
                )
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.completed.emit(summary)
        except OMRCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))

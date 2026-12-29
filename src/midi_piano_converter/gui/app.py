"""Main PySide6 desktop application window for midi-piano-converter."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, default_config_path, load_config
from ..models import JobOptions, ParsedScore, RunSummary
from ..musescore import launch_musescore
from ..omr import MUSICXML_EXTS
from .settings_dialog import SettingsDialog
from .staff_mapper import StaffMapperWidget
from .workers import ConversionWorker, InspectWorker

_INPUT_FILTER = (
    "Sheet Music (*.musicxml *.xml *.mxl *.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;"
    "MusicXML (*.musicxml *.xml *.mxl);;"
    "PDF (*.pdf);;"
    "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;"
    "All Files (*)"
)


class MainWindow(QMainWindow):
    """Lightweight Qt 6 desktop UI wired to the local CLI/symbolic/OMR backend."""

    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("MIDI Piano Converter")
        self.resize(900, 760)
        self.setAcceptDrops(True)

        self._config_path = config_path if config_path is not None else default_config_path()
        self.config: AppConfig = load_config(self._config_path)
        self.active_musicxml_path: Path | None = None
        self.last_summary: RunSummary | None = None
        self._worker: ConversionWorker | None = None
        self._inspect_worker: InspectWorker | None = None
        self._last_inspected_path: Path | None = None
        self._busy = False
        self._job_start_time = 0.0
        self._job_label = "Converting score..."
        self._cancelling = False
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._update_elapsed_status)

        self._build_ui()
        self._update_action_states()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)

        # --- Input / Output section ---
        io_group = QGroupBox("Input & Output (drop a MusicXML, PDF, or photo anywhere)")
        io_form = QFormLayout(io_group)

        in_row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Select .musicxml, .xml, .mxl, .pdf, or sheet music photo...")
        self.input_edit.editingFinished.connect(self._on_input_edited)
        in_row.addWidget(self.input_edit, 1)
        self.browse_input_btn = QPushButton("Browse...")
        self.browse_input_btn.clicked.connect(self._browse_input)
        in_row.addWidget(self.browse_input_btn)
        self.settings_btn = QPushButton("Settings...")
        self.settings_btn.clicked.connect(self._open_settings)
        in_row.addWidget(self.settings_btn)
        io_form.addRow("Input file:", in_row)

        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(self.config.default_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        self.browse_output_btn = QPushButton("Browse...")
        self.browse_output_btn.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.browse_output_btn)
        io_form.addRow("Output folder:", out_row)

        self.song_name_edit = QLineEdit()
        self.song_name_edit.setPlaceholderText("Defaults to input filename stem")
        io_form.addRow("Song name:", self.song_name_edit)
        root.addWidget(io_group)

        # --- Conversion Options ---
        opts_group = QGroupBox("Conversion Options")
        opts_grid = QGridLayout(opts_group)

        opts_grid.addWidget(QLabel("Input mode:"), 0, 0)
        self.input_mode_combo = QComboBox()
        self.input_mode_combo.addItem("Auto-detect", "auto")
        self.input_mode_combo.addItem("MusicXML (direct)", "musicxml")
        self.input_mode_combo.addItem("Clean digital PDF", "clean_pdf")
        self.input_mode_combo.addItem("Scanned PDF", "scanned_pdf")
        self.input_mode_combo.addItem("Photo / Image", "photo")
        opts_grid.addWidget(self.input_mode_combo, 0, 1)

        opts_grid.addWidget(QLabel("OMR engine:"), 0, 2)
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Auto (Audiveris for clean PDF, homr for scans/photos)", "auto")
        self.engine_combo.addItem("Audiveris", "audiveris")
        self.engine_combo.addItem("homr", "homr")
        opts_grid.addWidget(self.engine_combo, 0, 3)

        self.expand_repeats_cb = QCheckBox("Expand repeats into performance order")
        self.expand_repeats_cb.setChecked(True)
        opts_grid.addWidget(self.expand_repeats_cb, 1, 0, 1, 2)

        self.include_expression_cb = QCheckBox("Include dynamics & sustain pedal (CC64)")
        self.include_expression_cb.setChecked(False)
        self.include_expression_cb.setToolTip(
            "When unchecked, outputs clean neutral velocity (80) without sustain pedal events."
        )
        opts_grid.addWidget(self.include_expression_cb, 1, 2, 1, 2)

        self.multitrack_cb = QCheckBox("Also export multi-track MIDI (_multitrack.mid — PianoFlow ready)")
        self.multitrack_cb.setChecked(True)
        opts_grid.addWidget(self.multitrack_cb, 2, 0, 1, 2)

        self.preprocess_cb = QCheckBox("Normalize photos / scanned PDFs (gentle deskew/contrast)")
        self.preprocess_cb.setChecked(True)
        opts_grid.addWidget(self.preprocess_cb, 2, 2, 1, 2)

        self.heuristic_fallback_cb = QCheckBox("Single-staff heuristic RH/LH fallback (opt-in)")
        self.heuristic_fallback_cb.setChecked(False)
        self.heuristic_fallback_cb.setToolTip(
            "Only applies when a score has just 1 staff. Uses voice ranking or pitch-continuity "
            "estimation instead of a fixed C4 split; always review the output carefully."
        )
        opts_grid.addWidget(self.heuristic_fallback_cb, 3, 0, 1, 2)

        self.auto_fingering_cb = QCheckBox("Auto-generate missing fingerings (1–5) in MusicXML")
        self.auto_fingering_cb.setChecked(False)
        self.auto_fingering_cb.setToolTip(
            "Writes ergonomic 1–5 <fingering> tags into the retained MusicXML while preserving "
            "any human-written fingerings. Visible in MuseScore and PianoFlow."
        )
        opts_grid.addWidget(self.auto_fingering_cb, 3, 2, 1, 2)
        root.addWidget(opts_group)

        # --- Detected Staves & Override ---
        staff_group = QGroupBox("Detected Staves & Hand Mapping")
        staff_layout = QVBoxLayout(staff_group)
        self.staff_mapper = StaffMapperWidget()
        staff_layout.addWidget(self.staff_mapper)
        root.addWidget(staff_group)

        # --- Actions & Progress ---
        action_row = QHBoxLayout()
        self.convert_btn = QPushButton("Convert")
        self.convert_btn.setDefault(True)
        self.convert_btn.setStyleSheet("font-weight: bold; padding: 6px 18px;")
        self.convert_btn.clicked.connect(self.start_conversion)
        action_row.addWidget(self.convert_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_conversion)
        action_row.addWidget(self.cancel_btn)

        self.open_musescore_btn = QPushButton("Open in MuseScore")
        self.open_musescore_btn.clicked.connect(self.open_current_in_musescore)
        action_row.addWidget(self.open_musescore_btn)

        self.reexport_btn = QPushButton("Re-export MIDI from this MusicXML")
        self.reexport_btn.clicked.connect(self.start_reexport)
        action_row.addWidget(self.reexport_btn)

        self.open_output_btn = QPushButton("Open Output Folder")
        self.open_output_btn.clicked.connect(self._open_output_folder)
        action_row.addWidget(self.open_output_btn)

        self.open_pianoflow_btn = QPushButton("Open PianoFlow")
        self.open_pianoflow_btn.setToolTip("Open your PianoFlow web app in the browser (configure URL in Settings).")
        self.open_pianoflow_btn.clicked.connect(self.open_pianoflow)
        action_row.addWidget(self.open_pianoflow_btn)

        action_row.addStretch(1)
        root.addLayout(action_row)

        prog_row = QHBoxLayout()
        self.status_label = QLabel("Ready.")
        prog_row.addWidget(self.status_label, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        prog_row.addWidget(self.progress_bar)
        root.addLayout(prog_row)

        # --- Run Summary & Logs Tabs ---
        self.tabs = QTabWidget()

        summary_tab = QWidget()
        summary_layout = QVBoxLayout(summary_tab)
        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setPlaceholderText("Run summary will appear here after conversion.")
        summary_layout.addWidget(self.summary_text, 3)

        self.warnings_label = QLabel("Warnings:")
        summary_layout.addWidget(self.warnings_label)
        self.warnings_text = QPlainTextEdit()
        self.warnings_text.setReadOnly(True)
        self.warnings_text.setMaximumHeight(95)
        self.warnings_text.setPlaceholderText("No warnings.")
        summary_layout.addWidget(self.warnings_text, 1)
        self.tabs.addTab(summary_tab, "Run Summary")

        self.logs_text = QPlainTextEdit()
        self.logs_text.setReadOnly(True)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.logs_text.setFont(mono)
        self.logs_text.setPlaceholderText("Preprocessing and OMR logs will stream here.")
        self.tabs.addTab(self.logs_text, "Processing Logs")

        root.addWidget(self.tabs, 1)

    # --- Drag & Drop ---
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = urls[0].toLocalFile()
        if local_path:
            self.set_input_file(Path(local_path))

    # --- Input / Settings ---
    def set_input_file(self, path: Path) -> None:
        path = Path(path)
        self.input_edit.setText(str(path))
        self.song_name_edit.setText(path.stem)
        self.last_summary = None
        if path.suffix.lower() in MUSICXML_EXTS and path.exists():
            self.active_musicxml_path = path
            self._last_inspected_path = path.resolve()
            self._start_inspect(path)
        else:
            self.active_musicxml_path = None
            self._last_inspected_path = None
            self.staff_mapper.clear("Staves will appear after OMR conversion completes.")
        self._update_action_states()

    def _on_input_edited(self) -> None:
        if self._is_busy():
            return
        raw = self.input_edit.text().strip()
        if not raw:
            return
        p = Path(raw)
        if not self.song_name_edit.text().strip():
            self.song_name_edit.setText(p.stem)
        if p.suffix.lower() in MUSICXML_EXTS and p.exists():
            resolved = p.resolve()
            if self._last_inspected_path == resolved:
                return
            self.active_musicxml_path = p
            self._last_inspected_path = resolved
            self._start_inspect(p)
        else:
            self.active_musicxml_path = None
            self._last_inspected_path = None
        self._update_action_states()

    def _browse_input(self) -> None:
        start_dir = str(Path(self.input_edit.text()).parent) if self.input_edit.text().strip() else str(Path.home())
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Sheet Music", start_dir, _INPUT_FILTER)
        if file_path:
            self.set_input_file(Path(file_path))

    def _browse_output_dir(self) -> None:
        start_dir = self.output_dir_edit.text().strip() or self.config.default_output_dir
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", start_dir)
        if folder:
            self.output_dir_edit.setText(folder)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.config, config_path=self._config_path, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.config = dlg.result_config
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(self.config.default_output_dir)
            self.status_label.setText(f"Saved settings to {self._config_path}")

    def _open_output_folder(self) -> None:
        target = (
            self.last_summary.artifacts.musicxml_path.parent
            if self.last_summary is not None
            else Path(self.output_dir_edit.text().strip() or self.config.default_output_dir)
        )
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def open_pianoflow(self) -> None:
        url = self.config.pianoflow_url.strip()
        if not url:
            dlg = SettingsDialog(self.config, config_path=self._config_path, parent=self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.config = dlg.result_config
                url = self.config.pianoflow_url.strip()
        if not url:
            return
        QDesktopServices.openUrl(QUrl(url))
        self._append_log(f"[pianoflow] Opened {url}")
        self.status_label.setText("Opened PianoFlow in browser — drag in _multitrack.mid to practice.")

    # --- Inspect / Convert / Re-export ---
    def _build_options(self, use_mapper_override: bool = True) -> JobOptions:
        out_dir = Path(self.output_dir_edit.text().strip() or self.config.default_output_dir)
        song_name = self.song_name_edit.text().strip() or None
        mapping = self.staff_mapper.get_mapping() if (use_mapper_override and self.staff_mapper.is_overridden()) else None
        return JobOptions(
            output_dir=out_dir,
            song_name=song_name,
            expand_repeats=self.expand_repeats_cb.isChecked(),
            include_expression=self.include_expression_cb.isChecked(),
            export_multitrack=self.multitrack_cb.isChecked(),
            auto_fingering=self.auto_fingering_cb.isChecked(),
            staff_mapping=mapping,
            single_staff_fallback="heuristic" if self.heuristic_fallback_cb.isChecked() else "none",
            engine=self.engine_combo.currentData(),
            input_mode=self.input_mode_combo.currentData(),
            preprocess_images=self.preprocess_cb.isChecked(),
            pdf_dpi=self.config.pdf_dpi,
            max_image_dimension=self.config.max_image_dimension,
            omr_timeout_seconds=self.config.omr_timeout_seconds,
        )

    def _is_busy(self) -> bool:
        return self._busy or (self._worker is not None and self._worker.isRunning())

    def _update_action_states(self) -> None:
        busy = self._is_busy()
        has_xml = self.active_musicxml_path is not None and self.active_musicxml_path.exists()
        self.convert_btn.setEnabled(not busy)
        self.convert_btn.setText("Converting..." if busy else "Convert")
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy and not self._cancelling)
        self.browse_input_btn.setEnabled(not busy)
        self.browse_output_btn.setEnabled(not busy)
        self.settings_btn.setEnabled(not busy)
        self.open_musescore_btn.setEnabled(not busy and has_xml)
        self.reexport_btn.setEnabled(not busy and has_xml)
        self.open_output_btn.setEnabled(not busy)
        self.progress_bar.setVisible(busy)

    def _update_elapsed_status(self) -> None:
        if not self._busy:
            self._elapsed_timer.stop()
            return
        elapsed = max(0, int(time.monotonic() - self._job_start_time))
        prefix = "Cancelling..." if self._cancelling else self._job_label
        self.status_label.setText(f"{prefix} ({elapsed}s elapsed)")

    def _start_inspect(self, path: Path) -> None:
        if self._inspect_worker is not None and self._inspect_worker.isRunning():
            self._inspect_worker.wait(2000)
        self.status_label.setText(f"Inspecting {path.name}...")
        worker = InspectWorker(path, expand_repeats=self.expand_repeats_cb.isChecked(), parent=self)
        worker.inspected.connect(self._on_inspected)
        worker.failed.connect(self._on_inspect_failed)
        self._inspect_worker = worker
        worker.start()

    def _on_inspected(self, parsed: ParsedScore) -> None:
        if self._is_busy():
            return
        self.staff_mapper.set_staves(parsed.staves, parsed.default_mapping, parsed.default_mapping)
        self.status_label.setText(
            f"Inspected {parsed.source_path.name}: {len(parsed.staves)} staff(ves), "
            f"{parsed.timeline.measure_count} measures."
        )
        if parsed.warnings:
            self.warnings_text.setPlainText("\n".join(f"[{w.severity.upper()}] {w.message}" for w in parsed.warnings))
        else:
            self.warnings_text.clear()

    def _on_inspect_failed(self, err: str) -> None:
        self.staff_mapper.clear(f"Could not inspect MusicXML: {err}")
        self.status_label.setText("Inspection failed.")

    def start_conversion(self) -> None:
        if self._is_busy():
            return
        raw = self.input_edit.text().strip()
        if not raw:
            QMessageBox.warning(self, "No Input Selected", "Please select a MusicXML, PDF, or photo file first.")
            return
        input_path = Path(raw)
        if not input_path.exists():
            QMessageBox.warning(self, "File Not Found", f"Input file does not exist:\n{input_path}")
            return

        # Only pass mapper override when user already inspected this exact MusicXML input.
        use_override = input_path.suffix.lower() in MUSICXML_EXTS and self.staff_mapper.is_overridden()
        options = self._build_options(use_mapper_override=use_override)
        self._launch_worker(input_path, options, reexport_only=False)

    def start_reexport(self) -> None:
        if self._is_busy():
            return
        if self.active_musicxml_path is None or not self.active_musicxml_path.exists():
            QMessageBox.warning(
                self,
                "No MusicXML Available",
                "Convert a score or load a MusicXML file before re-exporting.",
            )
            return

        options = self._build_options(use_mapper_override=True)
        # Default re-export output folder to the retained MusicXML's directory when it came from an earlier run.
        if self.last_summary is not None and self.active_musicxml_path == self.last_summary.artifacts.musicxml_path:
            options.output_dir = self.active_musicxml_path.parent
            options.song_name = self.song_name_edit.text().strip() or self.active_musicxml_path.stem
        self._launch_worker(self.active_musicxml_path, options, reexport_only=True)

    def _launch_worker(self, input_path: Path, options: JobOptions, reexport_only: bool) -> None:
        self.logs_text.clear()
        self.warnings_text.clear()
        self._job_label = "Re-exporting MIDI..." if reexport_only else "Converting score..."
        self._job_start_time = time.monotonic()
        self._cancelling = False
        self._busy = True
        self.status_label.setText(f"{self._job_label} (0s elapsed)")

        worker = ConversionWorker(
            input_path=input_path,
            options=options,
            config=self.config,
            reexport_only=reexport_only,
            parent=self,
        )
        worker.log_line.connect(self._append_log)
        worker.completed.connect(self._on_conversion_completed)
        worker.cancelled.connect(self._on_conversion_cancelled)
        worker.failed.connect(self._on_conversion_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._update_action_states()
        if not reexport_only:
            # Show streaming preprocessing / OMR logs immediately during conversion.
            self.tabs.setCurrentIndex(1)
        self._elapsed_timer.start()
        worker.start()

    def cancel_conversion(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        self._cancelling = True
        self._append_log("Cancellation requested — stopping active process...")
        self.status_label.setText("Cancelling...")
        self._worker.cancel()
        self._update_action_states()

    def _finish_busy_state(self) -> None:
        self._busy = False
        self._cancelling = False
        self._elapsed_timer.stop()

    def _on_worker_finished(self) -> None:
        if self._busy:
            self._finish_busy_state()
            self._update_action_states()

    def _append_log(self, line: str) -> None:
        self.logs_text.appendPlainText(line)

    def _on_conversion_completed(self, summary: RunSummary) -> None:
        self._finish_busy_state()
        self.last_summary = summary
        self.active_musicxml_path = summary.artifacts.musicxml_path
        self.staff_mapper.set_staves(summary.staves, summary.applied_mapping)

        lines = [
            f"Engine:          {summary.engine}  (input_mode={summary.input_mode})",
            f"Input:           {summary.input_path}",
            f"Key / Time:      {summary.detected_key}  |  {summary.detected_time_signature}",
            f"Tempo:           {summary.detected_tempo_bpm:.1f} BPM",
            f"Staves:          {summary.staff_count}   (RH={summary.applied_mapping.rh_staves}, LH={summary.applied_mapping.lh_staves})",
            f"Measures:        {summary.measure_count}   (duration={summary.total_duration_ql:.2f} ql)",
            f"Notes per hand:  RH={summary.rh_note_count}   |   LH={summary.lh_note_count}",
            f"Markings found:  dynamics={'yes' if summary.has_dynamics else 'no'}   |   sustain pedal={'yes' if summary.has_pedal else 'no'}",
            f"Options applied: expand_repeats={summary.expanded_repeats}   |   include_expression={summary.include_expression}   |   fingerings_added={summary.fingerings_added}",
            f"Elapsed time:    {summary.elapsed_seconds:.3f} s",
            "",
            "Exported files:",
            f"  MusicXML:   {summary.artifacts.musicxml_path}",
            f"  RH MIDI:    {summary.artifacts.rh_midi}",
            f"  LH MIDI:    {summary.artifacts.lh_midi}",
            f"  Both MIDI:  {summary.artifacts.both_midi}",
        ]
        if summary.artifacts.multitrack_midi is not None:
            lines.append(f"  Multitrack: {summary.artifacts.multitrack_midi}")
        self.summary_text.setPlainText("\n".join(lines))

        if summary.warnings:
            self.warnings_text.setPlainText(
                "\n".join(f"[{w.severity.upper()}] {w.code}: {w.message}" for w in summary.warnings)
            )
            self.warnings_label.setText(f"Warnings ({len(summary.warnings)}):")
            self.warnings_text.setStyleSheet("border: 1px solid #d49b00;")
        else:
            self.warnings_text.clear()
            self.warnings_label.setText("Warnings (0):")
            self.warnings_text.setStyleSheet("")

        if summary.logs and not self.logs_text.toPlainText().strip():
            self.logs_text.setPlainText(summary.logs)

        self.status_label.setText(
            f"Done in {summary.elapsed_seconds:.2f}s — RH: {summary.rh_note_count} notes, LH: {summary.lh_note_count} notes."
        )
        self.tabs.setCurrentIndex(0)
        self._update_action_states()

    def _on_conversion_cancelled(self) -> None:
        self._finish_busy_state()
        self._append_log("Conversion cancelled.")
        self.status_label.setText("Conversion cancelled.")
        self._update_action_states()

    def _on_conversion_failed(self, error_message: str) -> None:
        self._finish_busy_state()
        self._append_log(f"ERROR: {error_message}")
        self.status_label.setText("Conversion failed — see Processing Logs.")
        self.tabs.setCurrentIndex(1)
        self._update_action_states()
        QMessageBox.critical(self, "Conversion Failed", error_message)

    def open_current_in_musescore(self) -> None:
        if self.active_musicxml_path is None or not self.active_musicxml_path.exists():
            QMessageBox.warning(self, "No MusicXML File", "No retained MusicXML file is currently available.")
            return
        try:
            cmd = launch_musescore(self.active_musicxml_path, config=self.config)
            self._append_log(f"[musescore] Launched: {' '.join(cmd)}")
            self.status_label.setText(
                "Opened in MuseScore. Save your edits, then click 'Re-export MIDI from this MusicXML'."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Could Not Open MuseScore", str(exc))

    def closeEvent(self, event) -> None:
        self._elapsed_timer.stop()
        if self._inspect_worker is not None and self._inspect_worker.isRunning():
            self._inspect_worker.wait(2000)
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        super().closeEvent(event)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv
    app = QApplication.instance()
    if app is None:
        app = QApplication(args)
    app.setApplicationName("midi-piano-converter")
    app.setApplicationDisplayName("MIDI Piano Converter")

    win = MainWindow()
    for arg in args[1:]:
        if not arg.startswith("-"):
            cand = Path(arg)
            if cand.exists():
                win.set_input_file(cand)
                break
    win.show()
    return app.exec()

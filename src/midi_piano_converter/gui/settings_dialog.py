"""Settings dialog for persisting engine paths, homr device preference, and defaults."""

from __future__ import annotations

import shlex
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, default_config_path, save_config
from ..musescore import detect_musescore
from ..omr import AudiverisAdapter, HomrAdapter


def _cmd_to_text(cmd: list[str] | None) -> str:
    return shlex.join(cmd) if cmd else ""


def _text_to_cmd(text: str) -> list[str] | None:
    stripped = text.strip()
    if not stripped:
        return None
    return shlex.split(stripped)


class SettingsDialog(QDialog):
    """Modal dialog for editing and persisting local AppConfig settings."""

    def __init__(
        self,
        config: AppConfig,
        config_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(620)
        self._config_path = config_path if config_path is not None else default_config_path()
        self.result_config: AppConfig = config

        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)

        # Audiveris command
        self.audiveris_edit = QLineEdit(_cmd_to_text(config.audiveris_command))
        self.audiveris_edit.setPlaceholderText("Auto-detect (PATH or Flathub org.audiveris.audiveris)")
        form.addRow("Audiveris command:", self._with_file_browse(self.audiveris_edit, "Select Audiveris Executable"))
        self.audiveris_status = QLabel()
        self.audiveris_status.setStyleSheet("color: gray; font-size: 11px;")
        form.addRow("", self.audiveris_status)

        # homr command
        self.homr_edit = QLineEdit(_cmd_to_text(config.homr_command))
        self.homr_edit.setPlaceholderText("Auto-detect (.venv-homr/bin/homr or PATH)")
        form.addRow("homr command:", self._with_file_browse(self.homr_edit, "Select homr Executable"))
        self.homr_status = QLabel()
        self.homr_status.setStyleSheet("color: gray; font-size: 11px;")
        form.addRow("", self.homr_status)

        # homr device preference
        self.homr_device_combo = QComboBox()
        self.homr_device_combo.addItem("CPU (recommended on Intel graphics)", "cpu")
        self.homr_device_combo.addItem("GPU (requires homr[cuda] in homr venv)", "gpu")
        idx = self.homr_device_combo.findData(config.homr_device)
        if idx >= 0:
            self.homr_device_combo.setCurrentIndex(idx)
        form.addRow("homr device:", self.homr_device_combo)

        # MuseScore command
        self.musescore_edit = QLineEdit(_cmd_to_text(config.musescore_command))
        self.musescore_edit.setPlaceholderText("Auto-detect (PATH, Flatpak, or ~/Applications AppImage)")
        form.addRow("MuseScore command:", self._with_file_browse(self.musescore_edit, "Select MuseScore Binary / AppImage"))
        self.musescore_status = QLabel()
        self.musescore_status.setStyleSheet("color: gray; font-size: 11px;")
        form.addRow("", self.musescore_status)

        # Default output folder
        self.output_dir_edit = QLineEdit(config.default_output_dir)
        form.addRow("Default output folder:", self._with_dir_browse(self.output_dir_edit))

        # PianoFlow web app URL
        self.pianoflow_url_edit = QLineEdit(config.pianoflow_url)
        self.pianoflow_url_edit.setPlaceholderText("https://... (optional web app URL for Open PianoFlow button)")
        form.addRow("PianoFlow URL:", self.pianoflow_url_edit)

        # Numeric preprocessing / timeout options
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(100, 600)
        self.dpi_spin.setSingleStep(25)
        self.dpi_spin.setValue(config.pdf_dpi)
        form.addRow("PDF rasterization DPI:", self.dpi_spin)

        self.max_dim_spin = QSpinBox()
        self.max_dim_spin.setRange(1000, 4096)
        self.max_dim_spin.setSingleStep(100)
        self.max_dim_spin.setValue(config.max_image_dimension)
        form.addRow("Max image dimension (px):", self.max_dim_spin)

        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(30, 3600)
        self.timeout_spin.setSingleStep(30)
        self.timeout_spin.setValue(config.omr_timeout_seconds)
        form.addRow("OMR timeout (seconds):", self.timeout_spin)

        cfg_note = QLabel(f"Saved to: {self._config_path}")
        cfg_note.setStyleSheet("color: gray; font-size: 11px;")
        root.addWidget(cfg_note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept_and_save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._refresh_status_labels(config)

    def _with_file_browse(self, edit: QLineEdit, title: str) -> QWidget:
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._browse_file(edit, title))
        row.addWidget(btn)
        return wrap

    def _with_dir_browse(self, edit: QLineEdit) -> QWidget:
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._browse_dir(edit))
        row.addWidget(btn)
        return wrap

    def _browse_file(self, edit: QLineEdit, title: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, title, str(Path.home()))
        if path:
            edit.setText(shlex.quote(path))

    def _browse_dir(self, edit: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Default Output Folder", edit.text() or str(Path.home()))
        if folder:
            edit.setText(folder)

    def _refresh_status_labels(self, cfg: AppConfig) -> None:
        aud = AudiverisAdapter(cfg).check_available()
        homr = HomrAdapter(cfg).check_available()
        ms = detect_musescore(cfg)
        self.audiveris_status.setText(("Detected: " if aud.available else "Not found: ") + aud.detail)
        self.homr_status.setText(("Detected: " if homr.available else "Not found: ") + homr.detail)
        self.musescore_status.setText(("Detected: " if ms.available else "Not found: ") + ms.detail)

    def build_config(self) -> AppConfig:
        return AppConfig(
            audiveris_command=_text_to_cmd(self.audiveris_edit.text()),
            homr_command=_text_to_cmd(self.homr_edit.text()),
            homr_device=self.homr_device_combo.currentData(),
            musescore_command=_text_to_cmd(self.musescore_edit.text()),
            default_output_dir=self.output_dir_edit.text().strip()
            or str(Path.home() / "Music" / "midi-piano-converter"),
            pianoflow_url=self.pianoflow_url_edit.text().strip(),
            omr_timeout_seconds=int(self.timeout_spin.value()),
            pdf_dpi=int(self.dpi_spin.value()),
            max_image_dimension=int(self.max_dim_spin.value()),
        )

    def accept_and_save(self) -> None:
        try:
            cfg = self.build_config()
            save_config(cfg, self._config_path)
            self.result_config = cfg
            self.accept()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Settings", f"Could not save settings:\n{exc}")

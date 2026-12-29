"""Automated tests for MuseScore detection/launching and headless PySide6 GUI."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from midi_piano_converter.config import AppConfig, load_config
from midi_piano_converter.gui.app import MainWindow
from midi_piano_converter.gui.settings_dialog import SettingsDialog
from midi_piano_converter.musescore import (
    build_launch_command,
    detect_musescore,
    launch_musescore,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_grand_staff.musicxml"


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _wait_for_worker(app: QApplication, window: MainWindow, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        w = window._worker
        if w is None or not w.isRunning():
            # Drain final queued signals.
            for _ in range(5):
                app.processEvents()
                time.sleep(0.01)
            return
        time.sleep(0.02)
    raise TimeoutError("GUI conversion worker did not finish in time.")


def test_detect_musescore_priority_and_flatpak_grant(tmp_path: Path) -> None:
    fake_bin = tmp_path / "custom-mscore"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    xml = tmp_path / "song.musicxml"
    xml.write_text("<score-partwise/>", encoding="utf-8")

    # 1. Explicit config override wins.
    st_cfg = detect_musescore(AppConfig(musescore_command=[str(fake_bin)]))
    assert st_cfg.available is True
    assert st_cfg.command == [str(fake_bin)]

    # 2. PATH binary when no config override.
    with patch("midi_piano_converter.musescore.shutil.which", side_effect=lambda n: "/usr/bin/mscore4" if n == "mscore4" else None):
        st_path = detect_musescore(AppConfig())
        assert st_path.available is True
        assert st_path.command == ["/usr/bin/mscore4"]

    # 3. Flatpak fallback + scoped --filesystem grant when building launch command.
    with (
        patch("midi_piano_converter.musescore.shutil.which", return_value=None),
        patch("midi_piano_converter.musescore._flatpak_installed", return_value=True),
    ):
        st_fp = detect_musescore(AppConfig())
        assert st_fp.available is True
        assert st_fp.command == ["flatpak", "run", "org.musescore.MuseScore"]
        cmd = build_launch_command(xml, AppConfig())
        assert f"--filesystem={xml.parent.resolve()}" in cmd
        assert cmd[-1] == str(xml.resolve())

    # 4. Detached Popen launcher.
    with patch("midi_piano_converter.musescore.subprocess.Popen") as popen_mock:
        launched = launch_musescore(xml, AppConfig(musescore_command=[str(fake_bin)]))
        assert launched == [str(fake_bin), str(xml.resolve())]
        popen_mock.assert_called_once()
        assert popen_mock.call_args.kwargs["start_new_session"] is True

    # 5. Missing file raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        launch_musescore(tmp_path / "missing.musicxml", AppConfig(musescore_command=[str(fake_bin)]))


def test_gui_convert_swap_and_reexport(qapp: QApplication, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    out_dir = tmp_path / "out"
    win = MainWindow(config_path=cfg_path)
    win.output_dir_edit.setText(str(out_dir))
    win.set_input_file(FIXTURE)
    win.expand_repeats_cb.setChecked(True)
    win.multitrack_cb.setChecked(True)

    # Wait briefly for inspect worker started by set_input_file.
    if win._inspect_worker is not None:
        win._inspect_worker.wait(5000)
        qapp.processEvents()

    assert win.staff_mapper.table.rowCount() == 2
    assert win.open_musescore_btn.isEnabled() is True
    assert win.reexport_btn.isEnabled() is True

    win.start_conversion()
    _wait_for_worker(qapp, win)

    assert win.last_summary is not None
    assert win.last_summary.detected_key == "G"
    assert win.last_summary.staff_count == 2
    assert win.last_summary.rh_note_count == 16
    assert win.last_summary.lh_note_count == 13
    assert win.last_summary.artifacts.musicxml_path.exists()
    assert win.last_summary.artifacts.rh_midi.exists()
    assert win.last_summary.artifacts.lh_midi.exists()
    assert win.last_summary.artifacts.both_midi.exists()
    assert win.last_summary.artifacts.multitrack_midi is not None
    assert win.last_summary.artifacts.multitrack_midi.exists()

    # Swap RH/LH in the staff mapper and re-export straight from the retained MusicXML.
    win.staff_mapper.swap_hands()
    assert win.staff_mapper.is_overridden() is True
    win.start_reexport()
    _wait_for_worker(qapp, win)

    assert win.last_summary.engine == "musicxml-reexport"
    assert win.last_summary.rh_note_count == 13
    assert win.last_summary.lh_note_count == 16
    win.close()


def test_settings_dialog_persists_config(qapp: QApplication, tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    initial = AppConfig(default_output_dir=str(tmp_path / "default_out"))
    dlg = SettingsDialog(initial, config_path=cfg_path)
    dlg.homr_device_combo.setCurrentIndex(1)  # "gpu"
    dlg.dpi_spin.setValue(300)
    dlg.musescore_edit.setText("flatpak run org.musescore.MuseScore")
    dlg.pianoflow_url_edit.setText("https://pianoflow.example.com")
    dlg.accept_and_save()

    reloaded = load_config(cfg_path)
    assert reloaded.homr_device == "gpu"
    assert reloaded.pdf_dpi == 300
    assert reloaded.musescore_command == ["flatpak", "run", "org.musescore.MuseScore"]
    assert reloaded.pianoflow_url == "https://pianoflow.example.com"


def test_gui_multitrack_default_on_and_open_pianoflow(qapp: QApplication, tmp_path: Path) -> None:
    from midi_piano_converter.config import save_config

    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(pianoflow_url="https://pianoflow.example.com"), cfg_path)
    win = MainWindow(config_path=cfg_path)
    assert win.multitrack_cb.isChecked() is True

    with patch("midi_piano_converter.gui.app.QDesktopServices.openUrl") as open_mock:
        win.open_pianoflow()
        open_mock.assert_called_once()
        opened_url = open_mock.call_args.args[0].toString()
        assert opened_url == "https://pianoflow.example.com"
    win.close()


def test_gui_shows_busy_progress_logs_and_cancel_immediately(qapp: QApplication, tmp_path: Path) -> None:
    win = MainWindow(config_path=tmp_path / "config.json")
    win.show()
    qapp.processEvents()
    win.output_dir_edit.setText(str(tmp_path / "out"))
    win.set_input_file(FIXTURE)
    if win._inspect_worker is not None:
        win._inspect_worker.wait(5000)
        qapp.processEvents()

    def slow_convert(input_path, options, config=None, log_callback=None, cancel_event=None):
        if log_callback:
            log_callback("step 1: starting")
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                from midi_piano_converter.omr import OMRCancelledError
                raise OMRCancelledError("cancelled", engine="stub")
            time.sleep(0.02)
        from midi_piano_converter.pipeline import convert_musicxml
        return convert_musicxml(input_path, options)

    with patch("midi_piano_converter.gui.workers.convert_input", side_effect=slow_convert):
        win.start_conversion()
        # Immediately after clicking Convert (before worker even completes):
        assert win.progress_bar.isVisible() is True
        assert win.convert_btn.isEnabled() is False
        assert win.convert_btn.text() == "Converting..."
        assert win.cancel_btn.isVisible() is True
        assert win.tabs.currentIndex() == 1  # Processing Logs tab

        _wait_for_worker(qapp, win)

    assert win.progress_bar.isVisible() is False
    assert win.convert_btn.isEnabled() is True
    assert win.convert_btn.text() == "Convert"
    assert win.cancel_btn.isVisible() is False
    assert win.tabs.currentIndex() == 0  # Switched back to Run Summary
    assert "step 1: starting" in win.logs_text.toPlainText()
    win.close()

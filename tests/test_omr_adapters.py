"""Automated tests for config persistence, OMR adapters, registry routing, and end-to-end flow."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from midi_piano_converter.config import AppConfig, load_config, save_config
from midi_piano_converter.models import JobOptions
from midi_piano_converter.omr import (
    AudiverisAdapter,
    HomrAdapter,
    OMRAdapter,
    OMRAvailability,
    OMRCancelledError,
    OMRError,
    OMRRegistry,
    OMRResult,
    OMRTimeoutError,
    resolve_route,
    run_subprocess,
)
from midi_piano_converter.pipeline import convert_input

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_grand_staff.musicxml"


class _DummyScoreReaderAdapter(OMRAdapter):
    name = "score-reader"

    def __init__(self) -> None:
        self.received_inputs: list[Path] = []

    def check_available(self) -> OMRAvailability:
        return OMRAvailability(engine=self.name, available=True, command=["dummy"], detail="stub")

    def run(
        self,
        input_paths: list[Path],
        work_dir: Path,
        timeout_seconds: int = 600,
        log_callback: Callable[[str], None] | None = None,
    ) -> OMRResult:
        self.received_inputs = list(input_paths)
        work_dir.mkdir(parents=True, exist_ok=True)
        out_xml = work_dir / "stub_out.musicxml"
        shutil.copy2(FIXTURE, out_xml)
        if log_callback:
            log_callback("[score-reader] converted stub score")
        return OMRResult(
            engine=self.name,
            musicxml_path=out_xml,
            command=["dummy"],
            logs="[score-reader] converted stub score",
            elapsed_seconds=0.01,
        )


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        audiveris_command=["/usr/bin/audiveris"],
        homr_command=["/opt/homr/bin/homr"],
        homr_device="cpu",
        musescore_command=["flatpak", "run", "org.musescore.MuseScore"],
        default_output_dir=str(tmp_path / "out"),
        pianoflow_url="https://example.com/pianoflow",
        omr_timeout_seconds=300,
        pdf_dpi=300,
        max_image_dimension=2000,
    )
    saved = save_config(cfg, cfg_path)
    assert saved == cfg_path
    loaded = load_config(cfg_path)
    assert loaded == cfg


def test_audiveris_adapter_flags_and_multiple_movements(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sonata.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    work_dir = tmp_path / "work"
    captured_cmd: list[str] = []

    def fake_run_subprocess(
        engine: str,
        command: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_seconds: int = 600,
        log_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, float]:
        captured_cmd.extend(command)
        out_idx = command.index("-output") + 1
        out_dir = Path(command[out_idx]) / "sonata"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sonata.mvt1.mxl").write_bytes(b"fake1")
        (out_dir / "sonata.mvt2.mxl").write_bytes(b"fake2")
        return "audiveris ok", 0.2

    adapter = AudiverisAdapter(AppConfig(audiveris_command=["/bin/echo"]))
    with patch("midi_piano_converter.omr.audiveris.run_subprocess", side_effect=fake_run_subprocess):
        res = adapter.run([pdf_path], work_dir=work_dir, timeout_seconds=120)

    assert "-batch" in captured_cmd
    assert "-transcribe" in captured_cmd
    assert "-export" in captured_cmd
    assert "-output" in captured_cmd
    assert "--" in captured_cmd
    assert res.musicxml_path.name == "sonata.mvt1.mxl"
    assert any(w.code == "multiple_movements_detected" for w in res.warnings)


def test_audiveris_adapter_flatpak_adds_filesystem_grant(tmp_path: Path) -> None:
    pdf_path = tmp_path / "piece.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    work_dir = tmp_path / "fp_work"
    captured_cmd: list[str] = []

    def fake_run_subprocess(
        engine: str,
        command: list[str],
        **kwargs: object,
    ) -> tuple[str, float]:
        captured_cmd.extend(command)
        out_idx = command.index("-output") + 1
        out_dir = Path(command[out_idx]) / "piece"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "piece.mxl").write_bytes(b"mxl")
        return "ok", 0.1

    adapter = AudiverisAdapter(AppConfig())
    with (
        patch.object(adapter, "resolve_command", return_value=(["flatpak", "run", "org.audiveris.audiveris"], "fp")),
        patch("midi_piano_converter.omr.audiveris.run_subprocess", side_effect=fake_run_subprocess),
    ):
        res = adapter.run([pdf_path], work_dir=work_dir)

    assert any(arg.startswith("--filesystem=") for arg in captured_cmd)
    assert res.musicxml_path.name == "piece.mxl"


def test_homr_adapter_single_and_multipage(tmp_path: Path) -> None:
    img1 = tmp_path / "p1.png"
    img2 = tmp_path / "p2.png"
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8), mode="L").save(img1)
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8), mode="L").save(img2)

    adapter = HomrAdapter(AppConfig(homr_command=["/bin/echo"]))

    def fake_single(engine: str, command: list[str], cwd: Path | None = None, **kwargs: object) -> tuple[str, float]:
        assert cwd is not None
        (cwd / "page_001.musicxml").write_text("<score-partwise/>", encoding="utf-8")
        return "homr single ok", 0.1

    with patch("midi_piano_converter.omr.homr.run_subprocess", side_effect=fake_single):
        res1 = adapter.run([img1], work_dir=tmp_path / "w1")
    assert res1.musicxml_path.name == "page_001.musicxml"

    def fake_multi(engine: str, command: list[str], cwd: Path | None = None, **kwargs: object) -> tuple[str, float]:
        assert cwd is not None
        (cwd / "merged_page_001.musicxml").write_text("<score-partwise/>", encoding="utf-8")
        return "homr multi ok", 0.2

    with patch("midi_piano_converter.omr.homr.run_subprocess", side_effect=fake_multi):
        res2 = adapter.run([img1, img2], work_dir=tmp_path / "w2")
    assert res2.musicxml_path.name == "merged_page_001.musicxml"


def test_omr_timeout_and_nonzero_errors_propagate(tmp_path: Path) -> None:
    img = tmp_path / "p.png"
    Image.fromarray(np.full((32, 32), 255, dtype=np.uint8), mode="L").save(img)
    adapter = HomrAdapter(AppConfig(homr_command=["/bin/echo"]))

    with patch(
        "midi_piano_converter.omr.homr.run_subprocess",
        side_effect=OMRTimeoutError("timed out", engine="homr", logs="partial log"),
    ):
        with pytest.raises(OMRTimeoutError):
            adapter.run([img], work_dir=tmp_path / "wt")

    with patch(
        "midi_piano_converter.omr.homr.run_subprocess",
        side_effect=OMRError("failed", engine="homr", returncode=2, logs="boom"),
    ):
        with pytest.raises(OMRError) as exc_info:
            adapter.run([img], work_dir=tmp_path / "we")
    assert exc_info.value.returncode == 2
    assert "boom" in exc_info.value.logs


def test_resolve_route_and_pluggable_registry_end_to_end(tmp_path: Path) -> None:
    photo = tmp_path / "sheet_photo.png"
    Image.fromarray(np.full((200, 200), 240, dtype=np.uint8), mode="L").save(photo)

    xml_route = resolve_route(FIXTURE)
    assert xml_route.input_mode == "musicxml"
    assert xml_route.engine == "musicxml-direct"

    photo_route = resolve_route(photo)
    assert photo_route.input_mode == "photo"
    assert photo_route.engine == "homr"
    assert photo_route.needs_image_preprocess is True

    reg = OMRRegistry()
    dummy = _DummyScoreReaderAdapter()
    reg.register(dummy)

    out_dir = tmp_path / "out"
    summary = convert_input(
        input_path=photo,
        options=JobOptions(
            output_dir=out_dir,
            song_name="my_photo_song",
            engine="score-reader",
            export_multitrack=True,
        ),
        registry=reg,
    )
    assert dummy.received_inputs
    assert dummy.received_inputs[0].suffix == ".png"
    assert summary.engine == "score-reader"
    assert summary.input_mode == "photo"
    assert summary.input_path == photo
    assert summary.artifacts.musicxml_path == out_dir / "my_photo_song.musicxml"
    assert summary.artifacts.musicxml_path.exists()
    assert summary.artifacts.rh_midi.exists()
    assert summary.artifacts.lh_midi.exists()
    assert summary.artifacts.both_midi.exists()
    assert summary.artifacts.multitrack_midi is not None and summary.artifacts.multitrack_midi.exists()
    assert "score-reader" in summary.logs
    # Temp .omr_work directory should be cleaned up automatically.
    assert not (out_dir / ".omr_work").exists()


def test_run_subprocess_cancel_event_terminates_cleanly() -> None:
    cancel = threading.Event()
    logs: list[str] = []

    def _trigger_cancel() -> None:
        time.sleep(0.35)
        cancel.set()

    t = threading.Thread(target=_trigger_cancel)
    t.start()
    try:
        start = time.monotonic()
        with pytest.raises(OMRCancelledError):
            run_subprocess(
                engine="test-cancel",
                command=[sys.executable, "-c", "import time; print('started'); time.sleep(30)"],
                timeout_seconds=10,
                log_callback=logs.append,
                cancel_event=cancel,
            )
        elapsed = time.monotonic() - start
        assert elapsed < 5.0
        assert any("started" in line for line in logs)
    finally:
        t.join(timeout=2.0)

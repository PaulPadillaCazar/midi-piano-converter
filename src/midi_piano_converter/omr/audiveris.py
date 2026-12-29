"""Adapter for the local Audiveris OMR engine (native binary or Flathub Flatpak)."""

from __future__ import annotations

import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Callable

from ..config import AppConfig
from ..models import WarningItem
from .base import OMRAdapter, OMRAvailability, OMRError, OMRResult, run_subprocess

FLATPAK_APP_ID = "org.audiveris.audiveris"


def _is_flatpak_cmd(cmd: list[str]) -> bool:
    return len(cmd) >= 2 and Path(cmd[0]).name == "flatpak" and cmd[1] == "run"


def _flatpak_installed(app_id: str) -> bool:
    flatpak_bin = shutil.which("flatpak")
    if not flatpak_bin:
        return False
    try:
        res = subprocess.run(
            [flatpak_bin, "info", app_id],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _discover_musicxml_outputs(out_dir: Path) -> list[Path]:
    """Find exported .mxl / .musicxml / .xml files under Audiveris output folder."""
    matches: list[Path] = []
    for pattern in ("*.mxl", "*.musicxml", "*.xml"):
        for path in out_dir.rglob(pattern):
            # Ignore Audiveris metadata/internal xml if any exist inside META-INF.
            if "META-INF" in path.parts:
                continue
            matches.append(path)
    # Deduplicate and sort deterministically (prefer .mxl/.musicxml over generic .xml).
    priority = {".mxl": 0, ".musicxml": 1, ".xml": 2}
    unique = sorted(
        set(matches),
        key=lambda p: (priority.get(p.suffix.lower(), 9), p.name.lower()),
    )
    return unique


class AudiverisAdapter(OMRAdapter):
    """Subprocess adapter for Audiveris CLI (`-batch -transcribe -export -output`)."""

    name = "audiveris"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def resolve_command(self) -> tuple[list[str] | None, str]:
        if self.config.audiveris_command:
            cmd = list(self.config.audiveris_command)
            exe = cmd[0]
            if Path(exe).exists() or shutil.which(exe):
                return cmd, f"Configured command: {' '.join(cmd)}"
            return None, f"Configured Audiveris command not found: {' '.join(cmd)}"

        for bin_name in ("audiveris", "Audiveris"):
            found = shutil.which(bin_name)
            if found:
                return [found], f"Found on PATH: {found}"

        if _flatpak_installed(FLATPAK_APP_ID):
            return (
                ["flatpak", "run", FLATPAK_APP_ID],
                f"Found Flatpak: {FLATPAK_APP_ID}",
            )

        return (
            None,
            "Audiveris not found. Install via `flatpak install --user flathub "
            "org.audiveris.audiveris` or set audiveris_command in settings.",
        )

    def check_available(self) -> OMRAvailability:
        cmd, detail = self.resolve_command()
        return OMRAvailability(
            engine=self.name,
            available=cmd is not None,
            command=cmd,
            detail=detail,
        )

    def run(
        self,
        input_paths: list[Path],
        work_dir: Path,
        timeout_seconds: int = 600,
        log_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> OMRResult:
        if not input_paths:
            raise OMRError("Audiveris received no input files.", engine=self.name)

        base_cmd, detail = self.resolve_command()
        if base_cmd is None:
            raise OMRError(detail, engine=self.name)

        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir = work_dir / "audiveris_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Stage inputs inside work_dir so Flatpak filesystem grants cover both input & output.
        staged_inputs: list[Path] = []
        input_stage = work_dir / "audiveris_in"
        input_stage.mkdir(parents=True, exist_ok=True)
        for src in input_paths:
            src = Path(src)
            if not src.exists():
                raise OMRError(f"Input file not found for Audiveris: {src}", engine=self.name)
            dst = input_stage / src.name
            if dst.exists():
                dst = input_stage / f"{uuid.uuid4().hex[:6]}_{src.name}"
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            staged_inputs.append(dst)

        # Verify whether we need a dynamic Flatpak --filesystem override for work_dir.
        cmd = list(base_cmd)
        if _is_flatpak_cmd(cmd):
            # Audiveris Flatpak defaults to xdg-documents/xdg-pictures only;
            # grant scoped access to this job's work_dir.
            cmd = [cmd[0], cmd[1], f"--filesystem={work_dir.resolve()}"] + cmd[2:]

        # Exact verified Audiveris -help flags:
        #   -batch -transcribe -export -force -output <output-folder> -- [INPUT_FILES]
        cmd.extend(
            [
                "-batch",
                "-transcribe",
                "-export",
                "-force",
                "-output",
                str(out_dir.resolve()),
                "--",
            ]
        )
        cmd.extend(str(p.resolve()) for p in staged_inputs)

        logs, elapsed = run_subprocess(
            engine=self.name,
            command=cmd,
            cwd=work_dir,
            timeout_seconds=timeout_seconds,
            log_callback=log_callback,
            cancel_event=cancel_event,
        )

        outputs = _discover_musicxml_outputs(out_dir)
        if not outputs:
            raise OMRError(
                f"Audiveris completed successfully but exported no MusicXML/.mxl file in {out_dir}.",
                engine=self.name,
                command=cmd,
                logs=logs,
            )

        warnings: list[WarningItem] = []
        if len(outputs) > 1:
            names = ", ".join(p.name for p in outputs)
            warnings.append(
                WarningItem(
                    code="multiple_movements_detected",
                    message=(
                        f"Audiveris exported {len(outputs)} MusicXML files ({names}). "
                        f"Selected '{outputs[0].name}' for MIDI conversion; other movement files "
                        "can be converted separately."
                    ),
                    severity="warning",
                )
            )

        return OMRResult(
            engine=self.name,
            musicxml_path=outputs[0],
            command=cmd,
            logs=logs,
            elapsed_seconds=elapsed,
            warnings=warnings,
        )

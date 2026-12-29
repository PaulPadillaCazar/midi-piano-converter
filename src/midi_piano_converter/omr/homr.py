"""Adapter for the local `homr` vision-transformer OMR engine."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Callable

from ..config import AppConfig
from ..models import WarningItem
from .base import OMRAdapter, OMRAvailability, OMRError, OMRResult, run_subprocess


def _repo_homr_bin() -> Path | None:
    """Locate .venv-homr/bin/homr relative to the repository root or cwd."""
    candidates = [
        Path(__file__).resolve().parents[3] / ".venv-homr" / "bin" / "homr",
        Path.cwd() / ".venv-homr" / "bin" / "homr",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


class HomrAdapter(OMRAdapter):
    """Subprocess adapter for `homr` (images only; CPU/GPU selected by installed extra)."""

    name = "homr"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def resolve_command(self) -> tuple[list[str] | None, str]:
        if self.config.homr_command:
            cmd = list(self.config.homr_command)
            exe = cmd[0]
            if Path(exe).exists() or shutil.which(exe):
                return cmd, f"Configured command: {' '.join(cmd)}"
            return None, f"Configured homr command not found: {' '.join(cmd)}"

        local_bin = _repo_homr_bin()
        if local_bin is not None:
            return [str(local_bin)], f"Found isolated venv binary: {local_bin}"

        found = shutil.which("homr")
        if found:
            return [found], f"Found on PATH: {found}"

        return (
            None,
            "homr not found. Install in an isolated Python 3.12 venv (.venv-homr) "
            "via `uv pip install 'homr[cpu]'` or set homr_command in settings.",
        )

    def check_available(self) -> OMRAvailability:
        cmd, detail = self.resolve_command()
        if cmd is not None:
            device_note = (
                "device=cpu (homr[cpu])"
                if self.config.homr_device == "cpu"
                else "device=gpu (requires homr[cuda] installed in the homr venv)"
            )
            detail = f"{detail}; {device_note}"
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
            raise OMRError("homr received no input image paths.", engine=self.name)

        base_cmd, detail = self.resolve_command()
        if base_cmd is None:
            raise OMRError(detail, engine=self.name)

        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[WarningItem] = []
        if self.config.homr_device == "gpu":
            warnings.append(
                WarningItem(
                    code="homr_gpu_note",
                    message=(
                        "homr GPU selection is controlled by the installed wheel "
                        "(homr[cuda] vs homr[cpu]); no runtime --use-gpu flag exists in homr 1.0."
                    ),
                    severity="info",
                )
            )

        # Stage images cleanly into work_dir so homr writes MusicXML outputs locally.
        staged_images: list[Path] = []
        for idx, src in enumerate(input_paths, start=1):
            src = Path(src)
            if not src.exists():
                raise OMRError(f"Input image not found for homr: {src}", engine=self.name)
            suffix = src.suffix.lower() or ".png"
            dst = work_dir / f"page_{idx:03d}{suffix}"
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            staged_images.append(dst)

        # Verified `homr --help` interface: positional image paths only.
        # Output is written next to the staged image(s): <stem>.musicxml or merged_<first_stem>.musicxml.
        cmd = list(base_cmd) + [str(p) for p in staged_images]
        logs, elapsed = run_subprocess(
            engine=self.name,
            command=cmd,
            cwd=work_dir,
            timeout_seconds=timeout_seconds,
            log_callback=log_callback,
            cancel_event=cancel_event,
        )

        first_stem = staged_images[0].stem
        candidates: list[Path] = []
        if len(staged_images) > 1:
            merged = work_dir / f"merged_{first_stem}.musicxml"
            if merged.exists():
                candidates.append(merged)
        single = work_dir / f"{first_stem}.musicxml"
        if single.exists():
            candidates.append(single)

        if not candidates:
            found = sorted(
                list(work_dir.glob("*.musicxml")) + list(work_dir.glob("*.xml")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            candidates.extend(found)

        if not candidates:
            raise OMRError(
                f"homr completed successfully but no MusicXML output was found in {work_dir}.",
                engine=self.name,
                command=cmd,
                logs=logs,
            )

        return OMRResult(
            engine=self.name,
            musicxml_path=candidates[0],
            command=cmd,
            logs=logs,
            elapsed_seconds=elapsed,
            warnings=warnings,
        )

"""Shared adapter interface and subprocess runner for local OMR engines."""

from __future__ import annotations

import codecs
import os
import selectors
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from ..models import WarningItem


class OMRError(RuntimeError):
    """Raised when an OMR engine fails."""

    def __init__(
        self,
        message: str,
        engine: str,
        command: list[str] | None = None,
        returncode: int | None = None,
        logs: str = "",
    ) -> None:
        super().__init__(message)
        self.engine = engine
        self.command = command or []
        self.returncode = returncode
        self.logs = logs


class OMRTimeoutError(OMRError):
    """Raised when an OMR engine exceeds its configured timeout."""


class OMRCancelledError(OMRError):
    """Raised when an OMR run is cancelled by the user."""


@dataclass
class OMRAvailability:
    engine: str
    available: bool
    command: list[str] | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class OMRResult:
    engine: str
    musicxml_path: Path
    command: list[str]
    logs: str
    elapsed_seconds: float
    warnings: list[WarningItem] = field(default_factory=list)


def _tail(text: str, max_lines: int = 25) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "(no output)"
    return "\n".join(lines[-max_lines:])


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        proc.wait(timeout=5)


def run_subprocess(
    engine: str,
    command: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_seconds: int = 600,
    log_callback: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, float]:
    """Run an OMR subprocess with unbuffered streaming logs, timeout, and cancellation."""
    start = time.perf_counter()
    lines: list[str] = []

    def _emit(line: str) -> None:
        lines.append(line)
        if log_callback is not None:
            log_callback(line)

    _emit(f"[{engine}] $ {' '.join(command)}")

    merged_env = os.environ.copy()
    merged_env.setdefault("PYTHONUNBUFFERED", "1")
    if env:
        merged_env.update(env)

    try:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )
    except OSError as exc:
        raise OMRError(
            f"Failed to start {engine}: {exc}",
            engine=engine,
            command=command,
            logs="\n".join(lines),
        ) from exc

    deadline = time.monotonic() + timeout_seconds
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""

    def _drain_text(chunk_text: str, final: bool = False) -> None:
        nonlocal pending
        pending += chunk_text
        # Emit completed lines split on either '\n' or '\r' (for progress updates).
        while True:
            idx_n = pending.find("\n")
            idx_r = pending.find("\r")
            candidates = [i for i in (idx_n, idx_r) if i >= 0]
            if not candidates:
                break
            idx = min(candidates)
            line = pending[:idx]
            pending = pending[idx + 1 :]
            if line.strip():
                _emit(line)
        if final and pending.strip():
            _emit(pending)
            pending = ""

    try:
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_group(proc)
                    _drain_text(decoder.decode(b"", final=True), final=True)
                    logs = "\n".join(lines)
                    raise OMRCancelledError(
                        "Conversion cancelled by user.",
                        engine=engine,
                        command=command,
                        logs=logs,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                events = sel.select(timeout=min(0.25, remaining))
                if events:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        _drain_text(decoder.decode(b"", final=True), final=True)
                        break
                    _drain_text(decoder.decode(chunk, final=False), final=False)
                elif proc.poll() is not None:
                    while True:
                        chunk = os.read(fd, 4096)
                        if not chunk:
                            break
                        _drain_text(decoder.decode(chunk, final=False), final=False)
                    _drain_text(decoder.decode(b"", final=True), final=True)
                    break
        finally:
            sel.close()
        returncode = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except OMRCancelledError:
        raise
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        _terminate_process_group(proc)
        _drain_text(decoder.decode(b"", final=True), final=True)
        logs = "\n".join(lines)
        raise OMRTimeoutError(
            f"{engine} timed out after {timeout_seconds}s.\nLast output:\n{_tail(logs)}",
            engine=engine,
            command=command,
            logs=logs,
        ) from exc
    finally:
        proc.stdout.close()

    elapsed = time.perf_counter() - start
    logs = "\n".join(lines)
    if returncode != 0:
        raise OMRError(
            f"{engine} exited with code {returncode}.\nLast output:\n{_tail(logs)}",
            engine=engine,
            command=command,
            returncode=returncode,
            logs=logs,
        )
    return logs, elapsed


class OMRAdapter(ABC):
    """Abstract adapter interface implemented by every local OMR engine."""

    name: str

    @abstractmethod
    def check_available(self) -> OMRAvailability:
        """Report whether this OMR engine is installed and runnable."""

    @abstractmethod
    def run(
        self,
        input_paths: list[Path],
        work_dir: Path,
        timeout_seconds: int = 600,
        log_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> OMRResult:
        """Convert input PDF or page images to a MusicXML/MXL file inside work_dir."""

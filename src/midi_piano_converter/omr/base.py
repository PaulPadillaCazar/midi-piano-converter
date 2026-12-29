"""Shared adapter interface and subprocess runner for local OMR engines."""

from __future__ import annotations

import os
import signal
import subprocess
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


def run_subprocess(
    engine: str,
    command: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_seconds: int = 600,
    log_callback: Callable[[str], None] | None = None,
) -> tuple[str, float]:
    """Run an OMR subprocess with streaming log capture and strict timeout handling."""
    start = time.perf_counter()
    lines: list[str] = []

    def _emit(line: str) -> None:
        lines.append(line)
        if log_callback is not None:
            log_callback(line)

    _emit(f"[{engine}] $ {' '.join(command)}")

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    try:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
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
    try:
        # Read output in a way that respects timeout even if the process hangs silently.
        import selectors

        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                events = sel.select(timeout=min(0.5, remaining))
                if events:
                    line = proc.stdout.readline()
                    if line == "":
                        break
                    _emit(line.rstrip("\r\n"))
                elif proc.poll() is not None:
                    # Drain any remaining buffered lines.
                    for rem_line in proc.stdout:
                        _emit(rem_line.rstrip("\r\n"))
                    break
        finally:
            sel.close()
        returncode = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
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
    ) -> OMRResult:
        """Convert input PDF or page images to a MusicXML/MXL file inside work_dir."""

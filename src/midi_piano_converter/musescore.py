"""Auto-detection and launching for MuseScore (binary, Flatpak, AppImage, or custom path)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import AppConfig

MUSESCORE_FLATPAK_ID = "org.musescore.MuseScore"
_NATIVE_BINARIES = ("mscore4", "musescore4", "mscore4portable", "mscore", "musescore")


@dataclass
class MuseScoreStatus:
    available: bool
    command: list[str] | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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


def _find_appimage() -> Path | None:
    search_dirs = [Path.home() / "Applications", Path.home() / ".local" / "bin"]
    candidates: list[Path] = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        for entry in d.iterdir():
            lower = entry.name.lower()
            if "musescore" in lower and lower.endswith(".appimage") and entry.is_file():
                candidates.append(entry)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def detect_musescore(config: AppConfig | None = None) -> MuseScoreStatus:
    """Locate MuseScore via config override, PATH binary, Flatpak, or AppImage."""
    cfg = config or AppConfig()

    if cfg.musescore_command:
        cmd = list(cfg.musescore_command)
        exe = cmd[0]
        if Path(exe).exists() or shutil.which(exe):
            return MuseScoreStatus(
                available=True,
                command=cmd,
                detail=f"Configured command: {' '.join(cmd)}",
            )
        return MuseScoreStatus(
            available=False,
            command=None,
            detail=f"Configured MuseScore command not found: {' '.join(cmd)}",
        )

    for name in _NATIVE_BINARIES:
        found = shutil.which(name)
        if found:
            return MuseScoreStatus(
                available=True,
                command=[found],
                detail=f"Found on PATH: {found}",
            )

    if _flatpak_installed(MUSESCORE_FLATPAK_ID):
        return MuseScoreStatus(
            available=True,
            command=["flatpak", "run", MUSESCORE_FLATPAK_ID],
            detail=f"Found Flatpak: {MUSESCORE_FLATPAK_ID}",
        )

    appimage = _find_appimage()
    if appimage is not None:
        return MuseScoreStatus(
            available=True,
            command=[str(appimage)],
            detail=f"Found AppImage: {appimage}",
        )

    return MuseScoreStatus(
        available=False,
        command=None,
        detail=(
            "MuseScore not found. Install via `flatpak install --user flathub "
            "org.musescore.MuseScore`, place an AppImage in ~/Applications, or set the "
            "path in Settings."
        ),
    )


def build_launch_command(musicxml_path: Path, config: AppConfig | None = None) -> list[str]:
    """Construct the command to open a MusicXML file in MuseScore."""
    musicxml_path = Path(musicxml_path).resolve()
    status = detect_musescore(config)
    if not status.available or status.command is None:
        raise RuntimeError(status.detail)

    cmd = list(status.command)
    if _is_flatpak_cmd(cmd):
        cmd = [cmd[0], cmd[1], f"--filesystem={musicxml_path.parent}"] + cmd[2:]
    cmd.append(str(musicxml_path))
    return cmd


def launch_musescore(musicxml_path: Path, config: AppConfig | None = None) -> list[str]:
    """Launch MuseScore detached to open the given MusicXML file."""
    musicxml_path = Path(musicxml_path)
    if not musicxml_path.exists():
        raise FileNotFoundError(f"MusicXML file not found: {musicxml_path}")

    cmd = build_launch_command(musicxml_path, config=config)
    subprocess.Popen(
        cmd,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cmd

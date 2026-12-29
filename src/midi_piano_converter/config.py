"""Persistent local configuration for engine paths, device preference, and defaults."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


def default_config_path() -> Path:
    """Return the XDG config path for midi-piano-converter."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "midi-piano-converter" / "config.json"


@dataclass
class AppConfig:
    audiveris_command: list[str] | None = None
    homr_command: list[str] | None = None
    homr_device: Literal["cpu", "gpu"] = "cpu"
    musescore_command: list[str] | None = None
    default_output_dir: str = field(
        default_factory=lambda: str(Path.home() / "Music" / "midi-piano-converter")
    )
    pianoflow_url: str = ""
    omr_timeout_seconds: int = 600
    pdf_dpi: int = 250
    max_image_dimension: int = 2400

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_config(path: Path | None = None) -> AppConfig:
    """Load AppConfig from disk, returning defaults if missing."""
    cfg_path = Path(path) if path is not None else default_config_path()
    if not cfg_path.exists():
        return AppConfig()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return AppConfig()

    def _opt_cmd(val: object) -> list[str] | None:
        if val is None:
            return None
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            return list(val)
        return None

    device = raw.get("homr_device", "cpu")
    if device not in ("cpu", "gpu"):
        device = "cpu"

    return AppConfig(
        audiveris_command=_opt_cmd(raw.get("audiveris_command")),
        homr_command=_opt_cmd(raw.get("homr_command")),
        homr_device=device,
        musescore_command=_opt_cmd(raw.get("musescore_command")),
        default_output_dir=str(
            raw.get("default_output_dir") or (Path.home() / "Music" / "midi-piano-converter")
        ),
        pianoflow_url=str(raw.get("pianoflow_url") or "").strip(),
        omr_timeout_seconds=int(raw.get("omr_timeout_seconds", 600)),
        pdf_dpi=int(raw.get("pdf_dpi", 250)),
        max_image_dimension=int(raw.get("max_image_dimension", 2400)),
    )


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist AppConfig to JSON on disk."""
    cfg_path = Path(path) if path is not None else default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    return cfg_path

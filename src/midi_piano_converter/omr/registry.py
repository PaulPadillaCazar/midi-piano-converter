"""Pluggable OMR adapter registry and input-type routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import AppConfig
from ..models import WarningItem
from ..preprocess import inspect_pdf
from .audiveris import AudiverisAdapter
from .base import OMRAdapter, OMRAvailability
from .homr import HomrAdapter

MUSICXML_EXTS = {".musicxml", ".xml", ".mxl"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class RouteDecision:
    input_path: Path
    input_mode: str  # "musicxml", "clean_pdf", "scanned_pdf", "photo"
    engine: str  # "musicxml-direct", "audiveris", "homr", or custom registered adapter name
    needs_pdf_rasterize: bool
    needs_image_preprocess: bool
    enable_perspective: bool
    warnings: list[WarningItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class OMRRegistry:
    """Registry mapping engine names to OMRAdapter instances."""

    def __init__(self) -> None:
        self._adapters: dict[str, OMRAdapter] = {}

    def register(self, adapter: OMRAdapter) -> None:
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> OMRAdapter:
        if name not in self._adapters:
            known = ", ".join(sorted(self._adapters)) or "(none)"
            raise KeyError(f"Unknown OMR engine '{name}'. Registered engines: {known}")
        return self._adapters[name]

    def list_names(self) -> list[str]:
        return sorted(self._adapters)

    def check_all(self) -> dict[str, OMRAvailability]:
        return {name: adapter.check_available() for name, adapter in self._adapters.items()}


def default_registry(config: AppConfig | None = None) -> OMRRegistry:
    cfg = config or AppConfig()
    registry = OMRRegistry()
    registry.register(AudiverisAdapter(config=cfg))
    registry.register(HomrAdapter(config=cfg))
    return registry


def resolve_route(
    input_path: Path,
    input_mode: str = "auto",
    engine: str = "auto",
) -> RouteDecision:
    """Determine input classification, preprocessing steps, and target OMR engine."""
    input_path = Path(input_path)
    ext = input_path.suffix.lower()
    warnings: list[WarningItem] = []
    notes: list[str] = []

    if input_mode == "musicxml" or (input_mode == "auto" and ext in MUSICXML_EXTS):
        return RouteDecision(
            input_path=input_path,
            input_mode="musicxml",
            engine="musicxml-direct",
            needs_pdf_rasterize=False,
            needs_image_preprocess=False,
            enable_perspective=False,
            warnings=warnings,
            notes=["MusicXML input detected; bypassing OMR."],
        )

    if input_mode in ("clean_pdf", "scanned_pdf") or (input_mode == "auto" and ext in PDF_EXTS):
        resolved_mode = input_mode
        if resolved_mode == "auto":
            inspection = inspect_pdf(input_path)
            resolved_mode = inspection.classification
            notes.append(f"PDF auto-classification: {resolved_mode} ({inspection.reason})")

        if engine == "auto":
            chosen_engine = "audiveris" if resolved_mode == "clean_pdf" else "homr"
        else:
            chosen_engine = engine

        if chosen_engine == "homr":
            # homr requires rasterized PNG/JPG page images, never PDF directly.
            return RouteDecision(
                input_path=input_path,
                input_mode=resolved_mode,
                engine=chosen_engine,
                needs_pdf_rasterize=True,
                needs_image_preprocess=True,
                enable_perspective=False,
                warnings=warnings,
                notes=notes,
            )

        return RouteDecision(
            input_path=input_path,
            input_mode=resolved_mode,
            engine=chosen_engine,
            needs_pdf_rasterize=False,
            needs_image_preprocess=False,
            enable_perspective=False,
            warnings=warnings,
            notes=notes,
        )

    if input_mode == "photo" or (input_mode == "auto" and ext in IMAGE_EXTS):
        chosen_engine = "homr" if engine == "auto" else engine
        return RouteDecision(
            input_path=input_path,
            input_mode="photo",
            engine=chosen_engine,
            needs_pdf_rasterize=False,
            needs_image_preprocess=True,
            enable_perspective=True,
            warnings=warnings,
            notes=["Image/photo input detected; applying gentle sheet normalization before OMR."],
        )

    supported = sorted(MUSICXML_EXTS | PDF_EXTS | IMAGE_EXTS)
    raise ValueError(
        f"Unsupported input file type '{ext}' for {input_path}. "
        f"Supported extensions: {', '.join(supported)}"
    )

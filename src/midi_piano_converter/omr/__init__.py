"""Pluggable local OMR adapter interface and engine implementations."""

from .audiveris import AudiverisAdapter
from .base import (
    OMRAdapter,
    OMRAvailability,
    OMRCancelledError,
    OMRError,
    OMRResult,
    OMRTimeoutError,
    run_subprocess,
)
from .homr import HomrAdapter
from .registry import (
    IMAGE_EXTS,
    MUSICXML_EXTS,
    PDF_EXTS,
    OMRRegistry,
    RouteDecision,
    default_registry,
    resolve_route,
)

__all__ = [
    "IMAGE_EXTS",
    "MUSICXML_EXTS",
    "PDF_EXTS",
    "AudiverisAdapter",
    "HomrAdapter",
    "OMRAdapter",
    "OMRAvailability",
    "OMRCancelledError",
    "OMRError",
    "OMRRegistry",
    "OMRResult",
    "OMRTimeoutError",
    "RouteDecision",
    "default_registry",
    "resolve_route",
    "run_subprocess",
]

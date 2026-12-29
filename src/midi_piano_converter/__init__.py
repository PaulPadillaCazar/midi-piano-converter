"""Local Linux piano sheet music to synchronized RH/LH MIDI converter."""

from .config import AppConfig, default_config_path, load_config, save_config
from .models import (
    ExportArtifacts,
    JobOptions,
    KeySigEvent,
    NoteEvent,
    ParsedScore,
    PedalEvent,
    RunSummary,
    StaffInfo,
    StaffMapping,
    TempoEvent,
    TimeSigEvent,
    Timeline,
    WarningItem,
)
from .musescore import MuseScoreStatus, detect_musescore, launch_musescore
from .omr import OMRAdapter, OMRRegistry, default_registry, resolve_route
from .pipeline import convert_input, convert_musicxml, inspect_musicxml

__all__ = [
    "__version__",
    "AppConfig",
    "ExportArtifacts",
    "JobOptions",
    "KeySigEvent",
    "MuseScoreStatus",
    "NoteEvent",
    "OMRAdapter",
    "OMRRegistry",
    "ParsedScore",
    "PedalEvent",
    "RunSummary",
    "StaffInfo",
    "StaffMapping",
    "TempoEvent",
    "TimeSigEvent",
    "Timeline",
    "WarningItem",
    "convert_input",
    "convert_musicxml",
    "default_config_path",
    "default_registry",
    "detect_musescore",
    "inspect_musicxml",
    "launch_musescore",
    "load_config",
    "resolve_route",
    "save_config",
]

__version__ = "0.1.0"

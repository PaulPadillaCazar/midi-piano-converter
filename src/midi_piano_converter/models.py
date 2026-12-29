"""Data models for symbolic MusicXML parsing and MIDI export."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    return value


@dataclass
class WarningItem:
    code: str
    message: str
    severity: Literal["info", "warning"] = "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StaffInfo:
    staff_index: int  # 1-based index for user-facing display & overrides
    staff_id: str
    part_id: str
    part_name: str
    clef: str
    measure_count: int
    note_count: int
    pitch_min: int | None
    pitch_max: int | None
    is_part_staff: bool
    staff_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StaffMapping:
    rh_staves: list[int] = field(default_factory=list)
    lh_staves: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NoteEvent:
    start_ql: float
    end_ql: float
    pitch: int
    velocity: int
    staff_index: int
    hand: Literal["RH", "LH"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PedalEvent:
    offset_ql: float
    value: int  # 127 = down, 0 = up
    staff_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TempoEvent:
    offset_ql: float
    bpm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TimeSigEvent:
    offset_ql: float
    numerator: int
    denominator: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KeySigEvent:
    offset_ql: float
    key_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Timeline:
    tempos: list[TempoEvent]
    time_signatures: list[TimeSigEvent]
    key_signatures: list[KeySigEvent]
    total_ql: float
    measure_count: int

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))


@dataclass
class ParsedScore:
    source_path: Path
    staves: list[StaffInfo]
    default_mapping: StaffMapping
    timeline: Timeline
    has_dynamics: bool
    has_pedal: bool
    has_repeats: bool
    warnings: list[WarningItem]
    score_obj: Any = field(repr=False)
    raw_score_obj: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "source_path": str(self.source_path),
            "staves": [s.to_dict() for s in self.staves],
            "default_mapping": self.default_mapping.to_dict(),
            "timeline": self.timeline.to_dict(),
            "has_dynamics": self.has_dynamics,
            "has_pedal": self.has_pedal,
            "has_repeats": self.has_repeats,
            "warnings": [w.to_dict() for w in self.warnings],
        }
        return data


@dataclass
class JobOptions:
    output_dir: Path
    song_name: str | None = None
    expand_repeats: bool = True
    include_expression: bool = False
    neutral_velocity: int = 80
    export_multitrack: bool = True
    auto_fingering: bool = False
    staff_mapping: StaffMapping | None = None
    single_staff_fallback: Literal["none", "heuristic"] = "none"
    ticks_per_beat: int = 480
    engine: str = "auto"
    input_mode: Literal["auto", "musicxml", "clean_pdf", "scanned_pdf", "photo"] = "auto"
    preprocess_images: bool = True
    pdf_dpi: int = 250
    max_image_dimension: int = 2400
    omr_timeout_seconds: int = 600


@dataclass
class ExportArtifacts:
    musicxml_path: Path
    rh_midi: Path
    lh_midi: Path
    both_midi: Path
    multitrack_midi: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))


@dataclass
class RunSummary:
    engine: str
    input_path: Path
    artifacts: ExportArtifacts
    detected_key: str
    detected_time_signature: str
    detected_tempo_bpm: float
    staff_count: int
    staves: list[StaffInfo]
    applied_mapping: StaffMapping
    measure_count: int
    rh_note_count: int
    lh_note_count: int
    total_duration_ql: float
    has_dynamics: bool
    has_pedal: bool
    expanded_repeats: bool
    include_expression: bool
    warnings: list[WarningItem]
    elapsed_seconds: float
    logs: str = ""
    input_mode: str = "musicxml"
    fingerings_added: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "input_path": str(self.input_path),
            "input_mode": self.input_mode,
            "artifacts": self.artifacts.to_dict(),
            "detected_key": self.detected_key,
            "detected_time_signature": self.detected_time_signature,
            "detected_tempo_bpm": self.detected_tempo_bpm,
            "staff_count": self.staff_count,
            "staves": [s.to_dict() for s in self.staves],
            "applied_mapping": self.applied_mapping.to_dict(),
            "measure_count": self.measure_count,
            "rh_note_count": self.rh_note_count,
            "lh_note_count": self.lh_note_count,
            "total_duration_ql": self.total_duration_ql,
            "has_dynamics": self.has_dynamics,
            "has_pedal": self.has_pedal,
            "expanded_repeats": self.expanded_repeats,
            "include_expression": self.include_expression,
            "fingerings_added": self.fingerings_added,
            "warnings": [w.to_dict() for w in self.warnings],
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "logs": self.logs,
        }

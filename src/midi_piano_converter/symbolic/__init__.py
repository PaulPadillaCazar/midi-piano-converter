"""Symbolic MusicXML parsing, hand separation, and synchronized MIDI export."""

from .fingering import (
    FingeringNote,
    annotate_musicxml_with_fingerings,
    assign_hand_fingerings,
)
from .midi_export import export_midis, ql_to_tick
from .parser import ensure_uncompressed_musicxml, load_musicxml
from .splitter import split_score

__all__ = [
    "FingeringNote",
    "annotate_musicxml_with_fingerings",
    "assign_hand_fingerings",
    "ensure_uncompressed_musicxml",
    "export_midis",
    "load_musicxml",
    "ql_to_tick",
    "split_score",
]

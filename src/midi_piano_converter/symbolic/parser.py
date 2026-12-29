"""MusicXML / MXL loading, repeat expansion, staff discovery, and timeline extraction."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from music21 import (
    bar,
    clef,
    converter,
    dynamics,
    expressions,
    key,
    layout,
    meter,
    repeat,
    spanner,
    stream,
    tempo,
)

from ..models import (
    KeySigEvent,
    ParsedScore,
    StaffInfo,
    StaffMapping,
    TempoEvent,
    TimeSigEvent,
    Timeline,
    WarningItem,
)

# Verified mido key signature strings indexed by circle-of-fifths sharps (-7..+7).
_MAJOR_KEYS: dict[int, str] = {
    -7: "Cb",
    -6: "Gb",
    -5: "Db",
    -4: "Ab",
    -3: "Eb",
    -2: "Bb",
    -1: "F",
    0: "C",
    1: "G",
    2: "D",
    3: "A",
    4: "E",
    5: "B",
    6: "F#",
    7: "C#",
}

_MINOR_KEYS: dict[int, str] = {
    -7: "Abm",
    -6: "Ebm",
    -5: "Bbm",
    -4: "Fm",
    -3: "Cm",
    -2: "Gm",
    -1: "Dm",
    0: "Am",
    1: "Em",
    2: "Bm",
    3: "F#m",
    4: "C#m",
    5: "G#m",
    6: "D#m",
    7: "A#m",
}


def key_obj_to_mido_name(ks: key.KeySignature | key.Key) -> str:
    """Convert a music21 Key or KeySignature to a valid mido key_signature string."""
    sharps = max(-7, min(7, int(ks.sharps)))
    mode = getattr(ks, "mode", None)
    if isinstance(mode, str) and mode.lower() == "minor":
        return _MINOR_KEYS[sharps]
    return _MAJOR_KEYS[sharps]


def _extract_mxl_bytes(mxl_path: Path) -> bytes:
    """Extract the root MusicXML document bytes from a compressed .mxl archive."""
    with zipfile.ZipFile(mxl_path, "r") as zf:
        names = zf.namelist()
        rootfile_path: str | None = None
        if "META-INF/container.xml" in names:
            container_data = zf.read("META-INF/container.xml")
            root = ET.fromstring(container_data)
            for elem in root.iter():
                if elem.tag.endswith("rootfile"):
                    full_path = elem.attrib.get("full-path")
                    if full_path and full_path in names:
                        rootfile_path = full_path
                        break
        if rootfile_path is None:
            for name in names:
                lower = name.lower()
                if not name.startswith("META-INF/") and (
                    lower.endswith(".musicxml") or lower.endswith(".xml")
                ):
                    rootfile_path = name
                    break
        if rootfile_path is None:
            raise ValueError(f"No MusicXML document found inside MXL archive: {mxl_path}")
        return zf.read(rootfile_path)


def ensure_uncompressed_musicxml(input_path: Path, dest_musicxml: Path) -> Path:
    """Copy uncompressed MusicXML or extract .mxl to dest_musicxml."""
    input_path = Path(input_path)
    dest_musicxml = Path(dest_musicxml)
    dest_musicxml.parent.mkdir(parents=True, exist_ok=True)

    suffix = input_path.suffix.lower()
    if suffix == ".mxl":
        xml_bytes = _extract_mxl_bytes(input_path)
        dest_musicxml.write_bytes(xml_bytes)
    elif input_path.resolve() != dest_musicxml.resolve():
        shutil.copy2(input_path, dest_musicxml)
    return dest_musicxml


def _format_clef(part: stream.Part) -> str:
    clefs = list(part.recurse().getElementsByClass(clef.Clef))
    if not clefs:
        return "Unknown"
    c = clefs[0]
    sign = getattr(c, "sign", None)
    if isinstance(c, clef.TrebleClef):
        return "Treble"
    if isinstance(c, clef.BassClef):
        return "Bass"
    if isinstance(c, clef.AltoClef):
        return "Alto"
    if isinstance(c, clef.TenorClef):
        return "Tenor"
    if sign:
        return str(sign)
    return c.__class__.__name__


def _detect_repeats(score: stream.Score) -> bool:
    for elem in score.recurse().getElementsByClass((bar.Repeat, spanner.RepeatBracket)):
        if isinstance(elem, spanner.RepeatBracket):
            return True
        if isinstance(elem, bar.Repeat) and elem.direction in ("start", "end"):
            return True
    return False


def _detect_pedal_in_raw_xml(xml_path: Path) -> bool:
    """Fallback check for <pedal> elements in uncompressed or .mxl MusicXML."""
    try:
        if xml_path.suffix.lower() == ".mxl":
            data = _extract_mxl_bytes(xml_path)
        else:
            data = xml_path.read_bytes()
        root = ET.fromstring(data)
        for elem in root.iter():
            tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
            if tag == "pedal":
                return True
    except Exception:
        return False
    return False


def _detect_pedal_in_score(score: stream.Score) -> bool:
    pedal_classes: list[type[Any]] = []
    for cls_name in ("PedalMark", "PedalBounce", "PedalObject"):
        cls = getattr(expressions, cls_name, None)
        if cls is not None:
            pedal_classes.append(cls)
    if pedal_classes:
        if any(True for _ in score.recurse().getElementsByClass(tuple(pedal_classes))):
            return True
    # Also check spanners / PedalMark subclasses in spanner module if any
    from music21 import spanner

    for cls_name in ("PedalMark",):
        cls = getattr(spanner, cls_name, None)
        if cls is not None and any(True for _ in score.recurse().getElementsByClass(cls)):
            return True
    return False


def _extract_staff_groups(score: stream.Score) -> tuple[dict[int, str], list[list[int]]]:
    """Map part id() -> group label, and collect brace/grand-staff groups of part indices."""
    parts = list(score.parts)
    part_id_to_index = {id(p): idx + 1 for idx, p in enumerate(parts)}
    group_map: dict[int, str] = {}
    grand_groups: list[list[int]] = []

    for g_idx, sg in enumerate(score.recurse().getElementsByClass(layout.StaffGroup), start=1):
        indices = [part_id_to_index[id(p)] for p in sg if id(p) in part_id_to_index]
        if not indices:
            continue
        label = getattr(sg, "symbol", None) or f"group-{g_idx}"
        if getattr(sg, "name", None):
            label = f"{sg.name} ({label})"
        for pidx in indices:
            group_map.setdefault(pidx, str(label))
        symbol = (getattr(sg, "symbol", None) or "").lower()
        if symbol == "brace" and len(indices) == 2:
            grand_groups.append(sorted(indices))
    return group_map, grand_groups


def _dedupe_timeline_events(events: list[Any], key_fn: Any) -> list[Any]:
    """Deduplicate events sharing the same offset (rounded to 6 decimals), keeping latest."""
    by_offset: dict[float, Any] = {}
    for ev in events:
        k = key_fn(ev)
        by_offset[k] = ev
    return [by_offset[k] for k in sorted(by_offset)]


def _extract_timeline(
    score: stream.Score,
    warnings: list[WarningItem],
) -> Timeline:
    parts = list(score.parts)
    raw_tempos: list[TempoEvent] = []
    raw_times: list[TimeSigEvent] = []
    raw_keys: list[KeySigEvent] = []

    # Scan full score flattened once; collect across all parts so staff-1 directions apply globally.
    flat = score.flatten()
    for mm in flat.getElementsByClass(tempo.MetronomeMark):
        bpm = mm.getQuarterBPM()
        if bpm is not None and bpm > 0:
            raw_tempos.append(TempoEvent(offset_ql=float(mm.offset), bpm=float(bpm)))

    for ts in flat.getElementsByClass(meter.TimeSignature):
        raw_times.append(
            TimeSigEvent(
                offset_ql=float(ts.offset),
                numerator=int(ts.numerator),
                denominator=int(ts.denominator),
            )
        )

    for ks in flat.getElementsByClass(key.KeySignature):
        raw_keys.append(
            KeySigEvent(
                offset_ql=float(ks.offset),
                key_name=key_obj_to_mido_name(ks),
            )
        )

    tempos = _dedupe_timeline_events(raw_tempos, lambda e: round(e.offset_ql, 6))
    time_signatures = _dedupe_timeline_events(raw_times, lambda e: round(e.offset_ql, 6))
    key_signatures = _dedupe_timeline_events(raw_keys, lambda e: round(e.offset_ql, 6))

    # Deduplicate identical consecutive values so MIDI meta track stays clean.
    def _collapse_consecutive(items: list[Any], eq_fn: Any) -> list[Any]:
        out: list[Any] = []
        for item in items:
            if not out or not eq_fn(out[-1], item):
                out.append(item)
        return out

    tempos = _collapse_consecutive(tempos, lambda a, b: abs(a.bpm - b.bpm) < 1e-6)
    time_signatures = _collapse_consecutive(
        time_signatures,
        lambda a, b: a.numerator == b.numerator and a.denominator == b.denominator,
    )
    key_signatures = _collapse_consecutive(key_signatures, lambda a, b: a.key_name == b.key_name)

    if not tempos:
        tempos = [TempoEvent(offset_ql=0.0, bpm=120.0)]
        warnings.append(
            WarningItem(
                code="default_tempo_used",
                message="No tempo marking found; defaulting to 120 BPM.",
                severity="info",
            )
        )
    elif tempos[0].offset_ql > 0.0:
        tempos.insert(0, TempoEvent(offset_ql=0.0, bpm=tempos[0].bpm))

    if not time_signatures:
        time_signatures = [TimeSigEvent(offset_ql=0.0, numerator=4, denominator=4)]
        warnings.append(
            WarningItem(
                code="default_time_signature_used",
                message="No time signature found; defaulting to 4/4.",
                severity="info",
            )
        )
    elif time_signatures[0].offset_ql > 0.0:
        time_signatures.insert(
            0,
            TimeSigEvent(
                offset_ql=0.0,
                numerator=time_signatures[0].numerator,
                denominator=time_signatures[0].denominator,
            ),
        )

    if not key_signatures:
        key_signatures = [KeySigEvent(offset_ql=0.0, key_name="C")]
    elif key_signatures[0].offset_ql > 0.0:
        key_signatures.insert(0, KeySigEvent(offset_ql=0.0, key_name=key_signatures[0].key_name))

    total_ql = max((float(p.highestTime) for p in parts), default=0.0)
    measure_count = max(
        (len(list(p.getElementsByClass(stream.Measure))) for p in parts),
        default=0,
    )
    return Timeline(
        tempos=tempos,
        time_signatures=time_signatures,
        key_signatures=key_signatures,
        total_ql=total_ql,
        measure_count=measure_count,
    )


def _staff_note_stats(part: stream.Part) -> tuple[int, int | None, int | None]:
    """Compute post-tie-aware note count and MIDI pitch range for a single part."""
    from .splitter import extract_part_notes

    notes = extract_part_notes(part=part, staff_index=1, hand="RH", velocity_fn=lambda _off: 80)
    if not notes:
        return 0, None, None
    pitches = [n.pitch for n in notes]
    return len(notes), min(pitches), max(pitches)


def load_musicxml(input_path: Path, expand_repeats: bool = True) -> ParsedScore:
    """Parse a MusicXML (.musicxml, .xml, .mxl) file into a ParsedScore."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"MusicXML file not found: {input_path}")

    raw_score = converter.parse(str(input_path))
    if not isinstance(raw_score, stream.Score):
        wrapper = stream.Score()
        wrapper.insert(0, raw_score)
        raw_score = wrapper

    warnings: list[WarningItem] = []
    pre_group_map, pre_grand_groups = _extract_staff_groups(raw_score)
    has_repeats = _detect_repeats(raw_score)
    score = raw_score

    if expand_repeats and has_repeats:
        try:
            score = raw_score.expandRepeats()
        except repeat.ExpanderException as exc:
            warnings.append(
                WarningItem(
                    code="repeat_expansion_failed",
                    message=(
                        f"Could not expand repeats ({exc}); using literal linear order instead."
                    ),
                    severity="warning",
                )
            )
            score = raw_score

    parts = list(score.parts)
    if not parts:
        raise ValueError(f"No musical staves found in MusicXML: {input_path}")

    group_map, grand_groups = _extract_staff_groups(score)
    if not group_map and pre_group_map and len(pre_group_map) == len(parts):
        group_map = pre_group_map
    if not grand_groups and pre_grand_groups and len(raw_score.parts) == len(parts):
        grand_groups = pre_grand_groups

    staves: list[StaffInfo] = []
    for idx, part in enumerate(parts, start=1):
        note_count, pitch_min, pitch_max = _staff_note_stats(part)
        measure_count = len(list(part.getElementsByClass(stream.Measure)))
        is_part_staff = isinstance(part, stream.PartStaff)
        part_name = (
            str(part.partName).strip()
            if getattr(part, "partName", None)
            else f"Staff {idx}"
        )
        part_id = str(getattr(part, "id", f"P{idx}"))
        staves.append(
            StaffInfo(
                staff_index=idx,
                staff_id=part_id,
                part_id=part_id,
                part_name=part_name,
                clef=_format_clef(part),
                measure_count=measure_count,
                note_count=note_count,
                pitch_min=pitch_min,
                pitch_max=pitch_max,
                is_part_staff=is_part_staff,
                staff_group=group_map.get(idx),
            )
        )

    if grand_groups:
        first_pair = grand_groups[0]
        default_mapping = StaffMapping(rh_staves=[first_pair[0]], lh_staves=[first_pair[1]])
        if len(staves) > 2:
            warnings.append(
                WarningItem(
                    code="extra_staves_detected",
                    message=(
                        f"Detected {len(staves)} staves; defaulted RH to staff {first_pair[0]} "
                        f"and LH to staff {first_pair[1]}. Override staff mapping if needed."
                    ),
                    severity="warning",
                )
            )
    elif len(staves) == 2:
        default_mapping = StaffMapping(rh_staves=[1], lh_staves=[2])
    elif len(staves) > 2:
        default_mapping = StaffMapping(rh_staves=[1], lh_staves=[2])
        warnings.append(
            WarningItem(
                code="extra_staves_detected",
                message=(
                    f"Detected {len(staves)} staves; defaulted RH to staff 1 and LH to staff 2. "
                    "Override staff mapping if needed."
                ),
                severity="warning",
            )
        )
    else:
        default_mapping = StaffMapping(rh_staves=[1], lh_staves=[])
        warnings.append(
            WarningItem(
                code="single_staff_detected",
                message=(
                    "Only one staff was detected in the MusicXML. Hand separation cannot rely on "
                    "grand-staff structure; enable the heuristic fallback explicitly if you want "
                    "an estimated RH/LH split."
                ),
                severity="warning",
            )
        )

    timeline = _extract_timeline(score, warnings)
    has_dynamics = any(True for _ in score.recurse().getElementsByClass(dynamics.Dynamic))
    has_pedal = _detect_pedal_in_score(score) or _detect_pedal_in_raw_xml(input_path)

    return ParsedScore(
        source_path=input_path,
        staves=staves,
        default_mapping=default_mapping,
        timeline=timeline,
        has_dynamics=has_dynamics,
        has_pedal=has_pedal,
        has_repeats=has_repeats,
        warnings=warnings,
        score_obj=score,
        raw_score_obj=raw_score,
    )

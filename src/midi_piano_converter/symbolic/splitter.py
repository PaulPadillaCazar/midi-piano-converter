"""Staff-based RH/LH separation, tie merging, expression extraction, and single-staff fallback."""

from __future__ import annotations

import statistics
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from music21 import chord, dynamics, expressions, note, stream

from ..models import NoteEvent, ParsedScore, PedalEvent, StaffMapping, WarningItem

DYNAMIC_VELOCITY_MAP: dict[str, int] = {
    "ppp": 20,
    "pp": 33,
    "p": 49,
    "mp": 64,
    "mf": 80,
    "f": 96,
    "ff": 112,
    "fff": 124,
    "fp": 96,
    "sfz": 112,
    "sffz": 120,
    "sf": 108,
    "rfz": 104,
}


@dataclass
class _OpenTie:
    start_ql: float
    end_ql: float
    pitch: int
    velocity: int
    staff_index: int
    voice_id: str | None
    hand: Literal["RH", "LH"]


@dataclass
class _VoicedNote:
    event: NoteEvent
    voice_id: str | None


def _build_dynamic_lookup(
    score: stream.Score,
    neutral_velocity: int,
    include_expression: bool,
) -> tuple[dict[int, Callable[[float], int]], Callable[[float], int]]:
    """Build per-staff and global velocity lookup functions keyed by offset_ql."""
    if not include_expression:
        const_fn: Callable[[float], int] = lambda _off: neutral_velocity
        return {}, const_fn

    global_events: list[tuple[float, int]] = []
    per_staff: dict[int, list[tuple[float, int]]] = {}

    for idx, part in enumerate(score.parts, start=1):
        staff_events: list[tuple[float, int]] = []
        for dyn in part.flatten().getElementsByClass(dynamics.Dynamic):
            val = str(dyn.value).strip().lower()
            vel = DYNAMIC_VELOCITY_MAP.get(val, neutral_velocity)
            ev = (float(dyn.offset), vel)
            staff_events.append(ev)
            global_events.append(ev)
        if staff_events:
            staff_events.sort(key=lambda item: item[0])
            per_staff[idx] = staff_events

    global_events.sort(key=lambda item: item[0])

    def make_fn(events: list[tuple[float, int]], fallback: list[tuple[float, int]]) -> Callable[[float], int]:
        source = events if events else fallback

        def _lookup(offset_ql: float) -> int:
            vel = neutral_velocity
            for off, v in source:
                if off <= offset_ql + 1e-6:
                    vel = v
                else:
                    break
            return vel

        return _lookup

    global_fn = make_fn(global_events, [])
    staff_fns = {
        idx: make_fn(evs, global_events)
        for idx, evs in per_staff.items()
    }
    return staff_fns, global_fn


def _extract_pedal_from_raw_xml(xml_path: Path) -> list[PedalEvent]:
    """Parse MusicXML <direction><direction-type><pedal> directly when needed."""
    from .parser import _extract_mxl_bytes

    try:
        if xml_path.suffix.lower() == ".mxl":
            data = _extract_mxl_bytes(xml_path)
        else:
            data = xml_path.read_bytes()
        root = ET.fromstring(data)
    except Exception:
        return []

    events: list[PedalEvent] = []
    for part in root.findall(".//{*}part"):
        divisions = 1.0
        current_ql = 0.0
        for measure in part.findall("{*}measure"):
            measure_start_ql = current_ql
            cursor_ql = measure_start_ql
            max_ql = measure_start_ql
            for child in measure:
                tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                if tag == "attributes":
                    div_elem = child.find("{*}divisions")
                    if div_elem is not None and div_elem.text:
                        divisions = float(div_elem.text)
                elif tag == "backup":
                    dur = child.find("{*}duration")
                    if dur is not None and dur.text:
                        cursor_ql = max(measure_start_ql, cursor_ql - float(dur.text) / divisions)
                elif tag == "forward":
                    dur = child.find("{*}duration")
                    if dur is not None and dur.text:
                        cursor_ql += float(dur.text) / divisions
                        max_ql = max(max_ql, cursor_ql)
                elif tag == "note":
                    is_chord = child.find("{*}chord") is not None
                    dur = child.find("{*}duration")
                    if not is_chord and dur is not None and dur.text:
                        cursor_ql += float(dur.text) / divisions
                        max_ql = max(max_ql, cursor_ql)
                elif tag == "direction":
                    offset_elem = child.find("{*}offset")
                    offset_ql = 0.0
                    if offset_elem is not None and offset_elem.text:
                        offset_ql = float(offset_elem.text) / divisions
                    staff_elem = child.find("{*}staff")
                    staff_idx = int(staff_elem.text) if staff_elem is not None and staff_elem.text else 1
                    for pedal_elem in child.findall(".//{*}pedal"):
                        ptype = (pedal_elem.attrib.get("type") or "").lower()
                        ev_off = cursor_ql + offset_ql
                        if ptype == "start":
                            events.append(PedalEvent(offset_ql=ev_off, value=127, staff_index=staff_idx))
                        elif ptype == "stop":
                            events.append(PedalEvent(offset_ql=ev_off, value=0, staff_index=staff_idx))
                        elif ptype == "change":
                            events.append(PedalEvent(offset_ql=ev_off, value=0, staff_index=staff_idx))
                            events.append(PedalEvent(offset_ql=ev_off, value=127, staff_index=staff_idx))
            current_ql = max_ql
    events.sort(key=lambda e: (e.offset_ql, e.value))
    return events


def _measure_context(elem: object, part: stream.Part) -> tuple[int | None, float]:
    """Return (measure_number, offset_in_measure_ql) for an element inside a part."""
    try:
        m_num = getattr(elem, "measureNumber", None)
        active = getattr(elem, "activeSite", None)
        if isinstance(active, stream.Measure):
            return int(active.number), float(getattr(elem, "offset", 0.0))
        if isinstance(active, stream.Voice):
            for site in active.sites:
                if isinstance(site, stream.Measure):
                    return int(site.number), float(active.offset) + float(getattr(elem, "offset", 0.0))
        if m_num is not None:
            for m in part.getElementsByClass(stream.Measure):
                if m.number == m_num:
                    return int(m.number), float(elem.getOffsetInHierarchy(part)) - float(m.offset)
    except Exception:
        pass
    return None, 0.0


def _extract_raw_pedal_anchors(raw_score: stream.Score) -> list[tuple[int, float, int, int]]:
    """Extract sustain pedal anchors (measure_number, offset_in_measure_ql, cc_value, staff_index)."""
    anchors: list[tuple[int, float, int, int]] = []
    pedal_mark_cls = getattr(expressions, "PedalMark", None)
    pedal_bounce_cls = getattr(expressions, "PedalBounce", None)

    for idx, part in enumerate(raw_score.parts, start=1):
        if pedal_mark_cls is not None:
            for ped in part.recurse().getElementsByClass(pedal_mark_cls):
                ptype = getattr(ped, "pedalType", None)
                ptype_name = (getattr(ptype, "name", None) or str(ptype or "")).lower()
                # Only translate sustain pedal (ignore una corda / sostenuto for CC64).
                if ptype_name and "sustain" not in ptype_name:
                    continue
                first = ped.getFirst()
                last = ped.getLast()
                if first is not None:
                    m_num, m_off = _measure_context(first, part)
                    if m_num is not None:
                        anchors.append((m_num, max(0.0, m_off), 127, idx))
                if last is not None:
                    m_num, m_off = _measure_context(last, part)
                    if m_num is not None:
                        end_off = max(0.0, m_off + float(getattr(last, "quarterLength", 0.0)))
                        anchors.append((m_num, end_off, 0, idx))

        if pedal_bounce_cls is not None:
            for bounce in part.recurse().getElementsByClass(pedal_bounce_cls):
                m_num, m_off = _measure_context(bounce, part)
                if m_num is not None:
                    anchors.append((m_num, max(0.0, m_off), 0, idx))
                    anchors.append((m_num, max(0.0, m_off), 127, idx))

    return anchors


def _extract_pedal_events(parsed: ParsedScore) -> list[PedalEvent]:
    """Extract sustain pedal events projected onto the target (possibly repeat-expanded) score."""
    target_score: stream.Score = parsed.score_obj
    raw_score: stream.Score = parsed.raw_score_obj if parsed.raw_score_obj is not None else target_score
    events: list[PedalEvent] = []

    anchors = _extract_raw_pedal_anchors(raw_score)
    if anchors:
        # Build measure_number -> list[measure_start_ql] map per part in the target score.
        target_parts = list(target_score.parts)
        for m_num, off_in_m, val, staff_idx in anchors:
            if 1 <= staff_idx <= len(target_parts):
                target_part = target_parts[staff_idx - 1]
            elif target_parts:
                target_part = target_parts[0]
            else:
                continue
            matched = False
            for m in target_part.getElementsByClass(stream.Measure):
                if int(m.number) == m_num:
                    events.append(
                        PedalEvent(
                            offset_ql=float(m.offset) + off_in_m,
                            value=val,
                            staff_index=staff_idx,
                        )
                    )
                    matched = True
            if not matched:
                # Try scanning all parts if repeat expansion altered numbering on that staff.
                for tp in target_parts:
                    for m in tp.getElementsByClass(stream.Measure):
                        if int(m.number) == m_num:
                            events.append(
                                PedalEvent(
                                    offset_ql=float(m.offset) + off_in_m,
                                    value=val,
                                    staff_index=staff_idx,
                                )
                            )
                            matched = True
                    if matched:
                        break

    if not events and parsed.has_pedal:
        xml_events = _extract_pedal_from_raw_xml(parsed.source_path)
        events.extend(xml_events)

    events.sort(key=lambda e: (e.offset_ql, e.value))
    return events


def _voice_key_for_element(elem: note.GeneralNote, part: stream.Part) -> str | None:
    """Resolve the enclosing music21 Voice ID (if any) without losing measure context."""
    for site in elem.sites:
        if isinstance(site, stream.Voice):
            return str(site.id)
    return None


def _iter_part_note_entries(
    part: stream.Part,
) -> list[tuple[float, float, note.GeneralNote, str | None]]:
    """Collect (abs_offset_ql, quarter_length, element, voice_id) across a part."""
    entries: list[tuple[float, float, note.GeneralNote, str | None]] = []
    measures = list(part.getElementsByClass(stream.Measure))
    if measures:
        for m in measures:
            m_off = float(m.offset)
            voices = list(m.getElementsByClass(stream.Voice))
            if voices:
                for v in voices:
                    v_off = m_off + float(v.offset)
                    vid = str(v.id)
                    for el in v.notes:
                        entries.append((v_off + float(el.offset), float(el.quarterLength), el, vid))
                # Also collect any direct notes/chords placed in the measure outside voices
                for el in m.notes:
                    entries.append((m_off + float(el.offset), float(el.quarterLength), el, None))
            else:
                for el in m.notes:
                    entries.append((m_off + float(el.offset), float(el.quarterLength), el, None))
    else:
        for el in part.flatten().notes:
            entries.append((float(el.offset), float(el.quarterLength), el, _voice_key_for_element(el, part)))
    entries.sort(key=lambda item: (item[0], item[3] or ""))
    return entries


def _extract_part_notes_with_voices(
    part: stream.Part,
    staff_index: int,
    hand: Literal["RH", "LH"],
    velocity_fn: Callable[[float], int],
) -> list[_VoicedNote]:
    """Extract tie-merged NoteEvents while preserving voice IDs for single-staff fallback."""
    entries = _iter_part_note_entries(part)
    open_by_voice: dict[tuple[int, str | None, int], _OpenTie] = {}
    emitted: list[_VoicedNote] = []

    def _find_open_tie(voice_id: str | None, pitch_midi: int) -> tuple[int, str | None, int] | None:
        exact = (staff_index, voice_id, pitch_midi)
        if exact in open_by_voice:
            return exact
        # Fallback across measure boundaries if voice IDs differ.
        for key_tuple in list(open_by_voice.keys()):
            if key_tuple[0] == staff_index and key_tuple[2] == pitch_midi:
                return key_tuple
        return None

    for start_ql, ql, el, voice_id in entries:
        is_grace = bool(getattr(el.duration, "isGrace", False))
        dur_ql = 0.125 if is_grace else ql
        if dur_ql <= 0:
            continue
        end_ql = start_ql + dur_ql
        vel = velocity_fn(start_ql)

        sub_items: list[tuple[int, str | None]] = []
        if isinstance(el, note.Note):
            tie_type = el.tie.type if el.tie is not None else None
            sub_items.append((int(el.pitch.midi), tie_type))
        elif isinstance(el, chord.Chord):
            chord_tie = el.tie.type if el.tie is not None else None
            for sub_n in el.notes:
                sub_tie = sub_n.tie.type if sub_n.tie is not None else chord_tie
                sub_items.append((int(sub_n.pitch.midi), sub_tie))
        else:
            continue

        for pitch_midi, tie_type in sub_items:
            if is_grace or tie_type is None:
                emitted.append(
                    _VoicedNote(
                        event=NoteEvent(
                            start_ql=start_ql,
                            end_ql=end_ql,
                            pitch=pitch_midi,
                            velocity=vel,
                            staff_index=staff_index,
                            hand=hand,
                        ),
                        voice_id=voice_id,
                    )
                )
                continue

            if tie_type == "start":
                # Flush any stale open tie on the exact same voice+pitch before starting a new one.
                key_exact = (staff_index, voice_id, pitch_midi)
                stale = open_by_voice.pop(key_exact, None)
                if stale is not None:
                    emitted.append(
                        _VoicedNote(
                            event=NoteEvent(
                                start_ql=stale.start_ql,
                                end_ql=stale.end_ql,
                                pitch=stale.pitch,
                                velocity=stale.velocity,
                                staff_index=stale.staff_index,
                                hand=stale.hand,
                            ),
                            voice_id=stale.voice_id,
                        )
                    )
                open_by_voice[key_exact] = _OpenTie(
                    start_ql=start_ql,
                    end_ql=end_ql,
                    pitch=pitch_midi,
                    velocity=vel,
                    staff_index=staff_index,
                    voice_id=voice_id,
                    hand=hand,
                )
            elif tie_type == "continue":
                found_key = _find_open_tie(voice_id, pitch_midi)
                if found_key is not None:
                    open_by_voice[found_key].end_ql = max(open_by_voice[found_key].end_ql, end_ql)
                else:
                    open_by_voice[(staff_index, voice_id, pitch_midi)] = _OpenTie(
                        start_ql=start_ql,
                        end_ql=end_ql,
                        pitch=pitch_midi,
                        velocity=vel,
                        staff_index=staff_index,
                        voice_id=voice_id,
                        hand=hand,
                    )
            elif tie_type == "stop":
                found_key = _find_open_tie(voice_id, pitch_midi)
                if found_key is not None:
                    chain = open_by_voice.pop(found_key)
                    chain.end_ql = max(chain.end_ql, end_ql)
                    emitted.append(
                        _VoicedNote(
                            event=NoteEvent(
                                start_ql=chain.start_ql,
                                end_ql=chain.end_ql,
                                pitch=chain.pitch,
                                velocity=chain.velocity,
                                staff_index=chain.staff_index,
                                hand=chain.hand,
                            ),
                            voice_id=chain.voice_id,
                        )
                    )
                else:
                    emitted.append(
                        _VoicedNote(
                            event=NoteEvent(
                                start_ql=start_ql,
                                end_ql=end_ql,
                                pitch=pitch_midi,
                                velocity=vel,
                                staff_index=staff_index,
                                hand=hand,
                            ),
                            voice_id=voice_id,
                        )
                    )

    # Flush unclosed tie chains so no notes are silently dropped.
    for chain in open_by_voice.values():
        emitted.append(
            _VoicedNote(
                event=NoteEvent(
                    start_ql=chain.start_ql,
                    end_ql=chain.end_ql,
                    pitch=chain.pitch,
                    velocity=chain.velocity,
                    staff_index=chain.staff_index,
                    hand=chain.hand,
                ),
                voice_id=chain.voice_id,
            )
        )

    emitted.sort(key=lambda vn: (vn.event.start_ql, vn.event.pitch, vn.event.end_ql))
    return emitted


def extract_part_notes(
    part: stream.Part,
    staff_index: int,
    hand: Literal["RH", "LH"],
    velocity_fn: Callable[[float], int],
) -> list[NoteEvent]:
    """Extract tie-merged NoteEvents for a single part/staff."""
    return [
        vn.event
        for vn in _extract_part_notes_with_voices(part, staff_index, hand, velocity_fn)
    ]


def _heuristic_split_single_staff(
    voiced_notes: list[_VoicedNote],
) -> tuple[list[NoteEvent], list[NoteEvent], str]:
    """Split a collapsed single staff using voice separation first, else pitch continuity."""
    by_voice: dict[str, list[NoteEvent]] = defaultdict(list)
    for vn in voiced_notes:
        if vn.voice_id is not None:
            by_voice[vn.voice_id].append(vn.event)

    non_empty_voices = [v for v in by_voice.items() if v[1]]
    if len(non_empty_voices) >= 2:
        ranked = sorted(
            non_empty_voices,
            key=lambda item: statistics.median(n.pitch for n in item[1]),
            reverse=True,
        )
        # Upper half of voices -> RH, lower half -> LH
        split_idx = max(1, len(ranked) // 2)
        rh_voice_ids = {vid for vid, _ in ranked[:split_idx]}
        rh: list[NoteEvent] = []
        lh: list[NoteEvent] = []
        for vn in voiced_notes:
            if vn.voice_id in rh_voice_ids:
                ev = vn.event
                rh.append(
                    NoteEvent(ev.start_ql, ev.end_ql, ev.pitch, ev.velocity, ev.staff_index, "RH")
                )
            else:
                ev = vn.event
                lh.append(
                    NoteEvent(ev.start_ql, ev.end_ql, ev.pitch, ev.velocity, ev.staff_index, "LH")
                )
        return rh, lh, "voice-based median-pitch ranking"

    # Fallback: onset-clustered pitch-continuity estimation (no hard C4 cutoff).
    groups: dict[float, list[NoteEvent]] = defaultdict(list)
    for vn in voiced_notes:
        groups[round(vn.event.start_ql, 4)].append(vn.event)

    rh_center = 67.0  # G4 initial prior
    lh_center = 53.0  # F3 initial prior
    alpha = 0.25
    rh_out: list[NoteEvent] = []
    lh_out: list[NoteEvent] = []

    for onset in sorted(groups):
        cluster = sorted(groups[onset], key=lambda n: n.pitch)
        if len(cluster) >= 2:
            span = cluster[-1].pitch - cluster[0].pitch
            if span > 12 or len(cluster) >= 2:
                # Find the widest pitch gap inside the cluster as the hand split point.
                best_idx = 1
                best_score = -1e9
                for i in range(1, len(cluster)):
                    gap = cluster[i].pitch - cluster[i - 1].pitch
                    low_mean = sum(n.pitch for n in cluster[:i]) / i
                    high_mean = sum(n.pitch for n in cluster[i:]) / (len(cluster) - i)
                    continuity_penalty = abs(low_mean - lh_center) + abs(high_mean - rh_center)
                    score = gap * 2.5 - 0.15 * continuity_penalty
                    if score > best_score:
                        best_score = score
                        best_idx = i
                low_part = cluster[:best_idx]
                high_part = cluster[best_idx:]
                for n in low_part:
                    lh_out.append(NoteEvent(n.start_ql, n.end_ql, n.pitch, n.velocity, n.staff_index, "LH"))
                for n in high_part:
                    rh_out.append(NoteEvent(n.start_ql, n.end_ql, n.pitch, n.velocity, n.staff_index, "RH"))
                lh_center = (1 - alpha) * lh_center + alpha * (sum(n.pitch for n in low_part) / len(low_part))
                rh_center = (1 - alpha) * rh_center + alpha * (sum(n.pitch for n in high_part) / len(high_part))
                continue

        # Single melodic note: assign by proximity to running hand center.
        n = cluster[0]
        if abs(n.pitch - rh_center) <= abs(n.pitch - lh_center):
            rh_out.append(NoteEvent(n.start_ql, n.end_ql, n.pitch, n.velocity, n.staff_index, "RH"))
            rh_center = (1 - alpha) * rh_center + alpha * n.pitch
        else:
            lh_out.append(NoteEvent(n.start_ql, n.end_ql, n.pitch, n.velocity, n.staff_index, "LH"))
            lh_center = (1 - alpha) * lh_center + alpha * n.pitch

    return rh_out, lh_out, "pitch-continuity hand-center estimation"


def validate_staff_mapping(mapping: StaffMapping, staff_count: int) -> None:
    """Validate 1-based staff indices against detected staff count."""
    valid = set(range(1, staff_count + 1))
    all_selected = mapping.rh_staves + mapping.lh_staves
    invalid = sorted({idx for idx in all_selected if idx not in valid})
    if invalid:
        raise ValueError(
            f"Invalid staff index(es) {invalid}; score has {staff_count} staff(ves) (valid: 1..{staff_count})."
        )
    if not all_selected:
        raise ValueError("Staff mapping must assign at least one staff to RH or LH.")


def split_score(
    parsed: ParsedScore,
    mapping: StaffMapping | None = None,
    include_expression: bool = False,
    neutral_velocity: int = 80,
    single_staff_fallback: Literal["none", "heuristic"] = "none",
) -> tuple[list[NoteEvent], list[NoteEvent], list[PedalEvent], StaffMapping, list[WarningItem]]:
    """Separate parsed score into RH notes, LH notes, and pedal events."""
    score: stream.Score = parsed.score_obj
    parts = list(score.parts)
    warnings: list[WarningItem] = []

    applied_mapping = mapping if mapping is not None else parsed.default_mapping
    validate_staff_mapping(applied_mapping, len(parts))

    staff_vel_fns, global_vel_fn = _build_dynamic_lookup(
        score=score,
        neutral_velocity=neutral_velocity,
        include_expression=include_expression,
    )

    rh_notes: list[NoteEvent] = []
    lh_notes: list[NoteEvent] = []

    # Opt-in heuristic fallback ONLY for collapsed single-staff scores without manual LH assignment.
    if (
        len(parts) == 1
        and single_staff_fallback == "heuristic"
        and mapping is None
    ):
        vel_fn = staff_vel_fns.get(1, global_vel_fn)
        voiced = _extract_part_notes_with_voices(parts[0], 1, "RH", vel_fn)
        rh_notes, lh_notes, method = _heuristic_split_single_staff(voiced)
        warnings.append(
            WarningItem(
                code="heuristic_split_applied",
                message=(
                    f"Single-staff heuristic fallback applied ({method}). "
                    "Review the RH/LH output carefully before practicing."
                ),
                severity="warning",
            )
        )
    else:
        for idx in applied_mapping.rh_staves:
            vel_fn = staff_vel_fns.get(idx, global_vel_fn)
            rh_notes.extend(extract_part_notes(parts[idx - 1], idx, "RH", vel_fn))
        for idx in applied_mapping.lh_staves:
            vel_fn = staff_vel_fns.get(idx, global_vel_fn)
            lh_notes.extend(extract_part_notes(parts[idx - 1], idx, "LH", vel_fn))

    rh_notes.sort(key=lambda n: (n.start_ql, n.pitch, n.end_ql))
    lh_notes.sort(key=lambda n: (n.start_ql, n.pitch, n.end_ql))

    pedal_events: list[PedalEvent] = []
    if include_expression:
        pedal_events = _extract_pedal_events(parsed)

    return rh_notes, lh_notes, pedal_events, applied_mapping, warnings

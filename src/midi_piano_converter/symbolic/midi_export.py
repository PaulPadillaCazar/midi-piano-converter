"""Synchronized MIDI Type 1 writer sharing a single canonical timeline/tempo map."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import mido

from ..models import (
    ExportArtifacts,
    JobOptions,
    NoteEvent,
    PedalEvent,
    Timeline,
)
from .parser import ensure_uncompressed_musicxml


def ql_to_tick(ql: float, ticks_per_beat: int) -> int:
    """Convert absolute quarter-length offset to integer MIDI tick."""
    return max(0, round(ql * ticks_per_beat))


def _clamp_overlapping_same_pitch(
    note_spans: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Prevent nested overlapping note_on/note_off pairs on the same MIDI channel & pitch.

    Input/Output tuples: (start_tick, end_tick, pitch, velocity)
    """
    by_pitch: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for item in note_spans:
        by_pitch[item[2]].append(item)

    result: list[tuple[int, int, int, int]] = []
    for pitch, items in by_pitch.items():
        items.sort(key=lambda t: (t[0], -t[1], -t[3]))
        deduped: list[tuple[int, int, int, int]] = []
        for start, end, p, vel in items:
            end = max(start + 1, end)
            if deduped and deduped[-1][0] == start:
                # Same onset & pitch on a single channel (e.g. unison in _both.mid):
                # keep the longer duration and higher velocity.
                prev_start, prev_end, prev_p, prev_vel = deduped[-1]
                deduped[-1] = (prev_start, max(prev_end, end), prev_p, max(prev_vel, vel))
            else:
                deduped.append((start, end, p, vel))

        for i in range(len(deduped)):
            start, end, p, vel = deduped[i]
            if i + 1 < len(deduped):
                next_start = deduped[i + 1][0]
                if end > next_start:
                    end = max(start + 1, next_start)
            result.append((start, end, p, vel))

    result.sort(key=lambda t: (t[0], t[2], t[1]))
    return result


def build_meta_track(timeline: Timeline, ticks_per_beat: int) -> mido.MidiTrack:
    """Build Track 0 containing track name, time/key signatures, tempo map, and exact total length."""
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Tempo/Meta", time=0))

    # (tick, priority, message) -> time_sig (0), key_sig (1), tempo (2)
    events: list[tuple[int, int, mido.MetaMessage]] = []

    for ts in timeline.time_signatures:
        tick = ql_to_tick(ts.offset_ql, ticks_per_beat)
        events.append(
            (
                tick,
                0,
                mido.MetaMessage(
                    "time_signature",
                    numerator=ts.numerator,
                    denominator=ts.denominator,
                    clocks_per_click=24,
                    notated_32nd_notes_per_beat=8,
                    time=0,
                ),
            )
        )

    for ks in timeline.key_signatures:
        tick = ql_to_tick(ks.offset_ql, ticks_per_beat)
        events.append((tick, 1, mido.MetaMessage("key_signature", key=ks.key_name, time=0)))

    for tm in timeline.tempos:
        tick = ql_to_tick(tm.offset_ql, ticks_per_beat)
        events.append((tick, 2, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tm.bpm), time=0)))

    events.sort(key=lambda item: (item[0], item[1]))
    total_ticks = ql_to_tick(timeline.total_ql, ticks_per_beat)

    last_tick = 0
    for tick, _prio, msg in events:
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick += delta

    end_delta = max(0, total_ticks - last_tick)
    track.append(mido.MetaMessage("end_of_track", time=end_delta))
    return track


def build_note_track(
    name: str,
    notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    total_ticks: int,
    channel: int,
    ticks_per_beat: int,
    include_expression: bool,
) -> mido.MidiTrack:
    """Build a single MIDI note track padded to total_ticks."""
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    track.append(mido.Message("program_change", program=0, channel=channel, time=0))

    raw_spans = [
        (
            ql_to_tick(n.start_ql, ticks_per_beat),
            ql_to_tick(n.end_ql, ticks_per_beat),
            max(0, min(127, int(n.pitch))),
            max(1, min(127, int(n.velocity))),
        )
        for n in notes
    ]
    safe_spans = _clamp_overlapping_same_pitch(raw_spans)

    # Event priority at identical tick:
    # 0 = pedal off (CC64=0), 1 = note_off, 2 = pedal on (CC64=127), 3 = note_on
    events: list[tuple[int, int, int, Any]] = []

    for start_tick, end_tick, pitch, velocity in safe_spans:
        events.append(
            (
                start_tick,
                3,
                pitch,
                mido.Message("note_on", note=pitch, velocity=velocity, channel=channel, time=0),
            )
        )
        events.append(
            (
                end_tick,
                1,
                pitch,
                mido.Message("note_off", note=pitch, velocity=0, channel=channel, time=0),
            )
        )

    if include_expression and pedal_events:
        for ped in pedal_events:
            tick = ql_to_tick(ped.offset_ql, ticks_per_beat)
            prio = 0 if ped.value == 0 else 2
            events.append(
                (
                    tick,
                    prio,
                    0,
                    mido.Message(
                        "control_change",
                        control=64,
                        value=max(0, min(127, int(ped.value))),
                        channel=channel,
                        time=0,
                    ),
                )
            )

    events.sort(key=lambda item: (item[0], item[1], item[2]))

    last_tick = 0
    for tick, _prio, _pitch, msg in events:
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick += delta

    end_delta = max(0, total_ticks - last_tick)
    track.append(mido.MetaMessage("end_of_track", time=end_delta))
    return track


def _write_single_file(
    path: Path,
    timeline: Timeline,
    note_tracks: list[mido.MidiTrack],
    ticks_per_beat: int,
) -> Path:
    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    mid.tracks.append(build_meta_track(timeline, ticks_per_beat))
    for tr in note_tracks:
        mid.tracks.append(tr)
    mid.save(str(path))
    return path


def export_midis(
    source_path: Path,
    song_name: str,
    timeline: Timeline,
    rh_notes: list[NoteEvent],
    lh_notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    options: JobOptions,
) -> ExportArtifacts:
    """Write retained .musicxml and synchronized RH/LH/Both (and optional multitrack) MIDIs."""
    output_dir = Path(options.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    retained_musicxml = ensure_uncompressed_musicxml(source_path, output_dir / f"{song_name}.musicxml")

    max_note_tick = max(
        (ql_to_tick(n.end_ql, options.ticks_per_beat) for n in (rh_notes + lh_notes)),
        default=0,
    )
    max_pedal_tick = (
        max((ql_to_tick(p.offset_ql, options.ticks_per_beat) for p in pedal_events), default=0)
        if options.include_expression
        else 0
    )
    total_ticks = max(ql_to_tick(timeline.total_ql, options.ticks_per_beat), max_note_tick, max_pedal_tick)

    rh_track = build_note_track(
        name="Right Hand",
        notes=rh_notes,
        pedal_events=pedal_events,
        total_ticks=total_ticks,
        channel=0,
        ticks_per_beat=options.ticks_per_beat,
        include_expression=options.include_expression,
    )
    lh_track = build_note_track(
        name="Left Hand",
        notes=lh_notes,
        pedal_events=pedal_events,
        total_ticks=total_ticks,
        channel=0,
        ticks_per_beat=options.ticks_per_beat,
        include_expression=options.include_expression,
    )
    both_notes = sorted(rh_notes + lh_notes, key=lambda n: (n.start_ql, n.pitch, n.end_ql))
    both_track = build_note_track(
        name="Piano",
        notes=both_notes,
        pedal_events=pedal_events,
        total_ticks=total_ticks,
        channel=0,
        ticks_per_beat=options.ticks_per_beat,
        include_expression=options.include_expression,
    )

    rh_midi = _write_single_file(
        output_dir / f"{song_name}_RH.mid", timeline, [rh_track], options.ticks_per_beat
    )
    lh_midi = _write_single_file(
        output_dir / f"{song_name}_LH.mid", timeline, [lh_track], options.ticks_per_beat
    )
    both_midi = _write_single_file(
        output_dir / f"{song_name}_both.mid", timeline, [both_track], options.ticks_per_beat
    )

    multitrack_midi: Path | None = None
    if options.export_multitrack:
        mt_rh = build_note_track(
            name="Right Hand",
            notes=rh_notes,
            pedal_events=pedal_events,
            total_ticks=total_ticks,
            channel=0,
            ticks_per_beat=options.ticks_per_beat,
            include_expression=options.include_expression,
        )
        mt_lh = build_note_track(
            name="Left Hand",
            notes=lh_notes,
            pedal_events=pedal_events,
            total_ticks=total_ticks,
            channel=1,
            ticks_per_beat=options.ticks_per_beat,
            include_expression=options.include_expression,
        )
        multitrack_midi = _write_single_file(
            output_dir / f"{song_name}_multitrack.mid",
            timeline,
            [mt_rh, mt_lh],
            options.ticks_per_beat,
        )

    return ExportArtifacts(
        musicxml_path=retained_musicxml,
        rh_midi=rh_midi,
        lh_midi=lh_midi,
        both_midi=both_midi,
        multitrack_midi=multitrack_midi,
    )

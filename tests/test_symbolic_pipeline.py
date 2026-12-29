"""Automated tests for Phase 1 symbolic MusicXML -> synchronized MIDI engine."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import mido
import pytest

from midi_piano_converter import JobOptions, StaffMapping, convert_musicxml, inspect_musicxml
from midi_piano_converter.symbolic.parser import _MAJOR_KEYS, _MINOR_KEYS

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_grand_staff.musicxml"
TPB = 480


def _read_track_notes(track: mido.MidiTrack) -> list[tuple[int, int, int, int]]:
    """Return list of (start_tick, end_tick, pitch, velocity) from a MIDI track."""
    abs_tick = 0
    active: dict[int, list[tuple[int, int]]] = {}
    notes: list[tuple[int, int, int, int]] = []
    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(msg.note, []).append((abs_tick, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            queue = active.get(msg.note)
            assert queue, f"Unmatched note_off for pitch {msg.note} at tick {abs_tick}"
            start, vel = queue.pop(0)
            notes.append((start, abs_tick, msg.note, vel))
    assert all(not q for q in active.values()), f"Unclosed note_on events: {active}"
    return sorted(notes)


def _read_track_ccs(track: mido.MidiTrack, control: int = 64) -> list[tuple[int, int]]:
    abs_tick = 0
    events: list[tuple[int, int]] = []
    for msg in track:
        abs_tick += msg.time
        if msg.type == "control_change" and msg.control == control:
            events.append((abs_tick, msg.value))
    return events


def _read_meta_events(track: mido.MidiTrack) -> dict[str, list[tuple[int, object]]]:
    abs_tick = 0
    tempos: list[tuple[int, object]] = []
    times: list[tuple[int, object]] = []
    keys: list[tuple[int, object]] = []
    for msg in track:
        abs_tick += msg.time
        if msg.type == "set_tempo":
            tempos.append((abs_tick, round(mido.tempo2bpm(msg.tempo), 2)))
        elif msg.type == "time_signature":
            times.append((abs_tick, (msg.numerator, msg.denominator)))
        elif msg.type == "key_signature":
            keys.append((abs_tick, msg.key))
    return {"tempos": tempos, "times": times, "keys": keys}


def _track_total_ticks(track: mido.MidiTrack) -> int:
    return sum(msg.time for msg in track)


def _track_name(track: mido.MidiTrack) -> str:
    for msg in track:
        if msg.type == "track_name":
            return msg.name
    return ""


def _write_single_staff_xml(path: Path, two_voices: bool) -> Path:
    if two_voices:
        body = """
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><type>half</type></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><type>half</type></note>
        """
    else:
        body = """
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><chord/><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
        """
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      {body}
    </measure>
  </part>
</score-partwise>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def test_all_mido_key_signatures_valid() -> None:
    for name in list(_MAJOR_KEYS.values()) + list(_MINOR_KEYS.values()):
        msg = mido.MetaMessage("key_signature", key=name, time=0)
        assert msg.key == name


def test_grand_staff_separation_ties_and_sync_no_repeats(tmp_path: Path) -> None:
    opts = JobOptions(
        output_dir=tmp_path,
        song_name="fixture_linear",
        expand_repeats=False,
        include_expression=False,
        export_multitrack=True,
        ticks_per_beat=TPB,
    )
    summary = convert_musicxml(FIXTURE, opts)

    assert summary.staff_count == 2
    assert summary.measure_count == 4
    assert summary.detected_key == "G"
    assert summary.detected_time_signature == "4/4"
    assert summary.detected_tempo_bpm == pytest.approx(96.0)
    assert summary.has_dynamics is True
    assert summary.has_pedal is True
    assert summary.expanded_repeats is False

    rh_mid = mido.MidiFile(summary.artifacts.rh_midi)
    lh_mid = mido.MidiFile(summary.artifacts.lh_midi)
    both_mid = mido.MidiFile(summary.artifacts.both_midi)
    assert summary.artifacts.multitrack_midi is not None
    mt_mid = mido.MidiFile(summary.artifacts.multitrack_midi)

    assert _track_name(mt_mid.tracks[1]) == "Right Hand"
    assert _track_name(mt_mid.tracks[2]) == "Left Hand"

    # Synchronized total duration across all files and all tracks (16 beats = 7680 ticks).
    expected_total_ticks = 16 * TPB
    for mid in (rh_mid, lh_mid, both_mid, mt_mid):
        assert mid.type == 1
        assert mid.ticks_per_beat == TPB
        for tr in mid.tracks:
            assert _track_total_ticks(tr) == expected_total_ticks

    # Identical tempo/time/key maps across all exports.
    meta_rh = _read_meta_events(rh_mid.tracks[0])
    assert meta_rh == _read_meta_events(lh_mid.tracks[0])
    assert meta_rh == _read_meta_events(both_mid.tracks[0])
    assert meta_rh == _read_meta_events(mt_mid.tracks[0])
    assert meta_rh["keys"] == [(0, "G")]
    assert meta_rh["times"] == [(0, (4, 4))]
    assert meta_rh["tempos"] == [(0, 96.0), (8 * TPB, 120.0)]

    rh_notes = _read_track_notes(rh_mid.tracks[1])
    lh_notes = _read_track_notes(lh_mid.tracks[1])
    both_notes = _read_track_notes(both_mid.tracks[1])
    mt_rh_notes = _read_track_notes(mt_mid.tracks[1])
    mt_lh_notes = _read_track_notes(mt_mid.tracks[2])

    # Neutral mode: all velocities == 80, no CC64 pedal messages.
    assert all(vel == 80 for *_, vel in rh_notes + lh_notes)
    assert _read_track_ccs(rh_mid.tracks[1]) == []
    assert _read_track_ccs(lh_mid.tracks[1]) == []

    # Hand assignment is strictly staff-based, NOT a C4 cutoff.
    rh_m1_m2 = {(s, e, p) for s, e, p, _ in rh_notes if s < 8 * TPB}
    lh_m1_m2 = {(s, e, p) for s, e, p, _ in lh_notes if s < 8 * TPB}
    # RH has G3(55), A3(57), B3(59) below Middle C in M1.
    assert (0, 1 * TPB, 55) in rh_m1_m2
    assert (1 * TPB, 2 * TPB, 57) in rh_m1_m2
    assert (2 * TPB, 3 * TPB, 59) in rh_m1_m2
    # LH has C4(60), E4(64), G4(67), A4(69), B4(71) above Middle C in M1-M2.
    assert (0, 1 * TPB, 60) in lh_m1_m2
    assert (1 * TPB, 2 * TPB, 64) in lh_m1_m2
    assert (2 * TPB, 3 * TPB, 67) in lh_m1_m2
    assert (3 * TPB, 4 * TPB, 69) in lh_m1_m2
    assert (4 * TPB, 6 * TPB, 71) in lh_m1_m2
    # RH must NOT contain LH's M1 E4/G4/A4 or M2 B4.
    assert (1 * TPB, 2 * TPB, 64) not in rh_m1_m2
    assert (2 * TPB, 3 * TPB, 67) not in rh_m1_m2
    assert (3 * TPB, 4 * TPB, 69) not in rh_m1_m2
    assert (4 * TPB, 6 * TPB, 71) not in rh_m1_m2

    # Ties are merged into single MIDI notes.
    rh_d4_ties = [(s, e) for s, e, p, _ in rh_notes if p == 62]
    assert rh_d4_ties == [(3 * TPB, 5 * TPB)]  # 2 quarter lengths across M1->M2
    rh_b4_ties = [(s, e) for s, e, p, _ in rh_notes if p == 71]
    assert rh_b4_ties == [(10 * TPB, 14 * TPB)]  # 4 quarter lengths across M3->M4

    # Multitrack and Both files match individual RH/LH note spans exactly.
    assert Counter((s, e, p) for s, e, p, _ in rh_notes) == Counter(
        (s, e, p) for s, e, p, _ in mt_rh_notes
    )
    assert Counter((s, e, p) for s, e, p, _ in lh_notes) == Counter(
        (s, e, p) for s, e, p, _ in mt_lh_notes
    )
    assert Counter((s, e, p) for s, e, p, _ in both_notes) == Counter(
        (s, e, p) for s, e, p, _ in (rh_notes + lh_notes)
    )


def test_repeat_expansion_shifts_tempo_and_notes(tmp_path: Path) -> None:
    opts = JobOptions(
        output_dir=tmp_path,
        song_name="fixture_expanded",
        expand_repeats=True,
        include_expression=True,
        export_multitrack=True,
        ticks_per_beat=TPB,
    )
    summary = convert_musicxml(FIXTURE, opts)

    assert summary.expanded_repeats is True
    assert summary.measure_count == 6
    expected_total_ticks = 24 * TPB

    rh_mid = mido.MidiFile(summary.artifacts.rh_midi)
    lh_mid = mido.MidiFile(summary.artifacts.lh_midi)
    both_mid = mido.MidiFile(summary.artifacts.both_midi)
    assert summary.artifacts.multitrack_midi is not None
    mt_mid = mido.MidiFile(summary.artifacts.multitrack_midi)

    for mid in (rh_mid, lh_mid, both_mid, mt_mid):
        for tr in mid.tracks:
            assert _track_total_ticks(tr) == expected_total_ticks

    meta = _read_meta_events(rh_mid.tracks[0])
    assert meta["tempos"] == [(0, 96.0), (16 * TPB, 120.0)]

    rh_notes = _read_track_notes(rh_mid.tracks[1])
    # Tied D4 repeats twice: M1->M2 and repeated M1->M2.
    assert [(s, e) for s, e, p, _ in rh_notes if p == 62] == [
        (3 * TPB, 5 * TPB),
        (11 * TPB, 13 * TPB),
    ]
    # Tied B4 in M3->M4 is shifted by 8 beats to tick 18*TPB -> 22*TPB.
    assert [(s, e) for s, e, p, _ in rh_notes if p == 71] == [(18 * TPB, 22 * TPB)]

    # Expressive mode: M1 is p (< 80), M3 is ff (> 80).
    m1_vels = [v for s, _, _, v in rh_notes if s < 8 * TPB]
    m3_vels = [v for s, _, _, v in rh_notes if s >= 16 * TPB]
    assert m1_vels and all(v < 80 for v in m1_vels)
    assert m3_vels and all(v > 80 for v in m3_vels)

    # Pedal CC64 down/up present in M3 (16*TPB to 20*TPB if repeat-expanded).
    cc64 = _read_track_ccs(rh_mid.tracks[1], control=64)
    assert any(val == 127 for _, val in cc64)
    assert any(val == 0 for _, val in cc64)
    assert (16 * TPB, 127) in cc64
    assert (20 * TPB, 0) in cc64


def test_staff_mapping_override_swaps_hands(tmp_path: Path) -> None:
    normal = convert_musicxml(
        FIXTURE,
        JobOptions(output_dir=tmp_path / "normal", expand_repeats=False),
    )
    swapped = convert_musicxml(
        FIXTURE,
        JobOptions(
            output_dir=tmp_path / "swapped",
            expand_repeats=False,
            staff_mapping=StaffMapping(rh_staves=[2], lh_staves=[1]),
        ),
    )
    n_rh = _read_track_notes(mido.MidiFile(normal.artifacts.rh_midi).tracks[1])
    n_lh = _read_track_notes(mido.MidiFile(normal.artifacts.lh_midi).tracks[1])
    s_rh = _read_track_notes(mido.MidiFile(swapped.artifacts.rh_midi).tracks[1])
    s_lh = _read_track_notes(mido.MidiFile(swapped.artifacts.lh_midi).tracks[1])
    assert s_rh == n_lh
    assert s_lh == n_rh


def test_single_staff_warning_and_heuristic_fallback(tmp_path: Path) -> None:
    two_voice_xml = _write_single_staff_xml(tmp_path / "one_staff_2v.musicxml", two_voices=True)
    no_fb = convert_musicxml(
        two_voice_xml,
        JobOptions(output_dir=tmp_path / "no_fb", single_staff_fallback="none"),
    )
    assert any(w.code == "single_staff_detected" for w in no_fb.warnings)
    assert no_fb.lh_note_count == 0
    assert no_fb.rh_note_count == 4

    with_fb = convert_musicxml(
        two_voice_xml,
        JobOptions(output_dir=tmp_path / "with_fb", single_staff_fallback="heuristic"),
    )
    assert any(w.code == "single_staff_detected" for w in with_fb.warnings)
    assert any(w.code == "heuristic_split_applied" for w in with_fb.warnings)
    assert with_fb.rh_note_count == 2
    assert with_fb.lh_note_count == 2

    single_voice_xml = _write_single_staff_xml(tmp_path / "one_staff_1v.musicxml", two_voices=False)
    sv_fb = convert_musicxml(
        single_voice_xml,
        JobOptions(output_dir=tmp_path / "sv_fb", single_staff_fallback="heuristic"),
    )
    assert sv_fb.rh_note_count > 0
    assert sv_fb.lh_note_count > 0
    assert sv_fb.rh_note_count + sv_fb.lh_note_count == 6


def test_mxl_input_retains_uncompressed_musicxml(tmp_path: Path) -> None:
    mxl_path = tmp_path / "compressed_fixture.mxl"
    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container>
  <rootfiles>
    <rootfile full-path="score.musicxml"/>
  </rootfiles>
</container>
"""
    with zipfile.ZipFile(mxl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("score.musicxml", FIXTURE.read_text(encoding="utf-8"))

    out_dir = tmp_path / "mxl_out"
    mxl_summary = convert_musicxml(mxl_path, JobOptions(output_dir=out_dir, expand_repeats=False))
    xml_summary = convert_musicxml(FIXTURE, JobOptions(output_dir=tmp_path / "xml_out", expand_repeats=False))

    assert mxl_summary.artifacts.musicxml_path.exists()
    assert mxl_summary.artifacts.musicxml_path.suffix == ".musicxml"
    assert _read_track_notes(mido.MidiFile(mxl_summary.artifacts.rh_midi).tracks[1]) == _read_track_notes(
        mido.MidiFile(xml_summary.artifacts.rh_midi).tracks[1]
    )
    assert _read_track_notes(mido.MidiFile(mxl_summary.artifacts.lh_midi).tracks[1]) == _read_track_notes(
        mido.MidiFile(xml_summary.artifacts.lh_midi).tracks[1]
    )


def test_cli_inspect_convert_and_reexport(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    insp = subprocess.run(
        [sys.executable, "-m", "midi_piano_converter", "inspect", str(FIXTURE), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    insp_data = json.loads(insp.stdout)
    assert len(insp_data["staves"]) == 2
    assert insp_data["has_repeats"] is True

    conv = subprocess.run(
        [
            sys.executable,
            "-m",
            "midi_piano_converter",
            "convert",
            str(FIXTURE),
            "-o",
            str(out_dir),
            "--song-name",
            "demo",
            "--multitrack",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    conv_data = json.loads(conv.stdout)
    retained_xml = Path(conv_data["artifacts"]["musicxml_path"])
    assert retained_xml.exists()
    assert Path(conv_data["artifacts"]["rh_midi"]).exists()
    assert Path(conv_data["artifacts"]["lh_midi"]).exists()
    assert Path(conv_data["artifacts"]["both_midi"]).exists()
    assert Path(conv_data["artifacts"]["multitrack_midi"]).exists()

    reexp = subprocess.run(
        [
            sys.executable,
            "-m",
            "midi_piano_converter",
            "reexport",
            str(retained_xml),
            "--no-expand-repeats",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    reexp_data = json.loads(reexp.stdout)
    assert reexp_data["measure_count"] == 4


def test_multitrack_default_on_and_cli_no_multitrack(tmp_path: Path) -> None:
    opts = JobOptions(output_dir=tmp_path / "default_opts")
    assert opts.export_multitrack is True
    summary = convert_musicxml(FIXTURE, opts)
    assert summary.artifacts.multitrack_midi is not None
    assert summary.artifacts.multitrack_midi.exists()

    no_mt_dir = tmp_path / "no_mt"
    conv = subprocess.run(
        [
            sys.executable,
            "-m",
            "midi_piano_converter",
            "convert",
            str(FIXTURE),
            "-o",
            str(no_mt_dir),
            "--song-name",
            "single_only",
            "--no-multitrack",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    conv_data = json.loads(conv.stdout)
    assert conv_data["artifacts"]["multitrack_midi"] is None
    assert not (no_mt_dir / "single_only_multitrack.mid").exists()

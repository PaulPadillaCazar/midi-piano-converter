"""Automated tests for biomechanical DP piano fingering and lossless MusicXML injection."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from music21 import converter

from midi_piano_converter import JobOptions, StaffMapping, convert_musicxml
from midi_piano_converter.symbolic.fingering import (
    FingeringNote,
    annotate_musicxml_with_fingerings,
    assign_hand_fingerings,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_grand_staff.musicxml"


def _scale_notes(pitches: list[int]) -> list[FingeringNote]:
    return [FingeringNote(start_ql=float(i), end_ql=float(i + 1), midi=p) for i, p in enumerate(pitches)]


def _extract_fingerings_from_xml(xml_path: Path) -> list[tuple[str, int | None]]:
    root = ET.parse(str(xml_path)).getroot()
    out: list[tuple[str, int | None]] = []
    for note_el in root.iter():
        if not note_el.tag.endswith("note"):
            continue
        if any(c.tag.endswith("rest") for c in note_el):
            continue
        pitch_el = next((c for c in note_el if c.tag.endswith("pitch")), None)
        if pitch_el is None:
            continue
        step = next(c.text for c in pitch_el if c.tag.endswith("step"))
        octave = next(c.text for c in pitch_el if c.tag.endswith("octave"))
        has_stop = any(
            c.tag.endswith("tie") and c.attrib.get("type") == "stop" for c in note_el
        )
        finger: int | None = None
        for n in note_el:
            if n.tag.endswith("notations"):
                for t in n:
                    if t.tag.endswith("technical"):
                        for f in t:
                            if f.tag.endswith("fingering") and f.text:
                                finger = int(f.text.strip())
        label = f"{step}{octave}{'(stop)' if has_stop else ''}"
        out.append((label, finger))
    return out


def test_c_major_scale_rh_and_lh() -> None:
    rh_c_major = [60, 62, 64, 65, 67, 69, 71, 72]
    assert assign_hand_fingerings(_scale_notes(rh_c_major), "RH") == [1, 2, 3, 1, 2, 3, 4, 5]

    lh_c_major = [48, 50, 52, 53, 55, 57, 59, 60]
    assert assign_hand_fingerings(_scale_notes(lh_c_major), "LH") == [5, 4, 3, 2, 1, 3, 2, 1]


def test_triads_and_octaves() -> None:
    rh_triad = [
        FingeringNote(0.0, 1.0, 60),
        FingeringNote(0.0, 1.0, 64),
        FingeringNote(0.0, 1.0, 67),
    ]
    assert assign_hand_fingerings(rh_triad, "RH") == [1, 3, 5]

    lh_triad = [
        FingeringNote(0.0, 1.0, 48),
        FingeringNote(0.0, 1.0, 52),
        FingeringNote(0.0, 1.0, 55),
    ]
    assert assign_hand_fingerings(lh_triad, "LH") == [5, 3, 1]

    rh_octave = [FingeringNote(0.0, 1.0, 60), FingeringNote(0.0, 1.0, 72)]
    assert assign_hand_fingerings(rh_octave, "RH") == [1, 5]


def test_black_key_thumb_avoidance() -> None:
    # Single melody crossing F#4 (66) should prefer fingers 2/3/4 on F#4 rather than thumb (1).
    melody = _scale_notes([62, 64, 66, 67, 69])  # D4 E4 F#4 G4 A4
    fingers = assign_hand_fingerings(melody, "RH")
    assert fingers[2] != 1


def test_xml_injection_chords_ties_and_preserves_existing(tmp_path: Path) -> None:
    xml_path = tmp_path / "chord_and_tie.musicxml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <!-- RH C-major chord: C4 has pre-written fingering 1 which must be preserved -->
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
        <notations><technical><fingering>1</fingering></technical></notations>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <note>
        <chord/>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <!-- RH tied note start -> stop -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><tie type="start"/><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><tie type="stop"/><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <note><rest/><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
""",
        encoding="utf-8",
    )

    added = annotate_musicxml_with_fingerings(xml_path, StaffMapping(rh_staves=[1], lh_staves=[2]))
    # E4, G4, A4(start), C3 -> 4 newly added (C4 preserved, A4(stop) skipped).
    assert added == 4

    extracted = _extract_fingerings_from_xml(xml_path)
    assert extracted[0] == ("C4", 1)  # preserved written finger
    assert extracted[1][0] == "E4" and extracted[1][1] in {2, 3}
    assert extracted[2][0] == "G4" and extracted[2][1] in {4, 5}
    assert extracted[0][1] < extracted[1][1] < extracted[2][1]
    assert extracted[3][0] == "A4" and extracted[3][1] in {1, 2, 3, 4, 5}
    assert extracted[4][0] == "C3" and extracted[4][1] in {1, 2, 3, 4, 5}
    assert extracted[5] == ("A4(stop)", None)  # tied stop note skipped

    # Confirm music21 still parses the annotated MusicXML cleanly.
    score = converter.parse(str(xml_path))
    assert len(list(score.parts)) == 2


def test_pipeline_auto_fingering_flag(tmp_path: Path) -> None:
    out_dir = tmp_path / "af_out"
    summary = convert_musicxml(
        FIXTURE,
        JobOptions(output_dir=out_dir, song_name="af_demo", auto_fingering=True),
    )
    assert summary.fingerings_added > 0
    extracted = _extract_fingerings_from_xml(summary.artifacts.musicxml_path)
    # Non-stop notes should have valid 1..5 fingerings; stop notes stay None.
    assert any(f is not None for lbl, f in extracted if "(stop)" not in lbl)
    assert all(f is None for lbl, f in extracted if "(stop)" in lbl)

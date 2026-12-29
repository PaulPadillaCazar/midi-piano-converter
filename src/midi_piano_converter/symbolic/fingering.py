"""Biomechanical DP piano fingering (1–5) and lossless MusicXML <fingering> injection."""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..models import StaffMapping

_BLACK_PCS = frozenset({1, 3, 6, 8, 10})

_STEP_TO_PC: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

# Comfortable inter-finger span (semitones) for ordered finger pairs (f_a < f_b).
_IDEAL_SPAN: dict[tuple[int, int], float] = {
    (1, 2): 2.5,
    (2, 3): 2.0,
    (3, 4): 1.5,
    (4, 5): 2.0,
    (1, 3): 4.0,
    (2, 4): 3.5,
    (3, 5): 3.0,
    (1, 4): 6.0,
    (2, 5): 5.5,
    (1, 5): 8.0,
}

_MAX_SPAN: dict[tuple[int, int], float] = {
    (1, 2): 7.0,
    (2, 3): 5.0,
    (3, 4): 4.0,
    (4, 5): 5.0,
    (1, 3): 9.0,
    (2, 4): 7.0,
    (3, 5): 7.0,
    (1, 4): 11.0,
    (2, 5): 9.0,
    (1, 5): 13.0,
}

_ALL_STATES_BY_K: dict[int, list[tuple[int, ...]]] = {
    k: list(itertools.combinations((1, 2, 3, 4, 5), k)) for k in range(1, 6)
}


@dataclass
class FingeringNote:
    start_ql: float
    end_ql: float
    midi: int
    existing_finger: int | None = None


def _is_black_key(midi: int) -> bool:
    return (midi % 12) in _BLACK_PCS


def _span_cost(f_low: int, f_high: int, interval: int, is_chord: bool) -> float:
    """Cost for distance between two fingers ordered anatomically (f_low < f_high)."""
    if f_low >= f_high:
        return 12.0
    ideal = _IDEAL_SPAN[(f_low, f_high)]
    max_s = _MAX_SPAN[(f_low, f_high)]
    abs_iv = abs(interval)
    if abs_iv == 0:
        return 6.0 if is_chord else 2.5
    diff = abs(abs_iv - ideal)
    cost = 0.45 * diff
    if abs_iv > max_s:
        cost += 6.0 + 3.0 * (abs_iv - max_s)
    # Slight preference against squeezing 3-4 or 4-5 over wide gaps in chords
    if is_chord and (f_low, f_high) in ((3, 4), (4, 5)) and abs_iv >= 3:
        cost += 1.2
    if is_chord and (f_low, f_high) in ((1, 2), (2, 3)) and abs_iv >= 4:
        cost += 0.9
    return cost


def _unary_cost(pitches: list[int], fingers: tuple[int, ...]) -> float:
    """Ergonomic cost for placing `fingers` on a single note or simultaneous chord."""
    k = len(pitches)
    is_chord = k >= 2
    cost = 0.0

    for p, f in zip(pitches, fingers):
        if _is_black_key(p):
            if f == 1:
                cost += 1.5 if is_chord else 3.5
            elif f == 5:
                cost += 0.9 if is_chord else 1.3
        # Slight preference for balanced middle fingers in isolated single notes
        if not is_chord:
            if f == 1:
                cost += 0.12
            elif f == 5:
                cost += 0.25
            elif f == 4:
                cost += 0.10

    if is_chord:
        # Adjacent finger pair spans
        for i in range(k - 1):
            interval = abs(pitches[i + 1] - pitches[i])
            cost += _span_cost(fingers[i], fingers[i + 1], interval, is_chord=True)
        # Outer span check for 3+ note chords (e.g. C-E-G strongly prefers 1-3-5 over 1-2-5/1-2-3)
        if k >= 3:
            outer_iv = abs(pitches[-1] - pitches[0])
            outer_ideal = _IDEAL_SPAN[(fingers[0], fingers[-1])]
            outer_max = _MAX_SPAN[(fingers[0], fingers[-1])]
            cost += 0.35 * abs(outer_iv - outer_ideal)
            if outer_iv > outer_max:
                cost += 6.0 + 3.0 * (outer_iv - outer_max)
            # Mildly favor classic 1-3-5 / 1-2-4 / 1-2-5 triad spacing over cramped adjacent clusters
            if outer_iv >= 6 and (fingers[-1] - fingers[0]) < 3:
                cost += 1.5
            # Mildly favor classic 1-3-5 triad spacing when a 3-note chord fits comfortably in a 5th/6th
            if k == 3 and fingers == (1, 3, 5):
                iv1 = abs(pitches[1] - pitches[0])
                iv2 = abs(pitches[2] - pitches[1])
                if 2 <= iv1 <= 5 and 2 <= iv2 <= 5 and 5 <= outer_iv <= 9:
                    cost -= 0.8

    return cost


def _pair_transition_cost(
    prev_p: int,
    prev_f: int,
    curr_p: int,
    curr_f: int,
    hand: Literal["RH", "LH"],
) -> float:
    """Ergonomic transition cost between two representative notes in anatomical hand space."""
    # Anatomical signed pitch delta: positive means moving toward pinky (up for RH, down for LH).
    signed_dp = (curr_p - prev_p) if hand == "RH" else (prev_p - curr_p)
    df = curr_f - prev_f
    abs_dp = abs(signed_dp)

    if signed_dp == 0:
        if df == 0:
            return 0.4
        return 1.5 + 0.5 * abs(df)

    # Large hand-reposition leap (>= 8 semitones): relocating hand is expected.
    if abs_dp >= 8:
        base = 4.5 + 0.2 * (abs_dp - 8)
        if signed_dp > 0 and df > 0:
            return base - 0.5
        if signed_dp < 0 and df < 0:
            return base - 0.5
        return base + 0.6

    # Natural same-direction motion (no crossing).
    if (signed_dp > 0 and df > 0) or (signed_dp < 0 and df < 0):
        f_low, f_high = (prev_f, curr_f) if prev_f < curr_f else (curr_f, prev_f)
        span = _span_cost(f_low, f_high, abs_dp, is_chord=False)
        # Mild bonus for stepwise adjacent fingers (smooth scale motion like 1-2-3, 1-2-3-4-5).
        if abs_dp <= 2 and abs(df) == 1:
            span = max(0.0, span - 0.55)
        elif abs_dp <= 2 and abs(df) >= 2:
            span += 0.9 * (abs(df) - 1)
        return span

    # Same finger sliding to a different pitch.
    if df == 0:
        slide = 4.2 + 0.5 * abs_dp
        if _is_black_key(prev_p) and not _is_black_key(curr_p) and abs_dp == 1:
            slide -= 1.0  # chromatic slide off black key
        return slide

    # Thumb-under crossing: moving toward pinky while switching from 2/3/4 -> 1.
    if signed_dp > 0 and curr_f == 1:
        if prev_f == 3 and 1 <= signed_dp <= 4:
            return 1.35 + (2.5 if _is_black_key(curr_p) else 0.0)
        if prev_f == 4 and 1 <= signed_dp <= 4:
            return 1.75 + (2.5 if _is_black_key(curr_p) else 0.0)
        if prev_f == 2 and 1 <= signed_dp <= 3:
            return 3.1 + (2.5 if _is_black_key(curr_p) else 0.0)
        if prev_f == 5:
            return 9.5 + abs_dp
        return 6.0 + abs_dp

    # Finger-over crossing: moving toward thumb while switching from 1 -> 2/3/4.
    if signed_dp < 0 and prev_f == 1:
        if curr_f == 3 and 1 <= abs_dp <= 4:
            return 1.35 + (1.0 if _is_black_key(prev_p) else 0.0)
        if curr_f == 4 and 1 <= abs_dp <= 4:
            return 1.75 + (1.0 if _is_black_key(prev_p) else 0.0)
        if curr_f == 2 and 1 <= abs_dp <= 3:
            return 3.1 + (1.0 if _is_black_key(prev_p) else 0.0)
        if curr_f == 5:
            return 9.5 + abs_dp
        return 6.0 + abs_dp

    # Awkward non-thumb crossing (e.g. 5 over 3 or 2 under 4).
    return 10.0 + 1.2 * abs_dp + abs(df)


def _transition_cost(
    prev_pitches: list[int],
    prev_fingers: tuple[int, ...],
    curr_pitches: list[int],
    curr_fingers: tuple[int, ...],
    gap_ql: float,
    hand: Literal["RH", "LH"],
) -> float:
    """Compute transition cost between consecutive onset clusters."""
    # Scale down across long phrase breaks / rests so hand resets naturally.
    scale = 0.15 if gap_ql > 2.0 else 1.0
    if len(prev_pitches) == 1 and len(curr_pitches) == 1:
        return scale * _pair_transition_cost(prev_pitches[0], prev_fingers[0], curr_pitches[0], curr_fingers[0], hand)

    # For chords, blend thumb-side anchor and pinky-side anchor transitions.
    c_thumb = _pair_transition_cost(prev_pitches[0], prev_fingers[0], curr_pitches[0], curr_fingers[0], hand)
    c_pinky = _pair_transition_cost(prev_pitches[-1], prev_fingers[-1], curr_pitches[-1], curr_fingers[-1], hand)
    return scale * 0.5 * (c_thumb + c_pinky)


def _boundary_prior(pitches: list[int], fingers: tuple[int, ...], hand: Literal["RH", "LH"], is_start: bool) -> float:
    """Gentle prior encouraging natural starting/ending anchors on clean phrases."""
    if len(pitches) != 1:
        return 0.0
    f = fingers[0]
    if is_start:
        if hand == "RH":
            # Gentle preference for starting RH melody on 1/2/3 over 4/5 unless high
            return {1: 0.0, 2: 0.15, 3: 0.15, 4: 0.55, 5: 0.7}[f]
        # LH bass commonly anchors on 5/3/2/1
        return {5: 0.0, 4: 0.25, 3: 0.15, 2: 0.25, 1: 0.45}[f]
    return 0.0


def _candidate_states_for_cluster(
    locked: list[int | None],
) -> list[tuple[int, ...]]:
    """Return valid finger tuples for a chord cluster, honoring any written fingers."""
    k = len(locked)
    if k > 5:
        # Spread monotonically across 1..5 for >5-note clusters (rare).
        mapped = [min(5, max(1, 1 + round(i * 4 / max(1, k - 1)))) for i in range(k)]
        for i, ef in enumerate(locked):
            if ef is not None:
                mapped[i] = ef
        return [tuple(mapped)]

    base = _ALL_STATES_BY_K[k]
    if all(ef is None for ef in locked):
        return base

    filtered = [
        st for st in base if all(ef is None or st[i] == ef for i, ef in enumerate(locked))
    ]
    if filtered:
        return filtered

    # Conflicting written fingers: keep written values untouched and fill gaps monotonically.
    filled = [ef if ef is not None else 3 for ef in locked]
    return [tuple(filled)]


def assign_hand_fingerings(
    notes: list[FingeringNote],
    hand: Literal["RH", "LH"],
    onset_tolerance_ql: float = 0.02,
) -> list[int]:
    """Assign ergonomic 1–5 piano fingerings for a single hand's chronological note list."""
    if not notes:
        return []

    # Sort indices by onset time; preserve original index mapping on return.
    indexed = list(enumerate(notes))
    indexed.sort(key=lambda pair: (pair[1].start_ql, pair[1].midi))

    # Cluster near-simultaneous onsets.
    clusters: list[list[tuple[int, FingeringNote]]] = []
    for orig_idx, n in indexed:
        if clusters and abs(n.start_ql - clusters[-1][0][1].start_ql) <= onset_tolerance_ql:
            clusters[-1].append((orig_idx, n))
        else:
            clusters.append([(orig_idx, n)])

    # Within each cluster, order notes anatomically (thumb-side -> pinky-side).
    # Deduplicate identical pitches within the same onset so both share the assigned finger.
    cluster_pitches: list[list[int]] = []
    cluster_locked: list[list[int | None]] = []
    cluster_groups: list[list[list[int]]] = []  # parallel to unique pitches -> original indices
    cluster_times: list[tuple[float, float]] = []

    for raw_cluster in clusters:
        raw_cluster.sort(key=lambda pair: pair[1].midi, reverse=(hand == "LH"))
        by_pitch: dict[int, tuple[list[int], int | None]] = {}
        start_t = raw_cluster[0][1].start_ql
        end_t = max(n.end_ql for _, n in raw_cluster)
        for orig_idx, n in raw_cluster:
            if n.midi not in by_pitch:
                by_pitch[n.midi] = ([orig_idx], n.existing_finger)
            else:
                idxs, ef = by_pitch[n.midi]
                idxs.append(orig_idx)
                if ef is None and n.existing_finger is not None:
                    by_pitch[n.midi] = (idxs, n.existing_finger)

        ordered_pitches = sorted(by_pitch.keys(), reverse=(hand == "LH"))
        cluster_pitches.append(ordered_pitches)
        cluster_groups.append([by_pitch[p][0] for p in ordered_pitches])
        cluster_locked.append([by_pitch[p][1] for p in ordered_pitches])
        cluster_times.append((start_t, end_t))

    num_clusters = len(cluster_pitches)
    states_list = [_candidate_states_for_cluster(lk) for lk in cluster_locked]

    # Viterbi forward pass.
    dp: list[list[float]] = []
    backptr: list[list[int]] = []

    first_states = states_list[0]
    first_costs = [
        _unary_cost(cluster_pitches[0], st) + _boundary_prior(cluster_pitches[0], st, hand, is_start=True)
        for st in first_states
    ]
    dp.append(first_costs)
    backptr.append([-1] * len(first_states))

    for t in range(1, num_clusters):
        prev_states = states_list[t - 1]
        prev_costs = dp[t - 1]
        prev_p = cluster_pitches[t - 1]
        curr_states = states_list[t]
        curr_p = cluster_pitches[t]
        gap = max(0.0, cluster_times[t][0] - cluster_times[t - 1][1])

        curr_costs: list[float] = []
        curr_back: list[int] = []
        for cs in curr_states:
            u = _unary_cost(curr_p, cs)
            best_val = float("inf")
            best_pi = 0
            for pi, ps in enumerate(prev_states):
                val = prev_costs[pi] + _transition_cost(prev_p, ps, curr_p, cs, gap, hand) + u
                if val < best_val:
                    best_val = val
                    best_pi = pi
            curr_costs.append(best_val)
            curr_back.append(best_pi)
        dp.append(curr_costs)
        backptr.append(curr_back)

    # Backtrace.
    last_costs = dp[-1]
    best_last = min(range(len(last_costs)), key=lambda i: last_costs[i])
    chosen_indices = [0] * num_clusters
    chosen_indices[-1] = best_last
    for t in range(num_clusters - 1, 0, -1):
        chosen_indices[t - 1] = backptr[t][chosen_indices[t]]

    result = [1] * len(notes)
    for t in range(num_clusters):
        chosen_state = states_list[t][chosen_indices[t]]
        for p_idx, orig_idxs in enumerate(cluster_groups[t]):
            finger = chosen_state[p_idx]
            for oid in orig_idxs:
                # Never clobber an explicit written finger passed in.
                existing = notes[oid].existing_finger
                result[oid] = existing if existing is not None else finger
    return result


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _xml_ns(tag: str) -> str:
    return tag.split("}", 1)[0] + "}" if tag.startswith("{") else ""


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local_name(child.tag) == name:
            return child
    return None


def _child_text(elem: ET.Element | None, name: str) -> str:
    if elem is None:
        return ""
    child = _find_child(elem, name)
    return (child.text or "").strip() if child is not None else ""


def _get_existing_fingering(note_elem: ET.Element) -> int | None:
    for child in note_elem:
        if _local_name(child.tag) == "notations":
            for sub in child:
                if _local_name(sub.tag) == "technical":
                    for tech_child in sub:
                        if _local_name(tech_child.tag) == "fingering" and tech_child.text:
                            for ch in tech_child.text.strip():
                                if ch in "12345":
                                    return int(ch)
    return None


def _set_note_fingering(note_elem: ET.Element, finger: int, overwrite: bool) -> bool:
    """Insert or overwrite <notations><technical><fingering> inside a <note> element."""
    ns = _xml_ns(note_elem.tag)
    notations = _find_child(note_elem, "notations")
    if notations is None:
        notations = ET.SubElement(note_elem, f"{ns}notations")

    technical = _find_child(notations, "technical")
    if technical is None:
        technical = ET.SubElement(notations, f"{ns}technical")

    existing_el = _find_child(technical, "fingering")
    if existing_el is not None:
        if not overwrite:
            return False
        existing_el.text = str(finger)
        return True

    f_el = ET.SubElement(technical, f"{ns}fingering")
    f_el.text = str(finger)
    return True


def _note_midi_pitch(note_elem: ET.Element) -> int | None:
    pitch_el = _find_child(note_elem, "pitch")
    if pitch_el is None:
        return None
    step = _child_text(pitch_el, "step").upper()
    octave_txt = _child_text(pitch_el, "octave")
    if step not in _STEP_TO_PC or not octave_txt:
        return None
    alter_txt = _child_text(pitch_el, "alter")
    alter = int(round(float(alter_txt))) if alter_txt else 0
    return (int(octave_txt) + 1) * 12 + _STEP_TO_PC[step] + alter


def _note_tie_flags(note_elem: ET.Element) -> tuple[bool, bool]:
    has_start = False
    has_stop = False
    for child in note_elem:
        if _local_name(child.tag) == "tie":
            t = (child.attrib.get("type") or "").lower()
            if t == "start":
                has_start = True
            elif t == "stop":
                has_stop = True
    return has_start, has_stop


def annotate_musicxml_with_fingerings(
    musicxml_path: Path,
    mapping: StaffMapping,
    overwrite_existing: bool = False,
) -> int:
    """Losslessly inject biomechanical 1–5 <fingering> tags into an uncompressed MusicXML file.

    Uses direct XML DOM editing so chord <fingering> tags, layout, divisions, and
    existing human-written fingerings are preserved untouched.
    """
    musicxml_path = Path(musicxml_path)
    tree = ET.parse(str(musicxml_path))
    root = tree.getroot()

    # Preserve default MusicXML namespace cleanly if present.
    root_ns = _xml_ns(root.tag)
    if root_ns:
        ET.register_namespace("", root_ns[1:-1])

    rh_set = set(mapping.rh_staves)
    lh_set = set(mapping.lh_staves)

    # Collect (note_element, FingeringNote) per hand using global 1-based staff indices.
    hand_items: dict[Literal["RH", "LH"], list[tuple[ET.Element, FingeringNote]]] = {
        "RH": [],
        "LH": [],
    }

    part_staff_offset = 0
    for part in root:
        if _local_name(part.tag) != "part":
            continue
        divisions = 1.0
        staves_in_part = 1
        current_ql = 0.0
        last_non_chord_start_ql = 0.0

        for measure in part:
            if _local_name(measure.tag) != "measure":
                continue
            measure_start_ql = current_ql
            cursor_ql = measure_start_ql
            max_ql = measure_start_ql

            for child in measure:
                tag = _local_name(child.tag)
                if tag == "attributes":
                    div_txt = _child_text(child, "divisions")
                    if div_txt:
                        divisions = max(1e-6, float(div_txt))
                    staves_txt = _child_text(child, "staves")
                    if staves_txt:
                        staves_in_part = max(staves_in_part, int(staves_txt))
                elif tag == "backup":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt:
                        cursor_ql = max(measure_start_ql, cursor_ql - float(dur_txt) / divisions)
                elif tag == "forward":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt:
                        cursor_ql += float(dur_txt) / divisions
                        max_ql = max(max_ql, cursor_ql)
                elif tag == "note":
                    is_chord = _find_child(child, "chord") is not None
                    is_rest = _find_child(child, "rest") is not None
                    is_grace = _find_child(child, "grace") is not None
                    dur_txt = _child_text(child, "duration")
                    dur_ql = (float(dur_txt) / divisions) if dur_txt else 0.0

                    if is_chord:
                        note_start = last_non_chord_start_ql
                    else:
                        note_start = cursor_ql
                        last_non_chord_start_ql = note_start
                        cursor_ql += dur_ql
                        max_ql = max(max_ql, cursor_ql)

                    if is_rest or is_grace:
                        continue
                    has_start, has_stop = _note_tie_flags(child)
                    # Do not add duplicate fingering labels onto tie-continuation/stop-only notes.
                    if has_stop and not has_start:
                        continue

                    midi = _note_midi_pitch(child)
                    if midi is None:
                        continue

                    staff_txt = _child_text(child, "staff")
                    local_staff = int(staff_txt) if staff_txt else 1
                    staves_in_part = max(staves_in_part, local_staff)
                    global_staff = part_staff_offset + local_staff

                    existing = None if overwrite_existing else _get_existing_fingering(child)
                    fn = FingeringNote(
                        start_ql=note_start,
                        end_ql=note_start + max(0.05, dur_ql),
                        midi=midi,
                        existing_finger=existing,
                    )
                    if global_staff in rh_set:
                        hand_items["RH"].append((child, fn))
                    elif global_staff in lh_set:
                        hand_items["LH"].append((child, fn))

            current_ql = max_ql
        part_staff_offset += staves_in_part

    added_count = 0
    for hand in ("RH", "LH"):
        items = hand_items[hand]  # type: ignore[index]
        if not items:
            continue
        f_notes = [fn for _, fn in items]
        assigned = assign_hand_fingerings(f_notes, hand=hand)  # type: ignore[arg-type]
        for (note_el, fn), finger in zip(items, assigned):
            if fn.existing_finger is not None and not overwrite_existing:
                continue
            if _set_note_fingering(note_el, finger, overwrite=overwrite_existing):
                added_count += 1

    if added_count > 0:
        ET.indent(tree, space="  ")
        tree.write(str(musicxml_path), encoding="utf-8", xml_declaration=True)
    return added_count

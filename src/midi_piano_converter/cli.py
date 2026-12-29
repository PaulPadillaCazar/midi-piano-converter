"""Standalone CLI for environment checks, MusicXML/PDF/photo conversion, and MIDI re-export."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

from .config import default_config_path, load_config
from .models import JobOptions, ParsedScore, RunSummary, StaffMapping
from .musescore import detect_musescore
from .omr import default_registry
from .pipeline import convert_input, convert_musicxml, inspect_musicxml


def _parse_staff_list(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    return out


def _print_inspect_text(parsed: ParsedScore) -> None:
    ts = parsed.timeline.time_signatures[0]
    key_sig = parsed.timeline.key_signatures[0]
    tempo = parsed.timeline.tempos[0]
    print(f"File: {parsed.source_path}")
    print(f"Staves: {len(parsed.staves)}  Measures: {parsed.timeline.measure_count}  Duration (ql): {parsed.timeline.total_ql:.2f}")
    print(f"Key: {key_sig.key_name}  Time: {ts.numerator}/{ts.denominator}  Tempo: {tempo.bpm:.1f} BPM")
    print(
        f"Features: repeats={'yes' if parsed.has_repeats else 'no'}, "
        f"dynamics={'yes' if parsed.has_dynamics else 'no'}, "
        f"pedal={'yes' if parsed.has_pedal else 'no'}"
    )
    print(f"Default mapping: RH={parsed.default_mapping.rh_staves}  LH={parsed.default_mapping.lh_staves}")
    for s in parsed.staves:
        rng = f"{s.pitch_min}..{s.pitch_max}" if s.pitch_min is not None else "empty"
        print(
            f"  [{s.staff_index}] {s.part_name} (id={s.staff_id}, clef={s.clef}, "
            f"measures={s.measure_count}, notes={s.note_count}, midi={rng})"
        )
    for w in parsed.warnings:
        print(f"[{w.severity.upper()}] {w.code}: {w.message}")


def _print_summary_text(summary: RunSummary) -> None:
    print(f"Engine: {summary.engine}  (input_mode={summary.input_mode})")
    print(f"Input:  {summary.input_path}")
    print(
        f"Score:  key={summary.detected_key}  time={summary.detected_time_signature}  "
        f"tempo={summary.detected_tempo_bpm:.1f} BPM  staves={summary.staff_count}  "
        f"measures={summary.measure_count}  duration_ql={summary.total_duration_ql:.2f}"
    )
    print(
        f"Hands:  RH={summary.rh_note_count} notes (staves {summary.applied_mapping.rh_staves})  "
        f"LH={summary.lh_note_count} notes (staves {summary.applied_mapping.lh_staves})"
    )
    print(
        f"Opts:   expand_repeats={summary.expanded_repeats}  "
        f"include_expression={summary.include_expression}  "
        f"fingerings_added={summary.fingerings_added}  "
        f"elapsed={summary.elapsed_seconds:.3f}s"
    )
    print("Outputs:")
    print(f"  MusicXML:   {summary.artifacts.musicxml_path}")
    print(f"  RH MIDI:    {summary.artifacts.rh_midi}")
    print(f"  LH MIDI:    {summary.artifacts.lh_midi}")
    print(f"  Both MIDI:  {summary.artifacts.both_midi}")
    if summary.artifacts.multitrack_midi is not None:
        print(f"  Multitrack: {summary.artifacts.multitrack_midi}")
    for w in summary.warnings:
        print(f"[{w.severity.upper()}] {w.code}: {w.message}")


def _add_conversion_options(
    parser: argparse.ArgumentParser,
    default_output_to_parent: bool,
    include_omr_flags: bool,
) -> None:
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None if default_output_to_parent else Path("output"),
        help="Destination folder for retained .musicxml and .mid files.",
    )
    parser.add_argument("--song-name", default=None, help="Base filename for outputs (defaults to input stem).")
    parser.add_argument("--rh-staves", default=None, help="Comma-separated 1-based staff indices for Right Hand.")
    parser.add_argument("--lh-staves", default=None, help="Comma-separated 1-based staff indices for Left Hand.")
    parser.add_argument(
        "--expand-repeats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expand repeat signs into performance order (default: true).",
    )
    parser.add_argument(
        "--include-expression",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Translate dynamics to velocity and sustain pedal to CC64 (default: false / neutral).",
    )
    parser.add_argument(
        "--neutral-velocity",
        type=int,
        default=80,
        help="Fixed MIDI velocity used in neutral mode (default: 80).",
    )
    parser.add_argument(
        "--multitrack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also export <song_name>_multitrack.mid (MIDI Type 1; default: true).",
    )
    parser.add_argument(
        "--auto-fingering",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Inject ergonomic 1-5 <fingering> tags into missing notes in the retained MusicXML.",
    )
    parser.add_argument(
        "--single-staff-fallback",
        choices=["none", "heuristic"],
        default="none",
        help="Opt-in heuristic split when only a single staff is detected.",
    )
    if include_omr_flags:
        parser.add_argument(
            "--engine",
            default="auto",
            help="OMR engine selection: auto, audiveris, homr (or custom registered name).",
        )
        parser.add_argument(
            "--input-mode",
            choices=["auto", "musicxml", "clean_pdf", "scanned_pdf", "photo"],
            default="auto",
            help="Override automatic input classification.",
        )
        parser.add_argument("--dpi", type=int, default=None, help="PDF rasterization DPI for homr (default: config/250).")
        parser.add_argument(
            "--preprocess",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable gentle image normalization for photos and scanned PDFs (default: true).",
        )
        parser.add_argument("--timeout", type=int, default=None, help="OMR subprocess timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Print output summary as JSON.")


def _collect_env_status() -> dict[str, object]:
    cfg_path = default_config_path()
    cfg = load_config(cfg_path)
    reg = default_registry(cfg)
    engines = {name: avail.to_dict() for name, avail in reg.check_all().items()}
    musescore = detect_musescore(cfg).to_dict()
    poppler = {
        tool: shutil.which(tool)
        for tool in ("pdftoppm", "pdfinfo", "pdffonts", "pdfimages")
    }
    return {
        "config_path": str(cfg_path),
        "config_exists": cfg_path.exists(),
        "homr_device": cfg.homr_device,
        "poppler": poppler,
        "omr_engines": engines,
        "musescore": musescore,
    }


def _print_env_text(status: dict[str, object]) -> None:
    print(f"Config path: {status['config_path']} (exists={status['config_exists']})")
    print(f"homr device: {status['homr_device']}")
    print("Poppler tools:")
    for tool, path in status["poppler"].items():  # type: ignore[union-attr]
        state = path if path else "MISSING"
        print(f"  {tool}: {state}")
    print("OMR engines:")
    for name, info in status["omr_engines"].items():  # type: ignore[union-attr]
        flag = "OK" if info["available"] else "MISSING"
        print(f"  {name}: [{flag}] {info['detail']}")
    ms = status["musescore"]  # type: ignore[assignment]
    ms_flag = "OK" if ms["available"] else "MISSING"  # type: ignore[index]
    print(f"MuseScore: [{ms_flag}] {ms['detail']}")  # type: ignore[index]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piano-omr",
        description="Convert piano MusicXML, PDF, or photo scores into synchronized RH/LH MIDI files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="Check local Poppler and OMR engine availability.")
    p_env.add_argument("--json", action="store_true", help="Print environment status as JSON.")

    p_inspect = sub.add_parser("inspect", help="Inspect detected staves, timing, and markings in a MusicXML file.")
    p_inspect.add_argument("input", type=Path, help="Path to .musicxml, .xml, or .mxl file.")
    p_inspect.add_argument(
        "--expand-repeats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expand repeats before reporting duration and measure counts.",
    )
    p_inspect.add_argument("--json", action="store_true", help="Print output as JSON.")

    p_convert = sub.add_parser("convert", help="Convert MusicXML, PDF, or photo into synchronized MIDI exports.")
    p_convert.add_argument("input", type=Path, help="Path to .musicxml, .xml, .mxl, .pdf, or image file.")
    _add_conversion_options(p_convert, default_output_to_parent=False, include_omr_flags=True)

    p_reexport = sub.add_parser(
        "reexport",
        help="Re-export synchronized MIDI files from an edited MusicXML file in place.",
    )
    p_reexport.add_argument("input", type=Path, help="Path to edited .musicxml/.xml/.mxl file.")
    _add_conversion_options(p_reexport, default_output_to_parent=True, include_omr_flags=False)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "check-env":
            status = _collect_env_status()
            if args.json:
                print(json.dumps(status, indent=2))
            else:
                _print_env_text(status)
            return 0

        if args.command == "inspect":
            parsed = inspect_musicxml(args.input, expand_repeats=args.expand_repeats)
            if args.json:
                print(json.dumps(parsed.to_dict(), indent=2))
            else:
                _print_inspect_text(parsed)
            return 0

        cfg = load_config()
        output_dir: Path = args.output_dir if args.output_dir is not None else args.input.parent
        staff_mapping: StaffMapping | None = None
        if args.rh_staves is not None or args.lh_staves is not None:
            staff_mapping = StaffMapping(
                rh_staves=_parse_staff_list(args.rh_staves),
                lh_staves=_parse_staff_list(args.lh_staves),
            )

        if args.command == "reexport":
            options = JobOptions(
                output_dir=output_dir,
                song_name=args.song_name,
                expand_repeats=args.expand_repeats,
                include_expression=args.include_expression,
                neutral_velocity=args.neutral_velocity,
                export_multitrack=args.multitrack,
                auto_fingering=args.auto_fingering,
                staff_mapping=staff_mapping,
                single_staff_fallback=args.single_staff_fallback,
            )
            summary = convert_musicxml(args.input, options)
        else:
            options = JobOptions(
                output_dir=output_dir,
                song_name=args.song_name,
                expand_repeats=args.expand_repeats,
                include_expression=args.include_expression,
                neutral_velocity=args.neutral_velocity,
                export_multitrack=args.multitrack,
                auto_fingering=args.auto_fingering,
                staff_mapping=staff_mapping,
                single_staff_fallback=args.single_staff_fallback,
                engine=args.engine,
                input_mode=args.input_mode,
                preprocess_images=args.preprocess,
                pdf_dpi=args.dpi if args.dpi is not None else cfg.pdf_dpi,
                max_image_dimension=cfg.max_image_dimension,
                omr_timeout_seconds=args.timeout if args.timeout is not None else cfg.omr_timeout_seconds,
            )
            summary = convert_input(args.input, options, config=cfg)

        if args.json:
            print(json.dumps(summary.to_dict(), indent=2))
        else:
            _print_summary_text(summary)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

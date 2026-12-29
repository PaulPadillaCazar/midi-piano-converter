"""High-level end-to-end conversion pipeline (MusicXML, PDF, and photo inputs)."""

from __future__ import annotations

import inspect
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from .config import AppConfig, load_config
from .models import JobOptions, ParsedScore, RunSummary, WarningItem
from .omr import OMRCancelledError, OMRRegistry, default_registry, resolve_route
from .preprocess import PreprocessOptions, normalize_sheet_image, rasterize_pdf
from .symbolic import (
    annotate_musicxml_with_fingerings,
    export_midis,
    load_musicxml,
    split_score,
)


def inspect_musicxml(input_path: Path, expand_repeats: bool = True) -> ParsedScore:
    """Inspect a MusicXML file without writing output files."""
    return load_musicxml(Path(input_path), expand_repeats=expand_repeats)


def convert_musicxml(
    input_path: Path,
    options: JobOptions,
    *,
    engine_label: str = "musicxml-direct",
    input_mode: str = "musicxml",
    extra_warnings: list[WarningItem] | None = None,
    logs: str = "",
    elapsed_offset: float = 0.0,
) -> RunSummary:
    """Parse MusicXML, separate RH/LH, retain .musicxml, and export synchronized MIDI files."""
    start = time.perf_counter()
    input_path = Path(input_path)
    song_name = options.song_name or input_path.stem

    parsed = load_musicxml(input_path, expand_repeats=options.expand_repeats)
    rh_notes, lh_notes, pedal_events, applied_mapping, split_warnings = split_score(
        parsed=parsed,
        mapping=options.staff_mapping,
        include_expression=options.include_expression,
        neutral_velocity=options.neutral_velocity,
        single_staff_fallback=options.single_staff_fallback,
    )
    artifacts = export_midis(
        source_path=input_path,
        song_name=song_name,
        timeline=parsed.timeline,
        rh_notes=rh_notes,
        lh_notes=lh_notes,
        pedal_events=pedal_events,
        options=options,
    )

    fingerings_added = 0
    extra_note_warnings: list[WarningItem] = []
    if options.auto_fingering:
        fingerings_added = annotate_musicxml_with_fingerings(
            artifacts.musicxml_path,
            applied_mapping,
        )
        if fingerings_added > 0:
            extra_note_warnings.append(
                WarningItem(
                    code="auto_fingering_applied",
                    message=(
                        f"Added {fingerings_added} auto-generated fingering(s) to "
                        f"{artifacts.musicxml_path.name} (existing written fingerings preserved)."
                    ),
                    severity="info",
                )
            )

    elapsed = elapsed_offset + (time.perf_counter() - start)
    all_warnings = (
        list(extra_warnings or [])
        + list(parsed.warnings)
        + list(split_warnings)
        + extra_note_warnings
    )
    first_ts = parsed.timeline.time_signatures[0]
    first_key = parsed.timeline.key_signatures[0]
    first_tempo = parsed.timeline.tempos[0]

    return RunSummary(
        engine=engine_label,
        input_path=input_path,
        input_mode=input_mode,
        artifacts=artifacts,
        detected_key=first_key.key_name,
        detected_time_signature=f"{first_ts.numerator}/{first_ts.denominator}",
        detected_tempo_bpm=first_tempo.bpm,
        staff_count=len(parsed.staves),
        staves=parsed.staves,
        applied_mapping=applied_mapping,
        measure_count=parsed.timeline.measure_count,
        rh_note_count=len(rh_notes),
        lh_note_count=len(lh_notes),
        total_duration_ql=parsed.timeline.total_ql,
        has_dynamics=parsed.has_dynamics,
        has_pedal=parsed.has_pedal,
        expanded_repeats=bool(options.expand_repeats and parsed.has_repeats),
        include_expression=options.include_expression,
        warnings=all_warnings,
        elapsed_seconds=elapsed,
        logs=logs,
        fingerings_added=fingerings_added,
    )


def convert_input(
    input_path: Path,
    options: JobOptions,
    config: AppConfig | None = None,
    registry: OMRRegistry | None = None,
    log_callback: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> RunSummary:
    """Convert MusicXML, PDF (clean/scanned), or photo inputs into synchronized MIDI exports."""
    total_start = time.perf_counter()
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    cfg = config if config is not None else load_config()
    reg = registry if registry is not None else default_registry(cfg)
    song_name = options.song_name or input_path.stem

    log_lines: list[str] = []

    def _log(msg: str) -> None:
        log_lines.append(msg)
        if log_callback is not None:
            log_callback(msg)

    route = resolve_route(
        input_path=input_path,
        input_mode=options.input_mode,
        engine=options.engine,
    )
    for note in route.notes:
        _log(note)

    if route.input_mode == "musicxml":
        return convert_musicxml(
            input_path=input_path,
            options=options,
            engine_label="musicxml-direct",
            input_mode="musicxml",
            extra_warnings=route.warnings,
            logs="\n".join(log_lines),
        )

    adapter = reg.get(route.engine)
    output_dir = Path(options.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / ".omr_work" / f"{song_name}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)

    extra_warnings = list(route.warnings)
    try:
        omr_inputs: list[Path] = [input_path]

        if cancel_event is not None and cancel_event.is_set():
            raise OMRCancelledError("Conversion cancelled by user.", engine=route.engine)

        if route.needs_pdf_rasterize:
            _log(f"Rasterizing PDF at {options.pdf_dpi} DPI via pdftoppm...")
            pages = rasterize_pdf(
                pdf_path=input_path,
                out_dir=work_dir / "pages",
                dpi=options.pdf_dpi,
                timeout_seconds=min(options.omr_timeout_seconds, 180),
            )
            _log(f"Rasterized {len(pages)} page(s).")
            omr_inputs = pages

        if route.needs_image_preprocess and options.preprocess_images:
            norm_dir = work_dir / "normalized"
            norm_dir.mkdir(parents=True, exist_ok=True)
            normalized: list[Path] = []
            for idx, page_path in enumerate(omr_inputs, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise OMRCancelledError("Conversion cancelled by user.", engine=route.engine)
                norm_out = norm_dir / f"page_{idx:03d}.png"
                prep_opts = PreprocessOptions(
                    enable_perspective=route.enable_perspective,
                    enable_deskew=True,
                    enable_illumination=True,
                    enable_denoise=True,
                    max_dimension=options.max_image_dimension,
                )
                res = normalize_sheet_image(page_path, norm_out, prep_opts)
                detail = "; ".join(res.notes) if res.notes else "no adjustments needed"
                _log(f"Preprocessed page {idx}/{len(omr_inputs)}: {detail}")
                normalized.append(norm_out)
            omr_inputs = normalized

        run_kwargs: dict[str, object] = {
            "input_paths": omr_inputs,
            "work_dir": work_dir / "omr",
            "timeout_seconds": options.omr_timeout_seconds,
            "log_callback": _log,
        }
        # Stay backwards-compatible with custom adapters whose run() lacks cancel_event.
        sig = inspect.signature(adapter.run)
        if "cancel_event" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            run_kwargs["cancel_event"] = cancel_event
        omr_result = adapter.run(**run_kwargs)  # type: ignore[arg-type]
        extra_warnings.extend(omr_result.warnings)

        # Ensure retained MusicXML & MIDI exports use the original song_name (not page_001).
        export_opts = JobOptions(
            output_dir=options.output_dir,
            song_name=song_name,
            expand_repeats=options.expand_repeats,
            include_expression=options.include_expression,
            neutral_velocity=options.neutral_velocity,
            export_multitrack=options.export_multitrack,
            auto_fingering=options.auto_fingering,
            staff_mapping=options.staff_mapping,
            single_staff_fallback=options.single_staff_fallback,
            ticks_per_beat=options.ticks_per_beat,
            engine=omr_result.engine,
            input_mode=route.input_mode,  # type: ignore[arg-type]
            preprocess_images=options.preprocess_images,
            pdf_dpi=options.pdf_dpi,
            max_image_dimension=options.max_image_dimension,
            omr_timeout_seconds=options.omr_timeout_seconds,
        )
        summary = convert_musicxml(
            input_path=omr_result.musicxml_path,
            options=export_opts,
            engine_label=omr_result.engine,
            input_mode=route.input_mode,
            extra_warnings=extra_warnings,
            logs="\n".join(log_lines),
            elapsed_offset=time.perf_counter() - total_start,
        )
        # Keep the original user input_path in the summary (not the temp OMR xml path).
        summary.input_path = input_path
        return summary
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        # Remove empty .omr_work parent dir cleanly.
        work_root = output_dir / ".omr_work"
        if work_root.exists():
            try:
                work_root.rmdir()
            except OSError:
                pass

# MIDI Piano Converter

Local Linux desktop app and CLI that converts piano sheet music (**MusicXML**, **PDFs**, or **camera photos**) into synchronized Right Hand / Left Hand MIDI files ready for piano practice apps.

Runs **100% locally** — no cloud APIs or external uploads.

## Routing by Input Type

| Input | Preprocessing | Default Engine |
| :--- | :--- | :--- |
| `.musicxml`, `.xml`, `.mxl` | None (bypasses OMR) | Direct `music21` parsing |
| Clean digitally engraved `.pdf` | Auto-detected via Poppler | **Audiveris** (Flathub Flatpak or binary) |
| Scanned `.pdf` or camera photo | Rasterize (`pdftoppm`) + gentle deskew, perspective (photos), illumination flattening, bilateral denoise | **homr** (isolated `.venv-homr`, CPU) |

The OMR layer uses a pluggable `OMRAdapter` interface (`src/midi_piano_converter/omr/base.py`) so additional local engines (e.g. Score Reader) can be registered without modifying the parser or UI.

## Environment Layout

- `.venv/` — Python 3.12 virtualenv for the app, `music21`, `mido`, OpenCV headless, `PySide6`, and `pytest`.
- `.venv-homr/` — isolated Python 3.12 virtualenv for `homr[cpu]` (`onnxruntime`) so ML dependencies never conflict with other projects.
- User Flatpaks: `org.audiveris.audiveris` and `org.musescore.MuseScore`.
- Local config: `~/.config/midi-piano-converter/config.json` (editable via **Settings…** in the GUI).

## Launch Desktop GUI

```bash
.venv/bin/piano-omr-gui
```

## Standalone CLI

```bash
# Check Poppler, Audiveris, homr, and MuseScore availability
.venv/bin/piano-omr check-env

# Inspect detected staves, key/time/tempo, repeats, dynamics, pedal
.venv/bin/piano-omr inspect path/to/score.musicxml

# Convert MusicXML, PDF, or photo into retained .musicxml + synchronized MIDIs (_multitrack.mid on by default)
.venv/bin/piano-omr convert path/to/input.pdf -o ./output

# Opt out of multi-track MIDI if you only want separate RH/LH/both files
.venv/bin/piano-omr convert path/to/input.pdf -o ./output --no-multitrack

# Auto-generate ergonomic 1–5 <fingering> tags on missing notes in the retained MusicXML
.venv/bin/piano-omr convert path/to/input.pdf -o ./output --auto-fingering

# Re-export MIDIs after editing the retained .musicxml in MuseScore
.venv/bin/piano-omr reexport ./output/input.musicxml --include-expression
```

## Output Files

Every run retains the uncompressed intermediate `<song_name>.musicxml` alongside:

- `<song_name>_RH.mid`
- `<song_name>_LH.mid`
- `<song_name>_both.mid`
- `<song_name>_multitrack.mid` *(default ON — MIDI Type 1 with Tempo/Meta, `Right Hand`, and `Left Hand` tracks, ready for one-file drag-and-drop into **PianoFlow**)*

All outputs share an identical tempo/time/key map and total tick duration. Hand separation uses MusicXML staff/part structure (never a fixed Middle C cutoff); collapsed single-staff scores trigger a warning with an opt-in heuristic fallback.

## Human-in-the-Loop MuseScore & PianoFlow Workflow

1. Run **Convert** in the GUI.
2. Review the **Run Summary**, **Warnings**, and **Detected Staves & Hand Mapping** (swap/override RH & LH staves if needed).
3. Click **Open in MuseScore** to inspect or fix misread notes and save the `.musicxml`.
4. Click **Re-export MIDI from this MusicXML** to regenerate synchronized `.mid` files immediately without re-running OMR.
5. Click **Open PianoFlow** (configure `pianoflow_url` in **Settings…**) and drag `<song_name>_multitrack.mid` in to practice.

## Run Tests

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
```

"""Allow launching the GUI via `python -m midi_piano_converter.gui`."""

from __future__ import annotations

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())

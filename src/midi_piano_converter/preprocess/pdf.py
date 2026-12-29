"""PDF inspection (clean digital vs scanned) and Poppler rasterization."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass
class PdfInspection:
    page_count: int
    has_embedded_fonts: bool
    image_count: int
    large_image_count: int
    classification: Literal["clean_pdf", "scanned_pdf"]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _natural_page_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _run_poppler(cmd: list[str], timeout_seconds: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )


def _parse_page_count(pdfinfo_out: str) -> int:
    for line in pdfinfo_out.splitlines():
        if line.lower().startswith("pages:"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                try:
                    return max(1, int(parts[1].strip()))
                except ValueError:
                    pass
    return 1


def _parse_font_count(pdffonts_out: str) -> int:
    lines = [ln for ln in pdffonts_out.splitlines() if ln.strip()]
    # pdffonts prints 2 header lines: column names + dashed divider.
    if len(lines) <= 2:
        return 0
    return len(lines) - 2


def _parse_pdfimages_list(pdfimages_out: str) -> tuple[int, int]:
    """Return (total_image_count, large_image_count) from `pdfimages -list`."""
    lines = [ln for ln in pdfimages_out.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return 0, 0
    total = 0
    large = 0
    for ln in lines[2:]:
        cols = ln.split()
        # Expected columns: page num type width height ...
        if len(cols) < 5:
            continue
        try:
            width = int(cols[3])
            height = int(cols[4])
        except ValueError:
            continue
        total += 1
        if width >= 800 and height >= 1000:
            large += 1
    return total, large


def inspect_pdf(pdf_path: Path) -> PdfInspection:
    """Classify a PDF as digitally engraved (`clean_pdf`) or scanned (`scanned_pdf`)."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pdfinfo_bin = shutil.which("pdfinfo")
    pdffonts_bin = shutil.which("pdffonts")
    pdfimages_bin = shutil.which("pdfimages")

    page_count = 1
    if pdfinfo_bin:
        res = _run_poppler([pdfinfo_bin, str(pdf_path)])
        if res.returncode == 0:
            page_count = _parse_page_count(res.stdout)

    font_count = 0
    if pdffonts_bin:
        res = _run_poppler([pdffonts_bin, str(pdf_path)])
        if res.returncode == 0:
            font_count = _parse_font_count(res.stdout)

    image_count = 0
    large_image_count = 0
    if pdfimages_bin:
        res = _run_poppler([pdfimages_bin, "-list", str(pdf_path)])
        if res.returncode == 0:
            image_count, large_image_count = _parse_pdfimages_list(res.stdout)

    has_embedded_fonts = font_count > 0

    if not has_embedded_fonts and image_count >= page_count:
        classification: Literal["clean_pdf", "scanned_pdf"] = "scanned_pdf"
        reason = (
            f"No embedded fonts detected and {image_count} raster image(s) across "
            f"{page_count} page(s); treated as scanned PDF."
        )
    elif has_embedded_fonts and large_image_count >= page_count:
        classification = "scanned_pdf"
        reason = (
            f"Found {large_image_count} large page-sized raster image(s) across "
            f"{page_count} page(s) (likely OCR'd scan); treated as scanned PDF."
        )
    elif has_embedded_fonts:
        classification = "clean_pdf"
        reason = (
            f"Detected {font_count} embedded font(s) and {large_image_count} large raster "
            f"image(s) across {page_count} page(s); treated as digitally engraved PDF."
        )
    else:
        classification = "clean_pdf"
        reason = (
            f"No page-sized raster scans detected across {page_count} page(s); "
            "treated as digitally engraved PDF (vector graphics)."
        )

    return PdfInspection(
        page_count=page_count,
        has_embedded_fonts=has_embedded_fonts,
        image_count=image_count,
        large_image_count=large_image_count,
        classification=classification,
        reason=reason,
    )


def rasterize_pdf(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 250,
    timeout_seconds: int = 120,
) -> list[Path]:
    """Rasterize every page of a PDF to PNG files using Poppler's pdftoppm."""
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pdftoppm_bin = shutil.which("pdftoppm")
    if not pdftoppm_bin:
        raise RuntimeError("pdftoppm (poppler-utils) is not installed or not on PATH.")

    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / "page"
    cmd = [pdftoppm_bin, "-png", "-r", str(int(dpi)), str(pdf_path), str(prefix)]

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"pdftoppm timed out after {timeout_seconds}s on {pdf_path}") from exc

    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"pdftoppm failed (exit {res.returncode}): {detail}")

    pages = sorted(out_dir.glob("page-*.png"), key=_natural_page_sort_key)
    if not pages:
        raise RuntimeError(f"pdftoppm produced no PNG pages for {pdf_path}")
    return pages

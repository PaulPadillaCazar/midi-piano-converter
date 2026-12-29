"""Automated tests for PDF inspection/rasterization and gentle image normalization."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from midi_piano_converter.preprocess import (
    PreprocessOptions,
    inspect_pdf,
    normalize_sheet_image,
    rasterize_pdf,
)


def _draw_synthetic_staff(width: int = 900, height: int = 600) -> tuple[np.ndarray, list[int]]:
    """Draw a clean white sheet containing two 5-line staves, ledger lines, stems, and noteheads."""
    canvas = np.full((height, width), 248, dtype=np.uint8)
    staff_rows: list[int] = []
    for base_y in (160, 340):
        for k in range(5):
            y = base_y + k * 14
            cv2.line(canvas, (80, y), (width - 80, y), 25, thickness=2)
            staff_rows.append(y)
        # Draw ledger lines, noteheads, and thin vertical stems.
        for x in (180, 300, 420, 560, 680):
            ny = base_y + 28
            cv2.ellipse(canvas, (x, ny), (9, 6), -20, 0, 360, 15, thickness=-1)
            cv2.line(canvas, (x + 8, ny), (x + 8, ny - 48), 20, thickness=2)
        # Extra ledger line below staff.
        ly = base_y + 5 * 14 + 14
        cv2.line(canvas, (282, ly), (318, ly), 25, thickness=2)
        staff_rows.append(ly)
    return canvas, staff_rows


def test_normalize_deskew_illumination_and_preserves_staff_lines(tmp_path: Path) -> None:
    clean, staff_rows = _draw_synthetic_staff()
    h, w = clean.shape

    # Apply known skew (+3.5 deg means clockwise tilt in OpenCV coordinates; -3.5° restores it).
    center = (w * 0.5, h * 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, 3.5, 1.0)
    skewed = cv2.warpAffine(clean, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=248)

    # Apply strong left-to-right shadow gradient + mild camera sensor noise.
    grad = np.linspace(0.58, 1.0, w, dtype=np.float32)[None, :]
    shaded = np.clip(skewed.astype(np.float32) * grad, 0, 255)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 5.0, size=shaded.shape).astype(np.float32)
    noisy = np.clip(shaded + noise, 0, 255).astype(np.uint8)

    in_path = tmp_path / "photo_skewed.png"
    out_path = tmp_path / "photo_clean.png"
    Image.fromarray(noisy, mode="L").save(in_path)

    res = normalize_sheet_image(
        in_path,
        out_path,
        PreprocessOptions(enable_perspective=False, enable_deskew=True, enable_illumination=True, enable_denoise=True),
    )

    assert out_path.exists()
    assert res.applied_perspective is False
    # Correcting a +3.5° CCW OpenCV rotation requires about -3.5° rotation back.
    assert abs(res.skew_angle_deg - (-3.5)) <= 1.0

    out_img = np.array(Image.open(out_path).convert("L"))
    # Background uniformity should improve dramatically left vs right.
    in_bg_diff = abs(float(np.median(noisy[20:70, 20:160])) - float(np.median(noisy[20:70, -160:-20])))
    out_bg_diff = abs(float(np.median(out_img[20:70, 20:160])) - float(np.median(out_img[20:70, -160:-20])))
    assert out_bg_diff < in_bg_diff * 0.25

    # Thin horizontal staff lines must remain dark and intact across the width.
    retained_dark_ratios = []
    for y in staff_rows[:5]:  # Upper 5-line staff
        row_strip = out_img[max(0, y - 3) : min(h, y + 4), 120 : w - 120]
        dark_cols = (row_strip.min(axis=0) < 120).mean()
        retained_dark_ratios.append(float(dark_cols))
    assert min(retained_dark_ratios) > 0.75


def test_perspective_correction_triggers_on_tilted_page(tmp_path: Path) -> None:
    h, w = 800, 700
    bg = np.full((h, w), 40, dtype=np.uint8)
    src_sheet, _ = _draw_synthetic_staff(width=500, height=620)
    src_pts = np.array([[0, 0], [499, 0], [499, 619], [0, 619]], dtype=np.float32)
    dst_pts = np.array([[120, 70], [600, 105], [635, 725], [75, 690]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_sheet = cv2.warpPerspective(src_sheet, mat, (w, h), borderValue=0)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    bg[mask == 255] = warped_sheet[mask == 255]

    in_path = tmp_path / "tilted_photo.png"
    out_path = tmp_path / "rectified.png"
    Image.fromarray(bg, mode="L").save(in_path)

    res = normalize_sheet_image(in_path, out_path, PreprocessOptions(enable_perspective=True))
    assert res.applied_perspective is True
    assert out_path.exists()
    out_img = np.array(Image.open(out_path).convert("L"))
    # Rectified output should be mostly bright paper instead of dark desk border.
    assert float(np.median(out_img)) > 200.0


def test_rasterize_and_inspect_image_pdf(tmp_path: Path) -> None:
    img, _ = _draw_synthetic_staff(width=900, height=1100)
    pdf_path = tmp_path / "scanned.pdf"
    Image.fromarray(img, mode="L").save(pdf_path, "PDF", resolution=150.0)

    info = inspect_pdf(pdf_path)
    assert info.page_count == 1
    assert info.classification == "scanned_pdf"

    pages = rasterize_pdf(pdf_path, tmp_path / "pages", dpi=150)
    assert len(pages) == 1
    assert pages[0].exists()
    assert pages[0].suffix == ".png"


def test_inspect_pdf_classifies_clean_digital_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "digital.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        exe = Path(cmd[0]).name
        if exe == "pdfinfo":
            out = "Title: Test Score\nPages: 2\n"
        elif exe == "pdffonts":
            out = (
                "name                                 type              encoding\n"
                "------------------------------------ ----------------- --------\n"
                "Bravura                              CID TrueType      Identity-H\n"
                "Edwin-Roman                          TrueType          WinAnsi\n"
            )
        elif exe == "pdfimages":
            out = (
                "page   num  type   width height\n"
                "-------------------------------\n"
            )
        else:
            out = ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    with patch("midi_piano_converter.preprocess.pdf._run_poppler", side_effect=fake_run):
        info = inspect_pdf(pdf_path)
    assert info.page_count == 2
    assert info.has_embedded_fonts is True
    assert info.image_count == 0
    assert info.classification == "clean_pdf"

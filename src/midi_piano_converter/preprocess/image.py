"""Gentle, staff-line-preserving image normalization for photos and scanned sheet music."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class PreprocessOptions:
    enable_perspective: bool = True
    enable_deskew: bool = True
    enable_illumination: bool = True
    enable_denoise: bool = True
    max_dimension: int = 2400
    max_skew_deg: float = 10.0


@dataclass
class PreprocessResult:
    input_path: Path
    output_path: Path
    applied_perspective: bool
    skew_angle_deg: float
    original_size: tuple[int, int]  # (width, height)
    output_size: tuple[int, int]  # (width, height)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["input_path"] = str(self.input_path)
        data["output_path"] = str(self.output_path)
        return data


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as (top-left, top-right, bottom-right, bottom-left)."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _try_perspective_correction(gray: np.ndarray) -> tuple[np.ndarray, bool, str | None]:
    """Detect a clear bright sheet-of-paper quad on a darker background and rectify it."""
    h, w = gray.shape[:2]
    total_area = float(h * w)
    scale = 1.0
    max_side = max(h, w)
    if max_side > 800:
        scale = 800.0 / max_side
        small = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray.copy()

    sh, sw = small.shape[:2]
    # Guard: if the outer border is already mostly bright paper, skip perspective warp
    # so we never accidentally crop a flat scan to a single music system or border box.
    border_pixels = np.concatenate([small[0, :], small[-1, :], small[:, 0], small[:, -1]])
    inner = small[int(sh * 0.2) : int(sh * 0.8), int(sw * 0.2) : int(sw * 0.8)]
    if float(np.median(border_pixels)) > float(np.median(inner)) - 25.0:
        return gray, False, None

    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    # Threshold between background median and interior paper median to isolate the sheet cleanly.
    thresh_val = 0.5 * (float(np.median(border_pixels)) + float(np.median(inner)))
    _, mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, False, None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    small_area = float(sh * sw)
    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if not (0.25 * small_area <= area <= 0.96 * small_area):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        pts_small = approx.reshape(4, 2).astype(np.float32)
        pts = _order_corners(pts_small / scale)
        # Skip if corners are already nearly aligned with the image frame.
        margin_x = 0.02 * w
        margin_y = 0.02 * h
        expected = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        if np.all(np.abs(pts - expected) < np.array([margin_x, margin_y])):
            return gray, False, None

        # Validate brightness contrast inside vs outside the candidate quad.
        quad_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillConvexPoly(quad_mask, pts_small.astype(np.int32), 255)
        inside_med = float(np.median(small[quad_mask == 255]))
        outside_vals = small[quad_mask == 0]
        if outside_vals.size == 0:
            continue
        outside_med = float(np.median(outside_vals))
        if inside_med - outside_med < 25.0:
            continue

        tl, tr, br, bl = pts
        width_top = float(np.linalg.norm(tr - tl))
        width_bot = float(np.linalg.norm(br - bl))
        height_left = float(np.linalg.norm(bl - tl))
        height_right = float(np.linalg.norm(br - tr))
        out_w = max(1, int(round(max(width_top, width_bot))))
        out_h = max(1, int(round(max(height_left, height_right))))
        if out_w * out_h < 0.15 * total_area:
            continue

        dst = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(
            gray,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        return warped, True, f"Perspective corrected ({w}x{h} -> {out_w}x{out_h})."

    return gray, False, None


def _estimate_skew_angle(gray: np.ndarray, max_skew_deg: float = 10.0) -> float:
    """Estimate page skew using coarse-to-fine horizontal projection variance."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 1000:
        scale = 1000.0 / max_side
        small = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray.copy()

    # Invert darkness map focusing on ink relative to local paper background.
    bg = cv2.GaussianBlur(small, (51, 51), 0)
    norm = cv2.divide(small, np.maximum(bg, 1), scale=255)
    inv = np.clip(255.0 - norm.astype(np.float32), 0.0, 255.0)
    # Suppress tiny sensor noise below threshold before projection scoring.
    inv[inv < 25.0] = 0.0
    if float(inv.sum()) < 100.0:
        return 0.0

    sh, sw = inv.shape[:2]
    center = (sw * 0.5, sh * 0.5)

    def score_angle(angle: float) -> float:
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            inv,
            rot,
            (sw, sh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        row_sums = rotated.sum(axis=1)
        return float(np.var(row_sums))

    coarse_angles = np.arange(-max_skew_deg, max_skew_deg + 0.01, 1.0)
    best_angle = max(coarse_angles, key=lambda a: score_angle(float(a)))

    fine_min = max(-max_skew_deg, float(best_angle) - 1.0)
    fine_max = min(max_skew_deg, float(best_angle) + 1.0)
    fine_angles = np.arange(fine_min, fine_max + 0.001, 0.1)
    best_angle = max(fine_angles, key=lambda a: score_angle(float(a)))
    return float(round(best_angle, 2))


def _rotate_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    center = (w * 0.5, h * 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        rot,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _normalize_illumination_and_contrast(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting and gently stretch compressed contrast without hard binarization."""
    h, w = gray.shape[:2]
    k = max(51, int(min(h, w) * 0.06) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)

    p_low = float(np.percentile(norm, 0.5))
    p_high = float(np.percentile(norm, 98.0))
    span = p_high - p_low
    if span > 10.0 and (p_low > 20.0 or p_high < 245.0):
        stretched = (norm.astype(np.float32) - p_low) * (255.0 / span)
        norm = np.clip(stretched, 0.0, 255.0).astype(np.uint8)
    return norm


def normalize_sheet_image(
    input_path: Path,
    output_path: Path,
    options: PreprocessOptions | None = None,
) -> PreprocessResult:
    """Normalize a sheet-music image while preserving thin staff lines, ledger lines, and stems."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    opts = options if options is not None else PreprocessOptions()
    notes: list[str] = []

    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        orig_w, orig_h = img.size
        gray = np.array(img, dtype=np.uint8)

    h, w = gray.shape[:2]
    if max(h, w) > opts.max_dimension:
        scale = opts.max_dimension / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        notes.append(f"Downscaled from {w}x{h} to {new_w}x{new_h} (max_dimension={opts.max_dimension}).")

    applied_perspective = False
    if opts.enable_perspective:
        gray, applied_perspective, p_note = _try_perspective_correction(gray)
        if p_note:
            notes.append(p_note)

    skew_angle = 0.0
    if opts.enable_deskew:
        est_angle = _estimate_skew_angle(gray, max_skew_deg=opts.max_skew_deg)
        if 0.25 <= abs(est_angle) <= opts.max_skew_deg:
            gray = _rotate_image(gray, est_angle)
            skew_angle = est_angle
            notes.append(f"Deskewed by {est_angle:+.2f} deg.")

    if opts.enable_illumination:
        gray = _normalize_illumination_and_contrast(gray)
        notes.append("Applied illumination flattening and gentle contrast stretch.")

    if opts.enable_denoise:
        # Edge-preserving bilateral filter removes paper grain while preserving 1-2px staff lines & stems.
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=18)
        notes.append("Applied line-preserving bilateral denoising.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray, mode="L").save(output_path, format="PNG")
    out_h, out_w = gray.shape[:2]

    return PreprocessResult(
        input_path=input_path,
        output_path=output_path,
        applied_perspective=applied_perspective,
        skew_angle_deg=skew_angle,
        original_size=(orig_w, orig_h),
        output_size=(out_w, out_h),
        notes=notes,
    )

"""
Regression tests for the most common real-world scale-bar OCR failure mode:
a burnt-in label positioned too close to -- or touching -- the bar graphic
it describes.

BACKLOG.md asked for a documentation-only entry here, but the failure mode
it describes ("Tesseract tends to misread") turned out to have two distinct,
reproducible shapes once actually measured against calibrate() with a real
Tesseract install, not one:

1. With the label close to the bar but not touching it, `_bar_candidates()`
   still finds the bar as its own connected component, but every OCR
   preprocessing attempt in `_ocr_votes()` fails to parse a value out of the
   cropped region -- `calibrate()` returns `ok=False` with
   note="scale bar found but label unreadable".
2. Pushed closer still, the label's pixels touch the bar's and
   `cv2.connectedComponentsWithStats` merges them into one blob. That merged
   blob fails `_bar_candidates()`'s solid-rectangle check (fill < 0.72), so
   the bar is often never located at all -- `calibrate()` returns `ok=False`
   with note="no scale bar found". The *geometry* stage gives up before OCR
   is even invoked, not Tesseract.

   Since the I-beam pass was added (`_ibeam_candidates()`, for bars drawn
   with end serifs), a merged blob can instead be recognised by its shaft,
   so at some gaps the bar *is* located and the run stops at the OCR stage
   with note="scale bar found but label unreadable". Which of the two notes
   comes back depends on whether the fused glyph still reads as a shaft, so
   the tests below pin the part that matters -- no calibration is returned
   either way -- rather than the particular diagnostic.

Both leave `nm_per_px` as `None`, which is exactly the situation
`--nm-per-px` (CLI) / `manual_nm_per_px` (library) exists for -- this file
also pins that the manual escape hatch keeps working when the automatic read
cannot. See the "Scale-bar OCR troubleshooting" section of the README and
the "Common setup problems" section of CONTRIBUTING.md for the user-facing
writeup of the same measurements.

These tests need a working Tesseract binary (like test_pipeline_smoke.py);
without one, every one of them fails with
"scale bar found but label unreadable" per CONTRIBUTING.md step 3 -- that is
a missing-OCR-binary failure, not a regression in this file.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from nanometrix.calibration import calibrate
from nanometrix.synth import SynthConfig, _format_scale_label, _load_font

LENGTH_NM = 100.0
NM_PER_PX = 0.5


def _bar_and_label_image(gap_px: float, seed: int = 0) -> np.ndarray:
    """Build a minimal micrograph-like image with one scale bar and its
    label, `gap_px` apart vertically.

    This mirrors `nanometrix.synth._draw_scale_bar()` closely enough to be a
    faithful stand-in (same font, same label text, same plate-then-bar-then-
    label draw order) but exposes the one knob that function does not: the
    vertical gap between the bottom of the label text and the top of the bar
    it sits above. A real instrument's annotation layout is burnt in at a
    fixed gap nanometrix has no control over, so reproducing "what happens as
    that gap shrinks" needs a dedicated fixture, not a `SynthConfig` field.
    """
    cfg = SynthConfig(seed=seed)
    rng = np.random.default_rng(seed)
    width, height = cfg.width, cfg.height

    background = np.clip(rng.normal(120, 8, (height, width)), 0, 255).astype(np.uint8)
    pil = Image.fromarray(background).convert("L")
    draw = ImageDraw.Draw(pil)

    length_px = LENGTH_NM / NM_PER_PX
    bar_h = max(4, int(round(height * 0.009)))
    margin = int(round(height * 0.035))
    x1 = width - margin
    x0 = x1 - (length_px - 1)
    y1 = height - margin
    y0 = y1 - bar_h

    font_px = max(13, int(round(height * 0.030)))
    font = _load_font(font_px)
    label = _format_scale_label(LENGTH_NM)
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]

    plate_pad = max(6, font_px // 3)
    plate = [
        min(x0, x1 - tw) - plate_pad,
        y0 - th - plate_pad * 2,
        x1 + plate_pad,
        y1 + plate_pad,
    ]
    draw.rectangle(plate, fill=0)
    draw.rectangle([x0, y0, x1, y1], fill=255)
    draw.text(((x0 + x1) / 2 - tw / 2, y0 - th - gap_px), label, fill=255, font=font)

    return np.asarray(pil, dtype=np.uint8)


# --------------------------------------------------------------------------
# positive control: a normal gap still reads cleanly
# --------------------------------------------------------------------------

def test_wide_gap_reads_correctly():
    """Sanity check that this fixture is a fair test of real layouts, not one
    that is broken (or biased toward failure) by construction."""
    cal = calibrate(_bar_and_label_image(gap_px=16))
    assert cal.ok
    assert cal.label_text == "100 nm"
    assert cal.nm_per_px == pytest.approx(NM_PER_PX)


# --------------------------------------------------------------------------
# failure mode 1: bar found, label unreadable
# --------------------------------------------------------------------------

@pytest.mark.parametrize("gap_px", [6, 7])
def test_close_label_is_detected_but_unreadable(gap_px):
    cal = calibrate(_bar_and_label_image(gap_px=gap_px))
    assert not cal.ok
    assert cal.nm_per_px is None
    assert cal.note == "scale bar found but label unreadable"


# --------------------------------------------------------------------------
# failure mode 2: label merges into the bar, geometry fails first
# --------------------------------------------------------------------------

@pytest.mark.parametrize("gap_px", [0, 3, 5])
def test_touching_label_prevents_bar_detection(gap_px):
    cal = calibrate(_bar_and_label_image(gap_px=gap_px))
    assert not cal.ok
    assert cal.nm_per_px is None
    # Never a wrong number: the run stops either at geometry or at OCR.
    assert cal.note in ("no scale bar found",
                        "scale bar found but label unreadable")


# --------------------------------------------------------------------------
# the documented fallback keeps working in both failure modes
# --------------------------------------------------------------------------

@pytest.mark.parametrize("gap_px", [6, 0])
def test_manual_nm_per_px_recovers_calibration_despite_touching_label(gap_px):
    cal = calibrate(_bar_and_label_image(gap_px=gap_px), manual_nm_per_px=0.37)
    assert cal.ok
    assert cal.source == "manual"
    assert cal.nm_per_px == pytest.approx(0.37)

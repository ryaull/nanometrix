"""
Tests for cli.py's --confidence-threshold flag (BACKLOG.md: "Add a
--confidence-threshold CLI flag that warns (or exits non-zero) when
scale-bar OCR confidence falls below a user-set bar.").

`analyze()` already carries a *fixed* low-confidence warning at 0.45 (see
nanometrix/pipeline.py), surfaced only as a line inside `result.report()`/
`result.warnings`. That is not scriptable: a caller who wants CI, or a batch
job, to actually *fail* when a scale bar was read shakily has no non-zero
exit to key off, and no way to pick their own bar instead of the hardcoded
0.45. `--confidence-threshold` adds both: a user-chosen bar, a stderr
message naming the image and the confidence that tripped it, and a non-zero
exit code -- reusing the same "report it, keep going, fail at the end"
pattern already used for a corrupt image in a batch (see
test_image_validation.py).

`cli.low_confidence_warning()` is the pure decision function; it is tested
directly against constructed `Calibration`/`AnalysisResult` objects (no
image or OCR engine needed, mirroring test_calibration.py's style) and then
once more end-to-end against a real sample image that this repo's own
bundled scale bar actually reads with less-than-perfect OCR agreement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cli import low_confidence_warning, main as cli_main
from nanometrix import AnalysisResult
from nanometrix.calibration import Calibration
from nanometrix.segmentation import SegmentationResult

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

# Confirmed (see calibrate() docstring/console check) to read its "100 nm"
# label with split OCR votes -> confidence 0.5556, deterministically, on
# every run -- a real low-confidence image, not a mocked one.
DENSE_SAMPLE = SAMPLES_DIR / "sem_dense_40nm.png"
# Reads cleanly at confidence 1.0.
CLEAN_SAMPLE = SAMPLES_DIR / "sem_au_40nm.png"


def _make_result(calibration: Calibration) -> AnalysisResult:
    """A minimal AnalysisResult carrying just the calibration under test --
    everything low_confidence_warning() looks at, nothing it needs a real
    image or segmentation run to produce."""
    empty_labels = np.zeros((1, 1), dtype=np.int32)
    seg = SegmentationResult(
        labels=empty_labels, binary=empty_labels.astype(bool),
        polarity="bright", n_raw=0, n_kept=0,
        n_border_removed=0, n_shape_rejected=0, estimated_radius_px=0.0,
    )
    return AnalysisResult(
        particles=pd.DataFrame(), stats=None, calibration=calibration,
        segmentation=seg, labels=empty_labels, unit="px", size_column="ecd_px",
    )


# --------------------------------------------------------------------------
# low_confidence_warning(): pure decision logic
# --------------------------------------------------------------------------

def test_no_warning_when_threshold_is_unset():
    cal = Calibration(nm_per_px=0.5, source="ocr", confidence=0.1)
    result = _make_result(cal)
    assert low_confidence_warning("img.png", result, None) is None


def test_no_warning_when_confidence_meets_threshold():
    cal = Calibration(nm_per_px=0.5, source="ocr", confidence=0.8)
    result = _make_result(cal)
    assert low_confidence_warning("img.png", result, 0.6) is None


def test_no_warning_when_confidence_exactly_equals_threshold():
    cal = Calibration(nm_per_px=0.5, source="ocr", confidence=0.6)
    result = _make_result(cal)
    assert low_confidence_warning("img.png", result, 0.6) is None


def test_warning_when_confidence_below_threshold():
    cal = Calibration(nm_per_px=0.5, source="ocr", confidence=0.3,
                      label_text="100 nm")
    result = _make_result(cal)
    msg = low_confidence_warning("img.png", result, 0.6)
    assert msg is not None
    assert "img.png" in msg
    assert "0.30" in msg
    assert "0.60" in msg
    assert "100 nm" in msg


def test_no_warning_for_manual_calibration_regardless_of_threshold():
    """--nm-per-px calibration is trusted outright (confidence fixed at 1.0
    by calibrate()), but even if it weren't, a manual value was never read
    by OCR and so should never trip an *OCR confidence* bar."""
    cal = Calibration(nm_per_px=0.5, source="manual", confidence=1.0)
    result = _make_result(cal)
    assert low_confidence_warning("img.png", result, 0.99) is None


def test_no_warning_when_scale_bar_unreadable():
    """An unread scale bar (source='none') already gets its own unconditional
    warning from analyze(); --confidence-threshold should not double up on
    an image that has no OCR confidence value to compare at all."""
    cal = Calibration(nm_per_px=None, source="none", confidence=0.0)
    result = _make_result(cal)
    assert low_confidence_warning("img.png", result, 0.9) is None


# --------------------------------------------------------------------------
# end-to-end through the CLI
# --------------------------------------------------------------------------

def test_cli_exits_nonzero_below_threshold_on_real_low_confidence_image(tmp_path):
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "0.6",
    ])
    assert exit_code == 1


def test_cli_exits_zero_above_threshold_on_real_low_confidence_image(tmp_path):
    # Same image, but a bar its 0.5556 confidence still clears.
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "0.4",
    ])
    assert exit_code == 0


def test_cli_prints_warning_to_stderr_with_image_name(tmp_path, capsys):
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "0.6",
    ])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert DENSE_SAMPLE.name in captured.err
    assert "0.60" in captured.err


def test_cli_exits_zero_without_the_flag_on_the_same_image(tmp_path):
    # Without --confidence-threshold, the shaky OCR read is still only the
    # pipeline's own warning line inside the report -- not a failing run.
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
    ])
    assert exit_code == 0


def test_cli_exits_zero_on_a_cleanly_read_image_with_a_strict_threshold(tmp_path):
    exit_code = cli_main([
        str(CLEAN_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "0.95",
    ])
    assert exit_code == 0


def test_cli_rejects_out_of_range_threshold(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli_main([
            str(CLEAN_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
            "--confidence-threshold", "1.5",
        ])
    assert "--confidence-threshold" in capsys.readouterr().err


def test_cli_batch_reports_nonzero_when_any_image_is_below_threshold(tmp_path):
    """A folder with a mix of confidently- and shakily-read images should
    still analyse every image (mirroring the corrupt-file batch behaviour)
    but the run as a whole must be reported as failing."""
    summary_path = tmp_path / "summary.csv"
    image_files = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() == ".png"
    )
    exit_code = cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out"), "--no-figures",
        "--summary", str(summary_path), "--confidence-threshold", "0.6",
    ])
    assert exit_code == 1
    # Every image was still analysed, despite the one low-confidence image
    # tripping the threshold -- the whole batch is not aborted early.
    summary = pd.read_csv(summary_path)
    assert len(summary) == len(image_files)
    assert set(summary["image"]) == {p.name for p in image_files}

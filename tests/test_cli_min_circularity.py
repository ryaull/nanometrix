"""
Tests for cli.py's --min-circularity flag (BACKLOG.md: "cli.py's
--confidence-threshold and analyze()'s own fixed 0.45 warning both key off
scale-bar OCR confidence, but there is no equivalent check for segmentation
quality itself ... Consider a --min-circularity (or similar) CLI flag with
the same 'report it, keep analysing the rest, fail at the end' pattern
already used for low OCR confidence and corrupt files.").

`analyze()` already carries a *fixed* low-circularity warning at 0.80 mean
circularity (see nanometrix/pipeline.py), surfaced only as a line inside
`result.report()`/`result.warnings`. That is not scriptable: a caller who
wants CI, or a batch job, to actually *fail* when touching particles were
not fully separated (the main cause of a low mean circularity) has no
non-zero exit to key off, and no way to pick their own bar instead of the
hardcoded 0.80. `--min-circularity` adds both, mirroring
`--confidence-threshold` exactly: a user-chosen bar, a stderr message
naming the image and the circularity that tripped it, and a non-zero exit
code, reusing the same "report it, keep going, fail at the end" pattern
already used for a corrupt image in a batch (see test_image_validation.py)
and for low OCR confidence (see test_cli_confidence_threshold.py).

`cli.low_circularity_warning()` is the pure decision function; it is tested
directly against constructed `AnalysisResult` objects (no image needed) and
then once more end-to-end against real bundled sample images -- one whose
real segmentation genuinely produces a lower mean circularity than the
rest, not a mocked-up value.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cli import low_circularity_warning, main as cli_main
from nanometrix import AnalysisResult
from nanometrix.calibration import Calibration
from nanometrix.segmentation import SegmentationResult

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

# Confirmed (see the module docstring / a direct analyze() run against this
# repo's bundled samples) to segment at mean circularity ~0.8886,
# deterministically -- the lowest of the five bundled samples, because its
# density means not every touching pair gets fully separated by the
# watershed split. A real low-circularity image, not a mocked one.
DENSE_SAMPLE = SAMPLES_DIR / "sem_dense_40nm.png"
# Segments cleanly at mean circularity ~0.9489.
CLEAN_SAMPLE = SAMPLES_DIR / "sem_au_40nm.png"


def _make_result(circularity: float | None, n_shape_rejected: int = 0,
                 n_particles: int = 10) -> AnalysisResult:
    """A minimal AnalysisResult carrying just the shape/segmentation fields
    low_circularity_warning() looks at, without needing a real image or
    segmentation run."""
    empty_labels = np.zeros((1, 1), dtype=np.int32)
    seg = SegmentationResult(
        labels=empty_labels, binary=empty_labels.astype(bool),
        polarity="bright", n_raw=n_particles, n_kept=n_particles,
        n_border_removed=0, n_shape_rejected=n_shape_rejected,
        estimated_radius_px=0.0,
    )
    shape = {} if circularity is None else {
        "circularity": circularity, "aspect_ratio": 1.0, "solidity": 1.0,
    }
    particles = (
        pd.DataFrame() if circularity is None
        else pd.DataFrame({"circularity": [circularity] * n_particles})
    )
    cal = Calibration(nm_per_px=0.5, source="manual", confidence=1.0)
    return AnalysisResult(
        particles=particles, stats=None, calibration=cal,
        segmentation=seg, labels=empty_labels, unit="px", size_column="ecd_px",
        shape=shape,
    )


# --------------------------------------------------------------------------
# low_circularity_warning(): pure decision logic
# --------------------------------------------------------------------------

def test_no_warning_when_threshold_is_unset():
    result = _make_result(circularity=0.5)
    assert low_circularity_warning("img.png", result, None) is None


def test_no_warning_when_circularity_meets_threshold():
    result = _make_result(circularity=0.9)
    assert low_circularity_warning("img.png", result, 0.8) is None


def test_no_warning_when_circularity_exactly_equals_threshold():
    result = _make_result(circularity=0.8)
    assert low_circularity_warning("img.png", result, 0.8) is None


def test_warning_when_circularity_below_threshold():
    result = _make_result(circularity=0.6, n_shape_rejected=4, n_particles=20)
    msg = low_circularity_warning("img.png", result, 0.8)
    assert msg is not None
    assert "img.png" in msg
    assert "0.60" in msg
    assert "0.80" in msg
    assert "4 rejected" in msg
    assert "20 kept" in msg


def test_no_warning_when_no_particles_measured():
    """An image where every region was rejected already gets its own
    unconditional "No particles survived..." warning from analyze() -- there
    is no mean circularity to compare, so --min-circularity should not also
    fire (or crash) on it."""
    result = _make_result(circularity=None)
    assert low_circularity_warning("img.png", result, 0.8) is None


# --------------------------------------------------------------------------
# end-to-end through the CLI
# --------------------------------------------------------------------------

def test_cli_exits_nonzero_below_threshold_on_real_low_circularity_image(tmp_path):
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.90",
    ])
    assert exit_code == 1


def test_cli_exits_zero_above_threshold_on_real_low_circularity_image(tmp_path):
    # Same image, but a bar its ~0.8886 mean circularity still clears.
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.80",
    ])
    assert exit_code == 0


def test_cli_prints_warning_to_stderr_with_image_name(tmp_path, capsys):
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.90",
    ])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert DENSE_SAMPLE.name in captured.err
    assert "0.90" in captured.err


def test_cli_exits_zero_without_the_flag_on_the_same_image(tmp_path):
    # Without --min-circularity, the lower circularity is still only the
    # pipeline's own warning line inside the report -- not a failing run.
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
    ])
    assert exit_code == 0


def test_cli_exits_zero_on_a_cleanly_segmented_image_with_a_strict_threshold(tmp_path):
    exit_code = cli_main([
        str(CLEAN_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.93",
    ])
    assert exit_code == 0


def test_cli_rejects_out_of_range_threshold(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli_main([
            str(CLEAN_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
            "--min-circularity", "1.5",
        ])
    assert "--min-circularity" in capsys.readouterr().err


def test_cli_batch_reports_nonzero_when_any_image_is_below_threshold(tmp_path):
    """A folder with a mix of well- and poorly-segmented images should still
    analyse every image (mirroring the corrupt-file and low-OCR-confidence
    batch behaviour) but the run as a whole must be reported as failing."""
    summary_path = tmp_path / "summary.csv"
    image_files = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() == ".png"
    )
    exit_code = cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out"), "--no-figures",
        "--summary", str(summary_path), "--min-circularity", "0.90",
    ])
    assert exit_code == 1
    # Every image was still analysed, despite the one low-circularity image
    # tripping the threshold -- the whole batch is not aborted early.
    summary = pd.read_csv(summary_path)
    assert len(summary) == len(image_files)
    assert set(summary["image"]) == {p.name for p in image_files}


def test_cli_both_thresholds_can_fail_independently(tmp_path):
    """--confidence-threshold and --min-circularity are independent checks;
    passing both should not mask one failure with the other's pass, nor
    double-fail silently -- the run just exits non-zero either way."""
    exit_code = cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "0.1", "--min-circularity", "0.90",
    ])
    # Confidence threshold (0.1) is cleared, but circularity (0.90) is not.
    assert exit_code == 1

"""
Regression tests closing two specific coverage gaps identified in
`cli.py` (BACKLOG.md: "`cli.py` is 88% line-covered; the two largest
untested stretches are both real behaviour, not dead code: the `--demo`
flag's path ... never exercises its own low-confidence/low-circularity
stderr-warning branches ... and the `--workers`>1 parallel path's per-file
... handling ... isn't covered by `test_cli_workers.py` either").

Measured directly (`pytest --cov=cli --cov-report=term-missing
tests/test_cli*.py`) before writing anything here, rather than assumed:

* `--demo` had *no* end-to-end test at all anywhere in the suite -- not
  just the warning branches the backlog item names, but the entire
  `main()` `if args.demo:` block (then lines 397-419). `test_demo_runs_*`
  below covers the plain, no-threshold path; `test_demo_trips_*` covers
  the `--min-circularity` warning.

* The `--demo` *confidence* warning turned out to be unreachable, not
  merely untested: `--demo` always analyses the exact same hardcoded
  `SynthConfig(seed=7, ...)` image (confirmed deterministic by running it
  three times), whose scale-bar OCR reads '100 nm' with confidence 1.00
  every time -- and `--confidence-threshold` is validated to the closed
  range [0.0, 1.0], so `cal.confidence >= threshold` (see
  `low_confidence_warning()`) is always true at the maximum allowed
  threshold. There is no config/threshold combination that trips it
  without changing what `--demo` itself generates, which is out of scope
  for a coverage regression test. `test_demo_cannot_trip_confidence_*`
  below pins this as a real, verified fact (not a skipped assumption).

* The `--workers`>1 parallel path's warning-print branches (inside
  `_process_parallel`'s `try` block, where `low_confidence_warning()`/
  `low_circularity_warning()` are checked per-file) were genuinely
  untested: `test_cli_workers.py`'s existing corrupt-image test only
  exercises the `except ValueError` branch of that same function, and
  neither `test_cli_confidence_threshold.py` nor
  `test_cli_min_circularity.py` ever pass `--workers` > 1.
  `test_workers_parallel_path_trips_*` below drives both warnings through
  the parallel path specifically, with two real bundled sample images
  (one of which, `sem_dense_40nm.png`, genuinely reads at lower OCR
  confidence and segments at lower mean circularity than the other) so
  `--workers 2` actually spins up `ProcessPoolExecutor` across more than
  one file.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from cli import main as cli_main

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
# Same real, deterministic low-confidence/low-circularity sample used by
# test_cli_confidence_threshold.py / test_cli_min_circularity.py.
DENSE_SAMPLE = SAMPLES_DIR / "sem_dense_40nm.png"
CLEAN_SAMPLE = SAMPLES_DIR / "sem_au_40nm.png"


# ---------------------------------------------------------------------
# --demo end-to-end (previously untested at all)
# ---------------------------------------------------------------------

def test_demo_runs_and_produces_particles(tmp_path, capsys):
    exit_code = cli_main(["--demo", "--outdir", str(tmp_path), "--no-figures"])
    assert exit_code == 0
    assert (tmp_path / "demo_micrograph.png").exists()
    out = capsys.readouterr().out
    assert "Synthetic micrograph written to" in out
    assert "Ground truth:" in out
    assert "Particles measured" in out


def test_demo_trips_min_circularity_warning(tmp_path, capsys):
    # The hardcoded demo image segments at mean circularity ~0.961,
    # deterministically (confirmed directly, see module docstring) -- a
    # bar above that genuinely trips --min-circularity through the --demo
    # path, not through a mocked AnalysisResult.
    exit_code = cli_main([
        "--demo", "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.99",
    ])
    assert exit_code == 1
    err = capsys.readouterr().err
    assert "demo_micrograph.png" in err
    assert "--min-circularity 0.99" in err


def test_demo_does_not_trip_min_circularity_below_the_real_value(tmp_path):
    # Contrast case: a bar the demo image's real ~0.961 circularity clears.
    exit_code = cli_main([
        "--demo", "--outdir", str(tmp_path), "--no-figures",
        "--min-circularity", "0.5",
    ])
    assert exit_code == 0


def test_demo_cannot_trip_confidence_warning_at_max_threshold(tmp_path):
    """Pins a real, verified fact rather than an assumption: --demo's
    scale bar always reads at OCR confidence 1.00 (checked by running the
    demo three times -- see module docstring), and --confidence-threshold
    is capped at 1.0, so `cal.confidence >= threshold` always holds and
    the warning can never fire via --demo as currently implemented. If a
    future change to --demo's hardcoded SynthConfig (or to calibrate()'s
    confidence scoring) ever makes the scale bar read with less than
    perfect confidence, this test will start failing -- which is exactly
    the point: it means the dead branch has become reachable and deserves
    a real trip-it test alongside this one.
    """
    exit_code = cli_main([
        "--demo", "--outdir", str(tmp_path), "--no-figures",
        "--confidence-threshold", "1.0",
    ])
    assert exit_code == 0


# ---------------------------------------------------------------------
# --workers > 1 parallel path's warning branches
# ---------------------------------------------------------------------

def test_workers_parallel_path_trips_confidence_and_circularity_warnings(
    tmp_path, capsys,
):
    folder = tmp_path / "images"
    folder.mkdir()
    shutil.copy(DENSE_SAMPLE, folder / DENSE_SAMPLE.name)
    shutil.copy(CLEAN_SAMPLE, folder / CLEAN_SAMPLE.name)

    exit_code = cli_main([
        str(folder), "--outdir", str(tmp_path / "out"), "--no-figures",
        "--workers", "2",
        "--confidence-threshold", "0.6",
        "--min-circularity", "0.90",
    ])
    assert exit_code == 1

    err = capsys.readouterr().err
    assert DENSE_SAMPLE.name in err
    assert "--confidence-threshold 0.60" in err
    assert "--min-circularity 0.90" in err
    # The cleanly-read, cleanly-segmented sample must not have tripped
    # either warning -- only the dense one.
    assert err.count(CLEAN_SAMPLE.name) == 0


def test_workers_parallel_path_clears_thresholds_when_not_tripped(tmp_path):
    """Contrast case: the same two-file, --workers 2 parallel path, but
    with thresholds both real images clear -- confirms the parallel path's
    warning checks don't fire spuriously."""
    folder = tmp_path / "images"
    folder.mkdir()
    shutil.copy(DENSE_SAMPLE, folder / DENSE_SAMPLE.name)
    shutil.copy(CLEAN_SAMPLE, folder / CLEAN_SAMPLE.name)

    exit_code = cli_main([
        str(folder), "--outdir", str(tmp_path / "out"), "--no-figures",
        "--workers", "2",
        "--confidence-threshold", "0.4",
        "--min-circularity", "0.5",
    ])
    assert exit_code == 0

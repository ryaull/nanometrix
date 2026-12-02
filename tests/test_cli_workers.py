"""
Tests for cli.py's --workers flag (BACKLOG.md: "Add a --workers N flag to
cli.py's batch/directory mode to process images in parallel ... since each
image's analysis is currently independent and single-image runtime is
dominated by OCR + watershed on larger directories.").

Each image's analysis (OCR, segmentation, measurement, figure saving) already
has no shared state with any other image's, so --workers N just spreads the
existing per-image work (`analyse_one()`, unchanged) across up to N worker
processes via `concurrent.futures.ProcessPoolExecutor`, instead of changing
what gets computed. These tests check: the parallel path produces the same
particle table and summary as --workers 1 (same row count, same per-image
values, same column set); a corrupt image in a parallel batch still gets
reported and given its own summary row rather than silently vanishing or
crashing the whole pool; --workers 1 (the default) is unaffected; and
invalid values (0, negative) are rejected up front.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from cli import main as cli_main

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_IMAGES = sorted(SAMPLES_DIR.glob("*.png"))


def test_workers_matches_sequential_particle_table(tmp_path):
    seq_path = tmp_path / "seq.csv"
    par_path = tmp_path / "par.csv"

    assert cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out_seq"),
        "--no-figures", "--output", str(seq_path), "--workers", "1",
    ]) == 0
    assert cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out_par"),
        "--no-figures", "--output", str(par_path), "--workers", "3",
    ]) == 0

    seq = pd.read_csv(seq_path).sort_values(["image", "ecd_nm"]).reset_index(drop=True)
    par = pd.read_csv(par_path).sort_values(["image", "ecd_nm"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(seq, par)


def test_workers_matches_sequential_summary(tmp_path):
    seq_path = tmp_path / "seq_summary.csv"
    par_path = tmp_path / "par_summary.csv"

    assert cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out_seq"),
        "--no-figures", "--summary", str(seq_path), "--workers", "1",
    ]) == 0
    assert cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out_par"),
        "--no-figures", "--summary", str(par_path), "--workers", "2",
    ]) == 0

    seq = pd.read_csv(seq_path).sort_values("image").reset_index(drop=True)
    par = pd.read_csv(par_path).sort_values("image").reset_index(drop=True)
    pd.testing.assert_frame_equal(seq, par)


def test_workers_still_reports_corrupt_image(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    Image.fromarray(np.full((80, 80), 200, dtype=np.uint8)).save(
        folder / "fine.png"
    )
    corrupt = folder / "bad.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 8)

    summary_path = tmp_path / "summary.csv"
    exit_code = cli_main([
        str(folder), "--outdir", str(tmp_path / "out"), "--no-figures",
        "--summary", str(summary_path), "--workers", "2",
    ])
    assert exit_code == 1

    summary = pd.read_csv(summary_path)
    assert set(summary["image"]) == {"fine.png", "bad.png"}
    bad_row = summary[summary["image"] == "bad.png"].iloc[0]
    assert bad_row["n_particles"] == 0
    assert isinstance(bad_row["error"], str) and bad_row["error"]


def test_workers_one_is_default_and_sequential(tmp_path):
    summary_path = tmp_path / "summary.csv"
    assert cli_main([
        str(SAMPLES_DIR), "--outdir", str(tmp_path / "out"),
        "--no-figures", "--summary", str(summary_path),
    ]) == 0
    summary = pd.read_csv(summary_path)
    assert len(summary) == len(SAMPLE_IMAGES)


def test_workers_with_single_file_does_not_error(tmp_path):
    # A single file with --workers > 1 should just run in-process rather
    # than spinning up a pool for one task.
    summary_path = tmp_path / "summary.csv"
    assert cli_main([
        str(SAMPLE_IMAGES[0]), "--outdir", str(tmp_path / "out"),
        "--no-figures", "--summary", str(summary_path), "--workers", "4",
    ]) == 0
    summary = pd.read_csv(summary_path)
    assert len(summary) == 1


def test_workers_rejects_zero_or_negative(tmp_path, capsys):
    for bad in ("0", "-1"):
        exit_code_raised = False
        try:
            cli_main([
                str(SAMPLE_IMAGES[0]), "--outdir", str(tmp_path / "out"),
                "--no-figures", "--workers", bad,
            ])
        except SystemExit:
            exit_code_raised = True
        assert exit_code_raised
        err = capsys.readouterr().err
        assert "--workers must be at least 1" in err

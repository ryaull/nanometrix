"""
Tests for cli.py's --splitter flag (BACKLOG.md: "nanometrix.contact_splitters
.erosion_split can currently only be selected by writing Python
(SegmentationParams(split_fn=erosion_split)) or via `profile_pipeline.py
--splitter erosion` -- cli.py has no flag for it at all ... Add a
--splitter {watershed,erosion} flag to cli.py that threads through to
SegmentationParams.split_fn, so a batch run over a sparse sample can
actually opt into the faster path without editing code.").

`erosion_split` (nanometrix/contact_splitters.py) already had direct
segment()-level tests (test_contact_splitters.py,
test_segmentation_split_touching.py) and a validate.py experiment
("Boundary-detection step swap" / exp_boundary_detector_erosion) and a
profile_pipeline.py entry point, but no CLI user could reach it without
writing Python -- `cli.py` always built `SegmentationParams` with
`split_fn` left at its default `None` (the built-in watershed splitter),
regardless of any flag. These tests check: --splitter defaults to
"watershed" (unchanged pre-existing behaviour); --splitter erosion threads
`nanometrix.contact_splitters.erosion_split` all the way through to the
`SegmentationParams` object `analyze()` actually receives (not just parsed
and discarded); an invalid choice is rejected by argparse; and, end-to-end
against a real bundled sample with touching particles (not a mocked
result), --splitter erosion produces a measurably different particle count
from the default -- proof the flag changes what segment() actually does,
not just which object gets constructed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import cli
from cli import SPLITTER_SPLIT_FN, main as cli_main
from nanometrix.contact_splitters import erosion_split

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_IMAGES = sorted(SAMPLES_DIR.glob("*.png"))

# samples/sem_dense_40nm.png is dense enough that watershed and erosion_split
# genuinely disagree on how many particles survive (see
# tests/test_cli_min_circularity.py's DENSE_SAMPLE, used for the same
# reason) -- confirmed end-to-end through the real CLI/analyze() pipeline
# (not a bare segment() call, which sees a different count: analyze() also
# masks out the scale bar via calibration's overlay_mask before segmenting):
# --splitter watershed (the default) keeps 75 particles, --splitter erosion
# keeps 73, deterministically, on this image.
DENSE_SAMPLE = SAMPLES_DIR / "sem_dense_40nm.png"


def test_splitter_choices_cover_watershed_and_erosion():
    assert set(SPLITTER_SPLIT_FN) == {"watershed", "erosion"}
    assert SPLITTER_SPLIT_FN["watershed"] is None
    assert SPLITTER_SPLIT_FN["erosion"] is erosion_split


def test_default_splitter_is_watershed(tmp_path, monkeypatch):
    seen_params = {}
    real_analyze = cli.analyze

    def spy_analyze(*args, **kwargs):
        seen_params["split_fn"] = kwargs["params"].split_fn
        return real_analyze(*args, **kwargs)

    monkeypatch.setattr(cli, "analyze", spy_analyze)

    assert cli_main([
        str(SAMPLE_IMAGES[0]), "--outdir", str(tmp_path / "out"),
        "--no-figures",
    ]) == 0
    assert seen_params["split_fn"] is None


def test_splitter_erosion_threads_through_to_segmentation_params(tmp_path, monkeypatch):
    seen_params = {}
    real_analyze = cli.analyze

    def spy_analyze(*args, **kwargs):
        seen_params["split_fn"] = kwargs["params"].split_fn
        return real_analyze(*args, **kwargs)

    monkeypatch.setattr(cli, "analyze", spy_analyze)

    assert cli_main([
        str(SAMPLE_IMAGES[0]), "--outdir", str(tmp_path / "out"),
        "--no-figures", "--splitter", "erosion",
    ]) == 0
    assert seen_params["split_fn"] is erosion_split


def test_splitter_rejects_unknown_choice(tmp_path, capsys):
    exit_code_raised = False
    try:
        cli_main([
            str(SAMPLE_IMAGES[0]), "--outdir", str(tmp_path / "out"),
            "--no-figures", "--splitter", "random-forest",
        ])
    except SystemExit:
        exit_code_raised = True
    assert exit_code_raised
    err = capsys.readouterr().err
    assert "--splitter" in err


def test_splitter_erosion_changes_real_particle_count_on_dense_sample(tmp_path):
    watershed_summary = tmp_path / "watershed_summary.csv"
    erosion_summary = tmp_path / "erosion_summary.csv"

    assert cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path / "out_watershed"),
        "--no-figures", "--summary", str(watershed_summary),
    ]) == 0
    assert cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path / "out_erosion"),
        "--no-figures", "--splitter", "erosion",
        "--summary", str(erosion_summary),
    ]) == 0

    watershed_n = pd.read_csv(watershed_summary)["n_particles"].iloc[0]
    erosion_n = pd.read_csv(erosion_summary)["n_particles"].iloc[0]
    assert watershed_n == 75
    assert erosion_n == 73
    assert watershed_n != erosion_n


def test_splitter_ignored_when_no_split_is_given(tmp_path):
    # --no-split skips the split step entirely (segment() never consults
    # split_fn when split_touching is False -- see segmentation.py), so
    # --splitter erosion alongside --no-split should behave exactly like
    # --no-split alone: same particle count either way.
    plain = tmp_path / "plain_summary.csv"
    with_splitter = tmp_path / "with_splitter_summary.csv"

    assert cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path / "out_plain"),
        "--no-figures", "--no-split", "--summary", str(plain),
    ]) == 0
    assert cli_main([
        str(DENSE_SAMPLE), "--outdir", str(tmp_path / "out_with_splitter"),
        "--no-figures", "--no-split", "--splitter", "erosion",
        "--summary", str(with_splitter),
    ]) == 0

    plain_n = pd.read_csv(plain)["n_particles"].iloc[0]
    with_splitter_n = pd.read_csv(with_splitter)["n_particles"].iloc[0]
    assert plain_n == with_splitter_n

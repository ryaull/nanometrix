"""
Smoke test for profile_pipeline.py's stage-attribution logic.

profile_pipeline.py (see its module docstring, and the "Large-image
profiling" section of the README) reads `pstats`' call-graph data to split
analyze()'s total time into pipeline stages, using a handful of expected
function names (`_preprocess`, `_split_watershed`, `measure_particles`, ...)
as labels. That attribution is the whole point of the script -- a silent
renaming in segmentation.py/metrics.py/pipeline.py would make it quietly
start reporting 0.0s for a stage that still runs, instead of failing loudly.
This test is a cheap tripwire for exactly that: run the profiler on a tiny
synthetic image and check that (a) it still runs end to end, and (b) each
stage expected to do real work on this input actually reports positive time,
and the stages together account for nearly all of the measured wall time.

Also covers the `--splitter`/`--compare-splitters` addition (BACKLOG.md:
`erosion_split` had direct unit tests and a `validate.py` accuracy
experiment, but was never profiled for speed against the watershed default)
-- that the "Contact splitting" stage attributes correctly to whichever
split function actually ran, that `_mean_stage_seconds()` (the small helper
`--compare-splitters` uses to compare the two) averages and fails loudly on
an ambiguous label, and that `main()` itself runs end to end for both new
flags.
"""

from __future__ import annotations

import sys

import pytest

import profile_pipeline
from profile_pipeline import SPLITTER_PARAMS, Stage, _mean_stage_seconds, profile_once
from nanometrix.contact_splitters import erosion_split
from nanometrix.segmentation import SegmentationParams
from nanometrix.synth import SynthConfig, generate


def _stage_seconds(stages: list[Stage], label_substr: str) -> float:
    matches = [s.seconds for s in stages if label_substr in s.label]
    assert matches, (
        f"no stage label contains {label_substr!r}; "
        f"got labels: {[s.label for s in stages]}"
    )
    return matches[0]


def test_profile_once_attributes_known_stages():
    # Small, but dense enough (allow_touching, default packing) that the
    # watershed splitter and the rejection-filter regionprops pass both do
    # genuine work, not just pass through an empty mask.
    cfg = SynthConfig(width=640, height=480, n_particles=40, seed=0,
                       draw_scale_bar=True)
    res = generate(cfg)

    wall, stages = profile_once(res.image, nm_per_px=res.nm_per_px)

    assert wall > 0
    labels = [s.label for s in stages]
    assert len(labels) == len(set(labels)), "stage labels must be unique"

    # Stages that must do real, measurable work on this input.
    for substr in (
        "Scale-bar calibration",
        "Preprocessing",
        "Contact splitting",
        "Shape/border rejection filtering",
        "Per-particle measurement",
    ):
        secs = _stage_seconds(stages, substr)
        assert secs > 0, f"stage {substr!r} reported zero time"

    # The stage breakdown should account for nearly all of the wall-clock
    # time (the "Other / overhead" stage mops up the small, expected
    # remainder) -- a gross mismatch would mean the attribution logic lost
    # track of where time went, e.g. a renamed function no longer matching
    # any stage's name set.
    accounted = sum(s.seconds for s in stages
                     if "Other" not in s.label)
    assert accounted >= 0.5 * wall
    assert accounted <= wall + 1e-6 + 0.05 * wall  # small cProfile slack


def test_profile_once_is_robust_to_an_uncalibrated_image():
    # No scale bar at all: calibration fails fast rather than running OCR,
    # so "Scale-bar calibration" legitimately costs ~0s here. Exercises the
    # analyze()-level warnings path through the profiler without crashing.
    cfg = SynthConfig(width=480, height=360, n_particles=20, seed=1,
                       draw_scale_bar=False)
    res = generate(cfg)

    wall, stages = profile_once(res.image, nm_per_px=None)

    assert wall > 0
    assert {s.label for s in stages}  # non-empty
    assert _stage_seconds(stages, "Contact splitting") > 0


def test_profile_once_attributes_erosion_splitter_when_selected():
    # Same dense-enough synthetic image as the watershed test above, but
    # with SegmentationParams.split_fn pointed at erosion_split -- the
    # alternative splitter BACKLOG.md asked to have profiled for the first
    # time. The "Contact splitting" stage must still report positive time,
    # and (since profile_once() now names the active splitter in the label
    # rather than hard-coding "watershed") must name erosion_split, not the
    # watershed default, so a label that silently fell back to watershed
    # would be caught here.
    cfg = SynthConfig(width=640, height=480, n_particles=40, seed=0,
                       draw_scale_bar=True)
    res = generate(cfg)
    params = SegmentationParams(split_fn=erosion_split)

    wall, stages = profile_once(res.image, nm_per_px=res.nm_per_px, params=params)

    assert wall > 0
    contact_stages = [s for s in stages if "Contact splitting" in s.label]
    assert len(contact_stages) == 1
    contact = contact_stages[0]
    assert "erosion" in contact.label
    assert "watershed" not in contact.label
    assert contact.seconds > 0


def test_profile_once_default_and_explicit_watershed_params_match():
    # SPLITTER_PARAMS["watershed"] is None -- the same "use segment()'s own
    # default" params profile_once() already used before --splitter existed.
    # Pin that the two are genuinely the same resolution, not just
    # coincidentally similar: identical stage labels on the same image.
    cfg = SynthConfig(width=480, height=360, n_particles=25, seed=2,
                       draw_scale_bar=True)
    res = generate(cfg)

    _, stages_default = profile_once(res.image, nm_per_px=res.nm_per_px)
    _, stages_explicit = profile_once(
        res.image, nm_per_px=res.nm_per_px, params=SPLITTER_PARAMS["watershed"]
    )

    assert [s.label for s in stages_default] == [s.label for s in stages_explicit]
    contact = _stage_seconds(stages_default, "Contact splitting")
    assert "watershed" in [
        s.label for s in stages_default if "Contact splitting" in s.label
    ][0]
    assert contact > 0


def test_splitter_params_has_watershed_and_erosion():
    assert set(SPLITTER_PARAMS) == {"watershed", "erosion"}
    assert SPLITTER_PARAMS["watershed"] is None
    assert SPLITTER_PARAMS["erosion"].split_fn is erosion_split


def test_mean_stage_seconds_averages_across_repeats():
    stage_rows = [
        [Stage("Contact splitting (distance transform + watershed)", 1.0),
         Stage("Other", 0.5)],
        [Stage("Contact splitting (distance transform + watershed)", 3.0),
         Stage("Other", 0.7)],
    ]
    assert _mean_stage_seconds(stage_rows, "Contact splitting") == pytest.approx(2.0)


def test_mean_stage_seconds_raises_on_ambiguous_label():
    # Two stages would both match "Contact splitting" in the same run --
    # _mean_stage_seconds() must fail loudly rather than silently summing or
    # picking the first one, since --compare-splitters trusts this number.
    stage_rows = [[
        Stage("Contact splitting A", 1.0),
        Stage("Contact splitting B", 2.0),
    ]]
    with pytest.raises(AssertionError):
        _mean_stage_seconds(stage_rows, "Contact splitting")


def test_main_single_splitter_erosion_runs_end_to_end(monkeypatch, capsys):
    # Tiny image/particle count so this stays fast; still dense enough
    # (same ballpark as the other tests' 640x480/40) that the erosion
    # splitter does genuine work.
    monkeypatch.setattr(sys, "argv", [
        "profile_pipeline.py",
        "--width", "320", "--height", "240", "--n-particles", "15",
        "--splitter", "erosion",
    ])
    profile_pipeline.main()
    out = capsys.readouterr().out
    assert "Splitter" not in out  # single-splitter runs omit the header line
    assert "Contact splitting (distance transform + erosion)" in out


def test_main_compare_splitters_runs_end_to_end_and_prints_comparison(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "profile_pipeline.py",
        "--width", "320", "--height", "240", "--n-particles", "15",
        "--compare-splitters",
    ])
    profile_pipeline.main()
    out = capsys.readouterr().out

    assert "Splitter          : watershed" in out
    assert "Splitter          : erosion" in out
    assert "SPLITTER COMPARISON" in out
    assert "watershed" in out and "erosion" in out
    assert "contact-splitting time is" in out

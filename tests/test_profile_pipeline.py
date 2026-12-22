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

Also covers `--density-sweep` (BACKLOG.md: `--compare-splitters` only ever
measured the speed gap on one dense, default-density image, so whether the
~45% figure holds at other densities or was an artefact of that one image
was never actually checked) -- that `_profile_repeats()`'s new
`n_particles=` override and mean-coverage return work, that
`_print_density_sweep_summary()` computes the right ratio per density and
range across them, and that `main()` runs the whole sweep end to end and
prints both the per-density reports and the final summary table.
"""

from __future__ import annotations

import sys
import types

import pytest

import profile_pipeline
from profile_pipeline import (
    SPLITTER_PARAMS,
    Stage,
    _mean_stage_seconds,
    _print_density_sweep_summary,
    _profile_repeats,
    profile_once,
)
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


def _fake_args(**overrides):
    base = dict(width=320, height=240, n_particles=15, modality="SEM",
                seed=0, repeats=1)
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_profile_repeats_n_particles_override_does_not_mutate_args():
    # --density-sweep calls _profile_repeats() once per requested density
    # without touching args.n_particles itself (main()'s own, --density-sweep
    # -less call path still needs the original value) -- pin that the
    # override is passed straight through to SynthConfig and args comes back
    # unchanged.
    args = _fake_args(n_particles=999)

    walls, stage_rows, n_placed, mean_coverage = _profile_repeats(
        args, "watershed", n_particles=12
    )

    assert args.n_particles == 999  # unchanged
    assert len(walls) == 1
    assert len(stage_rows) == 1
    assert n_placed is not None
    assert 0.0 < mean_coverage < 1.0


def test_profile_repeats_defaults_to_args_n_particles_when_not_overridden():
    args = _fake_args(n_particles=15, repeats=2, seed=5)

    walls, stage_rows, n_placed, mean_coverage = _profile_repeats(args, "erosion")

    assert len(walls) == 2
    assert len(stage_rows) == 2
    assert n_placed is not None
    assert 0.0 <= mean_coverage <= 1.0


def test_profile_repeats_mean_coverage_increases_monotonically_with_n_particles():
    # BACKLOG.md: the existing n_particles-override tests above check that
    # _profile_repeats() returns *a* plausible mean coverage, but nothing
    # pins that coverage actually goes *up* as --density-sweep's n_particles
    # values grow. A regression in SynthConfig's placement logic (e.g.
    # max_place_attempts silently capping how many particles actually get
    # placed well short of the requested count) could flatten real density
    # differences between sweep points -- and no existing test would notice,
    # since each n_particles value was only ever checked in isolation.
    #
    # Averages 2 repeats per density (the same mechanism --density-sweep
    # itself uses) to damp per-seed placement noise, and uses a small,
    # well-separated n_particles list -- picked low enough, on this canvas,
    # to stay short of the point where max_place_attempts legitimately caps
    # placement and coverage would plateau on its own (that plateau is a
    # real effect of a small canvas running out of room, not the regression
    # this test guards against; see "Locating the splitter crossover
    # precisely, and that it moves with canvas size" in the README for the
    # same canvas-size-dependent saturation showing up elsewhere). Fully
    # deterministic (fixed seed, no randomness in the test itself), so this
    # is not a flaky statistical check -- it pins one specific, reproducible
    # regression tripwire.
    args = _fake_args(repeats=2, seed=0)
    n_particles_values = [6, 15, 30, 50]

    mean_coverages = [
        _profile_repeats(args, "watershed", n_particles=n)[3]
        for n in n_particles_values
    ]

    assert all(
        mean_coverages[i] < mean_coverages[i + 1]
        for i in range(len(mean_coverages) - 1)
    ), (
        f"mean coverage did not increase monotonically with n_particles "
        f"{n_particles_values}: got {mean_coverages}"
    )


def test_print_density_sweep_summary_reports_ratio_and_range(capsys):
    sweep_rows = [
        (100, 0.10, {"watershed": 1.0, "erosion": 0.5}),
        (500, 0.40, {"watershed": 2.0, "erosion": 1.2}),
        (900, 0.70, {"watershed": 4.0, "erosion": 2.8}),
    ]

    _print_density_sweep_summary(sweep_rows)
    out = capsys.readouterr().out

    assert "DENSITY SWEEP" in out
    # ratios: 0.50x, 0.60x, 0.70x
    assert "0.50x" in out
    assert "0.60x" in out
    assert "0.70x" in out
    assert "ratio range across 3 densities" in out
    assert "0.50x - 0.70x" in out


def test_main_density_sweep_runs_end_to_end_and_prints_summary(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "profile_pipeline.py",
        "--width", "320", "--height", "240",
        "--density-sweep", "12", "30",
    ])
    profile_pipeline.main()
    out = capsys.readouterr().out

    # One per-density section per requested density, each with its own
    # --compare-splitters-style report and comparison table...
    assert "DENSITY: --n-particles 12" in out
    assert "DENSITY: --n-particles 30" in out
    assert out.count("SPLITTER COMPARISON") == 2
    # ...followed by the sweep summary across all of them.
    assert "DENSITY SWEEP" in out
    assert out.index("DENSITY SWEEP") > out.index("DENSITY: --n-particles 30")


def test_main_density_sweep_ignores_n_particles_and_splitter(monkeypatch, capsys):
    # --density-sweep documents that --n-particles/--splitter are ignored
    # when it's given; pin that main() actually takes that branch (the
    # particle counts printed come from --density-sweep's own list, not
    # --n-particles) rather than silently falling through to the ordinary
    # single-run path.
    monkeypatch.setattr(sys, "argv", [
        "profile_pipeline.py",
        "--width", "320", "--height", "240",
        "--n-particles", "999", "--splitter", "erosion",
        "--density-sweep", "10",
    ])
    profile_pipeline.main()
    out = capsys.readouterr().out

    assert "DENSITY: --n-particles 10" in out
    assert "DENSITY: --n-particles 999" not in out
    assert "DENSITY SWEEP" in out

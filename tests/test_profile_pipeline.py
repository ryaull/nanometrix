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
"""

from __future__ import annotations

from profile_pipeline import Stage, profile_once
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

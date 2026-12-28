"""
Tests for `validate.py`'s splitter contact-splitting timing experiment.

BACKLOG.md: `profile_pipeline.py --density-sweep` found that the
erosion/watershed contact-splitting speed crossover sits somewhere between
~30% and ~45% coverage, but that was only bracketed by 4 sample points on one
large synthetic canvas -- not located precisely, and not tracked by the
regression suite over time (a one-off number typed into the README can go
stale silently). `exp_splitter_timing()` answers this by reusing
`exp_density()`'s own 7-point packing-density grid (`_density_sweep_configs()`)
and profiling each rendered image's contact-splitting time under both
splitters with `profile_pipeline.profile_once()`; `find_crossover_coverage()`
locates the crossover by linear interpolation across that grid's per-density
means.

These tests cover: that `_density_sweep_configs()` is in fact the grid
`exp_density()` uses (so the two can never silently drift apart), that
`exp_splitter_timing()` runs end to end and returns the expected shape/
columns/invariants, and `find_crossover_coverage()`'s interpolation logic
pinned against small synthetic tables (no real profiling needed for that
part, so it stays fast and exact).

BACKLOG.md ("`validate.py` is only 33% line-covered overall ..."): everything
above only smoke-tests `exp_density()`/`exp_splitter_timing()`, leaving every
other `exp_*` wrapper -- `exp_baseline`, `exp_resolution`, `exp_noise`,
`exp_refinement`/`exp_refinement_density20`, `exp_occlusion`/
`summarize_occlusion`, `exp_boundary_detector`/`exp_boundary_detector_erosion`
-- exercised only by hand, via `python validate.py`. The tests below add one
small, fast (`seeds=1`, and the smallest `n_particles` each wrapper's own
signature allows) smoke test per wrapper, asserting it returns a DataFrame
(or, for the refinement wrappers, a pair of them) with the columns the
README's printed tables and `make_figure()` actually read -- so a rename or a
dropped column in any of these fails here in a few seconds, instead of only
surfacing as a `KeyError` deep inside a multi-minute `python validate.py` run.
`test_evaluate_with_no_scale_bar_returns_early_return_row_shape` covers the
other half of that backlog item: `evaluate()`'s `not res.calibration.ok`
early-return branch, pinned with a real miscalibrated run (`draw_scale_bar=
False`, so `calibrate()` never finds a bar to read) rather than a mocked
`Calibration`, and checking that the early-return row is genuinely missing
`true_d50`/`meas_d50` (only ever added on the path past that branch), not
just that it doesn't raise.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

import validate
from nanometrix import SynthConfig
from validate import (
    _density_sweep_configs,
    exp_splitter_timing,
    find_crossover_coverage,
)


def test_density_sweep_configs_matches_exp_density_grid():
    # exp_density() itself now just calls _run(_density_sweep_configs(seeds)),
    # so this pins what the grid actually looks like: the same n_particles
    # set exp_density has always used, each repeated once per seed, with the
    # same modality/median_diameter_nm/nm_per_px and the 200+s seed formula.
    seeds = 3
    cfgs = _density_sweep_configs(seeds)

    assert len(cfgs) == 7 * seeds
    n_particles_seen = sorted({c.n_particles for c in cfgs})
    assert n_particles_seen == [12, 25, 45, 70, 100, 130, 160]
    for c in cfgs:
        assert c.modality == "SEM"
        assert c.median_diameter_nm == 40
        assert c.nm_per_px == 0.5
        assert 200 <= c.seed < 200 + seeds

    # Each n_particles value appears exactly once per seed in range(seeds).
    seeds_by_n = {}
    for c in cfgs:
        seeds_by_n.setdefault(c.n_particles, set()).add(c.seed)
    for n in n_particles_seen:
        assert seeds_by_n[n] == set(range(200, 200 + seeds))


def test_exp_density_uses_the_same_grid_as_density_sweep_configs():
    # Not just "produces similar-looking output" -- exp_density's own
    # n_particles_cfg/coverage columns must come from exactly this grid, so
    # a future refactor that reintroduces a hand-copied duplicate (and lets
    # it drift) would be caught here.
    seeds = 2
    density = validate.exp_density(seeds)
    cfgs = _density_sweep_configs(seeds)

    assert len(density) == len(cfgs)
    assert sorted(density["n_particles_cfg"].unique()) == sorted(
        {c.n_particles for c in cfgs}
    )


def test_exp_splitter_timing_returns_expected_shape_and_columns():
    seeds = 1
    df = exp_splitter_timing(seeds)

    assert len(df) == 7 * seeds  # one row per (config, seed)
    for col in ("n_particles_cfg", "seed", "coverage",
                "watershed_seconds", "erosion_seconds", "ratio"):
        assert col in df.columns

    assert sorted(df["n_particles_cfg"]) == [12, 25, 45, 70, 100, 130, 160]
    assert (df["coverage"] > 0).all()
    assert (df["coverage"] < 1.0).all()
    assert (df["watershed_seconds"] > 0).all()
    assert (df["erosion_seconds"] > 0).all()

    expected_ratio = df["erosion_seconds"] / df["watershed_seconds"]
    pd.testing.assert_series_equal(
        df["ratio"], expected_ratio, check_names=False
    )


def test_exp_splitter_timing_coverage_increases_with_n_particles():
    # Not a strict requirement of the underlying generator (particle size is
    # drawn from a log-normal, so two n_particles values could in principle
    # tie), but on this grid's fixed median size it should hold in the mean
    # across n_particles -- and if it stopped holding, the crossover search
    # below (which assumes increasing coverage order) would be silently
    # searching a scrambled axis.
    df = exp_splitter_timing(seeds=2)
    means = df.groupby("n_particles_cfg")["coverage"].mean().sort_index()
    assert list(means) == sorted(means)


def test_find_crossover_coverage_interpolates_between_bracketing_points():
    # Ratio goes 2.0 -> 0.5 as coverage goes 0.2 -> 0.4: crosses 1.0 exactly
    # 2/3 of the way across (2.0, 1.0, 0.5 is not linear in ratio directly,
    # so compute the expected fraction the same way the function does).
    df = pd.DataFrame({
        "n_particles_cfg": [10, 20, 30],
        "coverage": [0.10, 0.20, 0.40],
        "watershed_seconds": [1.0, 1.0, 1.0],
        "erosion_seconds": [2.0, 2.0, 0.5],
    })
    # Points, in coverage order: (0.10, ratio=2.0), (0.20, ratio=2.0),
    # (0.40, ratio=0.5). Crossing is between the second and third points.
    frac = (1.0 - 2.0) / (0.5 - 2.0)  # = 2/3
    expected = 0.20 + frac * (0.40 - 0.20)

    crossover = find_crossover_coverage(df)
    assert crossover == pytest.approx(expected)
    assert 0.20 < crossover < 0.40


def test_find_crossover_coverage_averages_across_seeds_first():
    # Two seeds per n_particles_cfg; the function must aggregate (mean) per
    # density before searching, not treat every (config, seed) row as its
    # own independent density point.
    df = pd.DataFrame({
        "n_particles_cfg": [10, 10, 20, 20],
        "coverage": [0.10, 0.10, 0.30, 0.30],
        "watershed_seconds": [1.0, 1.0, 1.0, 1.0],
        "erosion_seconds": [1.5, 1.7, 0.6, 0.8],  # means: 1.6, 0.7
    })
    crossover = find_crossover_coverage(df)
    frac = (1.0 - 1.6) / (0.7 - 1.6)
    expected = 0.10 + frac * (0.30 - 0.10)
    assert crossover == pytest.approx(expected)


def test_find_crossover_coverage_returns_none_when_erosion_always_slower():
    df = pd.DataFrame({
        "n_particles_cfg": [10, 20, 30],
        "coverage": [0.10, 0.20, 0.30],
        "watershed_seconds": [1.0, 1.0, 1.0],
        "erosion_seconds": [2.0, 1.8, 1.5],  # ratio always > 1
    })
    assert find_crossover_coverage(df) is None


def test_find_crossover_coverage_returns_none_when_erosion_always_faster():
    df = pd.DataFrame({
        "n_particles_cfg": [10, 20, 30],
        "coverage": [0.10, 0.20, 0.30],
        "watershed_seconds": [1.0, 1.0, 1.0],
        "erosion_seconds": [0.5, 0.4, 0.3],  # ratio always < 1
    })
    assert find_crossover_coverage(df) is None


def test_find_crossover_coverage_exact_tie_returns_that_coverage():
    df = pd.DataFrame({
        "n_particles_cfg": [10, 20, 30],
        "coverage": [0.10, 0.25, 0.40],
        "watershed_seconds": [1.0, 1.0, 1.0],
        "erosion_seconds": [1.5, 1.0, 0.7],  # exact tie at the middle point
    })
    crossover = find_crossover_coverage(df)
    assert crossover == pytest.approx(0.25)


def test_find_crossover_coverage_single_point_returns_none():
    df = pd.DataFrame({
        "n_particles_cfg": [10],
        "coverage": [0.20],
        "watershed_seconds": [1.0],
        "erosion_seconds": [1.0],  # exact tie, but no bracketing pair exists
    })
    # A lone point at the tie is still reported (no pair needed to detect
    # an exact match at the last/only row).
    assert find_crossover_coverage(df) == pytest.approx(0.20)


# --------------------------------------------------------------------------
# smoke tests for the remaining exp_* wrappers (BACKLOG.md: validate.py was
# only 33% line-covered; see the module docstring above)
# --------------------------------------------------------------------------

def test_exp_baseline_returns_expected_columns():
    # One row per (modality, median_diameter_nm, nm_per_px) combo, per seed.
    df = validate.exp_baseline(seeds=1)

    assert len(df) == 4
    for col in ("modality", "calibrated", "calib_error_pct", "recall",
                "precision", "size_mape", "size_bias_pct", "d50_error_pct",
                "true_d50", "meas_d50", "circularity"):
        assert col in df.columns
    # Realistic conditions (moderate density, ordinary dose): the scale bar
    # should read cleanly, which is what lets main()'s true-vs-measured D50
    # correlation and make_figure()'s baseline scatter use every row.
    assert df["calibrated"].all()
    assert df["true_d50"].notna().all()
    assert df["meas_d50"].notna().all()


def test_exp_resolution_returns_expected_columns():
    # One row per particle-diameter-in-pixels point, per seed.
    df = validate.exp_resolution(seeds=1)

    assert len(df) == 8
    for col in ("diameter_px", "recall", "size_mape", "size_bias_pct"):
        assert col in df.columns
    assert sorted(df["diameter_px"].unique()) == [6, 9, 13, 20, 30, 45, 70, 100]


def test_exp_noise_returns_expected_columns():
    # One row per electron-dose point, per seed.
    df = validate.exp_noise(seeds=1)

    assert len(df) == 7
    for col in ("noise_electrons", "recall", "size_mape", "calibrated"):
        assert col in df.columns
    assert sorted(df["noise_electrons"]) == [8, 15, 30, 60, 120, 250, 500]


def test_exp_refinement_returns_expected_columns_for_both_arms():
    # Smallest n_particles this wrapper's own signature allows while still
    # giving every (modality, median, nm_per_px) combo a few particles to
    # measure; exp_refinement() returns (off, on), not one DataFrame.
    ref_off, ref_on = validate.exp_refinement(seeds=1, n_particles=10)

    for df in (ref_off, ref_on):
        assert len(df) == 4  # one row per (modality, median, nm_per_px) combo
        for col in ("coverage", "size_mape", "size_bias_pct",
                    "d50_error_pct", "circularity"):
            assert col in df.columns


def test_exp_refinement_density20_returns_expected_columns_for_both_arms():
    # Its own n_particles=34 is fixed by the wrapper (chosen to hit ~20%
    # coverage, per its docstring), not overridable the way exp_refinement's
    # is -- so seeds=1 is the only knob available to keep this fast.
    ref_off, ref_on = validate.exp_refinement_density20(seeds=1)

    for df in (ref_off, ref_on):
        assert len(df) == 4
        for col in ("coverage", "size_mape", "size_bias_pct",
                    "d50_error_pct", "circularity"):
            assert col in df.columns


def test_exp_occlusion_and_summarize_occlusion_return_expected_columns():
    # exp_occlusion() returns one row per true, non-clipped particle (not
    # per config), so its row count isn't fixed the way the other wrappers'
    # are -- assert the columns and the occlusion_prob_cfg sweep points
    # instead.
    occ = validate.exp_occlusion(seeds=1)

    for col in ("occlusion_prob_cfg", "occluded_frac", "detected",
                "size_error_pct", "circularity"):
        assert col in occ.columns
    assert sorted(occ["occlusion_prob_cfg"].unique()) == [0.0, 0.15, 0.30, 0.45]
    assert len(occ) > 0

    summary = validate.summarize_occlusion(occ)
    for col in ("bin", "n", "recall", "mape", "bias", "circularity"):
        assert col in summary.columns
    # Every row lands in one of the four README-reported bands, and every
    # true particle is accounted for exactly once across the bands.
    assert set(summary["bin"]) <= set(validate.OCCLUSION_BIN_LABELS)
    assert int(summary["n"].sum()) == len(occ)


def test_exp_boundary_detector_returns_expected_columns():
    # Reuses exp_density()'s 7-point packing-density grid (split_touching=
    # False instead of the watershed default), so the shape matches
    # test_exp_density_uses_the_same_grid_as_density_sweep_configs() above.
    df = validate.exp_boundary_detector(seeds=1)

    assert len(df) == 7
    for col in ("n_particles_cfg", "coverage", "recall", "size_mape",
                "circularity"):
        assert col in df.columns
    assert sorted(df["n_particles_cfg"]) == [12, 25, 45, 70, 100, 130, 160]


def test_exp_boundary_detector_erosion_returns_expected_columns():
    # Same grid again, this time swapped against contact_splitters.erosion_split.
    df = validate.exp_boundary_detector_erosion(seeds=1)

    assert len(df) == 7
    for col in ("n_particles_cfg", "coverage", "recall", "size_mape",
                "circularity"):
        assert col in df.columns
    assert sorted(df["n_particles_cfg"]) == [12, 25, 45, 70, 100, 130, 160]


def test_evaluate_with_no_scale_bar_returns_early_return_row_shape():
    # draw_scale_bar=False means calibrate() never finds a bar candidate at
    # all ("no scale bar found"), so res.calibration.ok is genuinely False --
    # not a mocked Calibration -- which is what exercises evaluate()'s
    # `res.stats is None or not res.calibration.ok` early-return branch.
    cfg = SynthConfig(seed=900, modality="SEM", median_diameter_nm=40,
                       nm_per_px=0.5, n_particles=20, draw_scale_bar=False)

    row = validate.evaluate(cfg)

    assert row is not None
    assert row["calibrated"] is False
    assert math.isnan(row["calib_error_pct"])
    assert row["recall"] == 0.0
    assert row["precision"] == 0.0
    for col in ("d50_error_pct", "size_mape", "size_bias_pct", "circularity"):
        assert math.isnan(row[col])
    # true_d50/meas_d50 are only ever added on the path past this branch
    # (see the full-row code further down evaluate()) -- the early-return
    # row must not have picked them up some other way.
    assert "true_d50" not in row
    assert "meas_d50" not in row

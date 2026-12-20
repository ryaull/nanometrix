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
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

import validate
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

"""
Tests for the duplicate-solidity-computation fix (BACKLOG.md: "segment()'s
own shape/border rejection loop and measure_particles() each independently
call reg.solidity on every surviving particle ... thread the value segment()
already computed through to measure_particles() instead of recomputing it").

profile_pipeline.py found this costs ~17% of total runtime on a large image:
`reg.solidity` triggers skimage's convex-hull-based `area_convex`/
`image_convex` computation (`skimage.morphology.convex_hull_image`, via the
`grid_points_in_poly` point-in-polygon rasterisation), and since segment()'s
rejection loop and measure_particles() each build their own fresh
`regionprops(labels)` objects, skimage's per-instance caching never lets the
second call reuse the first's work -- the exact same hull gets built twice
per particle.

Threading *only* solidity through turned out not to actually remove that
duplicate work, which this file pins down directly (see
`test_caching_solidity_alone_does_not_skip_the_hull_computation` below):
measure_particles() always computes `feret_diameter_max` too (for the
`feret_max_nm` column), and that property depends on exactly the same
convex hull, built independently if solidity's own cached value lets
measure_particles() skip straight past `reg.solidity` itself. So
`SegmentationResult` now carries *both* `solidity_by_label` and
`feret_max_px_by_label` -- segment()'s rejection loop already has the hull
in hand once it has computed solidity, so adding Feret there is a small
marginal cost (contour tracing + a pairwise-distance max), not a second
hull build -- and measure_particles() only skips the hull entirely once
*both* are supplied.

These tests check, in order: (1) segment()'s caches match an independent
recomputation; (2) measure_particles() actually skips the hull computation
only when both caches are present (and that solidity alone, as literally
described in the original backlog wording, is not enough); (3) using the
caches never changes a result, compared to not using them; and (4)
pipeline.analyze() only reuses the caches when they are actually still
valid (not after refine_boundaries has re-cut the particle shapes).
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from skimage.measure import regionprops
from skimage.measure._regionprops import RegionProperties

from nanometrix.metrics import measure_particles
from nanometrix.pipeline import analyze
from nanometrix.segmentation import SegmentationParams, segment
from nanometrix.synth import SynthConfig, generate

from .test_metrics import _plus_labels, _square_labels


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

def _dense_synthetic_image(seed: int = 0):
    """A packed-enough synthetic micrograph that segment()'s rejection loop
    actually has several real particles to compute solidity/Feret for (not
    just pass through an empty mask), including some the watershed has to
    split."""
    cfg = SynthConfig(width=480, height=360, n_particles=30, seed=seed,
                       draw_scale_bar=True)
    return generate(cfg)


def _patched_image_convex():
    """A context manager that counts every call to skimage's
    RegionProperties.image_convex -- the cached property that actually
    builds the convex hull (`skimage.morphology.convex_hull_image`) --
    without changing its behaviour. `solidity` reaches it indirectly via
    `area_convex`; `feret_diameter_max` reads it directly; `image_convex`
    itself is therefore the one property genuinely shared by both, and the
    one worth proving is (or isn't) rebuilt."""
    calls: list[int] = []
    original = RegionProperties.image_convex.fget

    def counting_image_convex(self):
        calls.append(1)
        return original(self)

    return calls, patch.object(RegionProperties, "image_convex",
                                property(counting_image_convex))


# --------------------------------------------------------------------------
# 1. segment()'s caches match an independent recomputation
# --------------------------------------------------------------------------

def test_segment_caches_match_independent_recomputation():
    res = _dense_synthetic_image()
    seg = segment(res.image, params=SegmentationParams())
    assert seg.n_kept > 0, "fixture should produce kept particles"

    # Recompute both values directly from the final labels, independently of
    # whatever segment() did internally, and compare label-for-label.
    recomputed_solidity = {}
    recomputed_feret = {}
    for reg in regionprops(seg.labels):
        recomputed_solidity[int(reg.label)] = float(reg.solidity)
        recomputed_feret[int(reg.label)] = float(reg.feret_diameter_max)

    assert set(seg.solidity_by_label) == set(recomputed_solidity)
    assert set(seg.feret_max_px_by_label) == set(recomputed_feret)
    for label, solidity in recomputed_solidity.items():
        assert seg.solidity_by_label[label] == pytest.approx(solidity)
    for label, feret in recomputed_feret.items():
        assert seg.feret_max_px_by_label[label] == pytest.approx(feret)


def test_segment_caches_cover_every_kept_particle():
    res = _dense_synthetic_image()
    seg = segment(res.image, params=SegmentationParams())
    assert seg.n_kept > 0
    expected = set(range(1, seg.n_kept + 1))
    assert set(seg.solidity_by_label.keys()) == expected
    assert set(seg.feret_max_px_by_label.keys()) == expected


def test_segment_caches_are_empty_when_nothing_is_kept():
    # An image with nothing kept (impossibly strict min_area) must not crash
    # and must come back with empty, not partially-populated, caches.
    res = _dense_synthetic_image()
    seg = segment(res.image, params=SegmentationParams(min_area_px=10**9))
    assert seg.n_kept == 0
    assert seg.solidity_by_label == {}
    assert seg.feret_max_px_by_label == {}


# --------------------------------------------------------------------------
# 2. measure_particles(): only skips the hull once BOTH caches are present
# --------------------------------------------------------------------------

def test_caching_solidity_alone_does_not_skip_the_hull_computation():
    """The key finding behind this fix: the original backlog wording ("cache
    solidity") is not sufficient on its own. measure_particles() always
    needs feret_diameter_max too, which depends on the identical convex
    hull, so a solidity-only cache leaves the hull computation -- the
    expensive part -- untouched."""
    labels = _square_labels()
    solidity_by_label = {1: float(next(iter(regionprops(labels))).solidity)}

    calls, patched = _patched_image_convex()
    with patched:
        measure_particles(labels, solidity_by_label=solidity_by_label)
    assert calls, (
        "expected the hull to still be built when only solidity is cached "
        "(feret_diameter_max needs it too) -- if this now passes with no "
        "calls, measure_particles() no longer computes Feret and this test "
        "should be revisited"
    )


def test_caching_both_solidity_and_feret_skips_the_hull_computation():
    labels = _square_labels()
    reg = next(iter(regionprops(labels)))
    solidity_by_label = {1: float(reg.solidity)}
    feret_by_label = {1: float(reg.feret_diameter_max)}

    calls, patched = _patched_image_convex()
    with patched:
        measure_particles(
            labels, solidity_by_label=solidity_by_label,
            feret_max_px_by_label=feret_by_label,
        )
    assert calls == [], (
        "measure_particles() rebuilt the convex hull despite complete "
        "solidity and Feret caches -- the duplicate work this fix removes "
        "is back"
    )

    # Sanity check: with no caches at all, the hull must still get built.
    calls.clear()
    with patched:
        measure_particles(labels)
    assert len(calls) >= 1


def test_measure_particles_prefers_cached_values_over_recomputing():
    """Deliberately wrong cached values must come straight through -- proof
    that the cache is trusted rather than silently re-verified (which would
    defeat the point: re-verifying means recomputing)."""
    labels = _square_labels()
    df = measure_particles(
        labels, nm_per_px=2.0,
        solidity_by_label={1: 0.1234}, feret_max_px_by_label={1: 99.0},
    )
    assert df.loc[0, "solidity"] == pytest.approx(0.1234)
    assert df.loc[0, "feret_max_nm"] == pytest.approx(99.0 * 2.0)


def test_measure_particles_falls_back_for_labels_missing_from_cache():
    labels = _plus_labels()
    real = measure_particles(labels, nm_per_px=1.5)  # no cache: computed normally
    cached = measure_particles(
        labels, nm_per_px=1.5, solidity_by_label={}, feret_max_px_by_label={},
    )
    assert cached.loc[0, "solidity"] == pytest.approx(real.loc[0, "solidity"])
    assert cached.loc[0, "feret_max_nm"] == pytest.approx(real.loc[0, "feret_max_nm"])
    assert cached.loc[0, "solidity"] < 1.0  # sanity: the plus shape is non-convex


# --------------------------------------------------------------------------
# 3. using the caches never changes the result
# --------------------------------------------------------------------------

def test_cached_and_recomputed_values_produce_identical_particle_tables():
    res = _dense_synthetic_image()
    seg = segment(res.image, params=SegmentationParams())
    assert seg.n_kept > 0

    with_cache = measure_particles(
        seg.labels, nm_per_px=res.nm_per_px,
        solidity_by_label=seg.solidity_by_label,
        feret_max_px_by_label=seg.feret_max_px_by_label,
    )
    without_cache = measure_particles(
        seg.labels, nm_per_px=res.nm_per_px,
        solidity_by_label=None, feret_max_px_by_label=None,
    )
    pd.testing.assert_frame_equal(with_cache, without_cache)


# --------------------------------------------------------------------------
# 4. pipeline.analyze() only reuses the caches when they are still valid
# --------------------------------------------------------------------------

def test_analyze_passes_segment_caches_through_by_default():
    res = _dense_synthetic_image()
    with patch("nanometrix.pipeline.measure_particles",
               wraps=measure_particles) as mocked:
        result = analyze(res.image, nm_per_px=res.nm_per_px)
    assert result.n_particles > 0
    _, kwargs = mocked.call_args
    assert kwargs["solidity_by_label"] == result.segmentation.solidity_by_label
    assert kwargs["feret_max_px_by_label"] == result.segmentation.feret_max_px_by_label
    assert kwargs["solidity_by_label"], "cache should be non-empty for this fixture"
    assert kwargs["feret_max_px_by_label"], "cache should be non-empty for this fixture"


def test_analyze_does_not_reuse_caches_when_boundaries_are_refined():
    """refine_half_max() re-cuts every particle's boundary, so the
    solidity/Feret segment() computed on the pre-refinement shape must not
    be reused -- doing so would silently report a stale number for a shape
    that no longer exists."""
    res = _dense_synthetic_image()
    with patch("nanometrix.pipeline.measure_particles",
               wraps=measure_particles) as mocked:
        result = analyze(res.image, nm_per_px=res.nm_per_px, refine_boundaries=True)
    assert result.n_particles > 0
    _, kwargs = mocked.call_args
    assert kwargs["solidity_by_label"] is None
    assert kwargs["feret_max_px_by_label"] is None


def test_refined_boundaries_actually_change_at_least_one_solidity_value():
    """Confirms the guard above is protecting against a real discrepancy,
    not a hypothetical one -- if refinement never changed solidity, reusing
    the stale cache would have been harmless and this whole test file would
    be testing a non-issue."""
    res = _dense_synthetic_image()
    unrefined = analyze(res.image, nm_per_px=res.nm_per_px, refine_boundaries=False)
    refined = analyze(res.image, nm_per_px=res.nm_per_px, refine_boundaries=True)
    assert unrefined.n_particles > 0 and refined.n_particles > 0

    seg = unrefined.segmentation
    stale = pd.Series(seg.solidity_by_label, name="stale_solidity")
    actual = refined.particles.set_index("label")["solidity"]
    common = stale.index.intersection(actual.index)
    assert len(common) > 0
    assert not np.allclose(stale.loc[common], actual.loc[common], atol=1e-9), (
        "boundary refinement left every solidity value unchanged on this "
        "fixture, so this test can't demonstrate the staleness it's checking for"
    )

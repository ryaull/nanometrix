"""
Tests for `validate.py`'s `match_particles()`: the greedy, closest-pair-first,
each-side-used-once matching of measured particles to synthetic ground truth
that every `exp_*` accuracy experiment in this file (and the README's
validation tables) is built on.

Until now this logic was only exercised indirectly, through the much slower
end-to-end `exp_*` experiments (render an image, segment it, measure it,
*then* match) -- there was no small, hand-built-array test pinning the
matching arithmetic itself, unlike `score_external.py`'s `greedy_iou_match()`
/ `classify_unmatched()`, which mirror this exact discipline (greedy, nearest
first, each side used at most once) on mask overlap instead of centroid
distance, and do have such tests. These tests fill that gap: they build
`SynthResult` truth and a stub `result.particles` table directly, by hand,
with known centroids/diameters, so the expected match is exact rather than
whatever a rendered image happens to produce.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from nanometrix.synth import SynthConfig, SynthResult
from validate import match_particles


def _truth(centres_px, diameters_nm, clipped=None, nm_per_px=0.5):
    centres_px = np.asarray(centres_px, dtype=float)
    diameters_nm = np.asarray(diameters_nm, dtype=float)
    n = len(diameters_nm)
    if clipped is None:
        clipped = np.zeros(n, dtype=bool)
    else:
        clipped = np.asarray(clipped, dtype=bool)
    return SynthResult(
        image=np.zeros((4, 4), dtype=np.uint8),
        diameters_nm=diameters_nm,
        centres_px=centres_px,
        clipped=clipped,
        occluded_frac=np.zeros(n, dtype=float),
        nm_per_px=nm_per_px,
        scale_bar_nm=None,
        scale_bar_px=None,
        config=SynthConfig(nm_per_px=nm_per_px),
    )


def _result(centroids_rc):
    """A stand-in for `AnalysisResult`: `match_particles` only ever reads
    `result.particles[["centroid_row", "centroid_col"]]` and whether it is
    empty, so a bare object exposing just that is enough."""
    if not centroids_rc:
        particles = pd.DataFrame(columns=["centroid_row", "centroid_col"])
    else:
        particles = pd.DataFrame(centroids_rc, columns=["centroid_row", "centroid_col"])
    return SimpleNamespace(particles=particles)


def test_single_particle_within_tolerance_matches():
    # True radius is 50px/2=25 (100nm at 2px/nm... use nm_per_px=0.5 -> 100nm
    # true diameter = 200px, radius = 100px). A detection 10px off centre is
    # well inside tol_frac=0.6 * 100px = 60px tolerance.
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0], nm_per_px=0.5)
    result = _result([(108.0, 104.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 1
    assert ti.tolist() == [0]
    assert mi.tolist() == [0]


def test_detection_outside_tolerance_is_unmatched():
    # Same truth as above (radius 100px, tol = 60px), but the detection sits
    # 80px away -- outside tolerance, so it must come back unmatched rather
    # than forced onto the only truth particle available.
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0], nm_per_px=0.5)
    result = _result([(180.0, 100.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 1
    assert ti.tolist() == []
    assert mi.tolist() == []


def test_tol_frac_boundary_is_configurable():
    # A detection exactly 50px from a truth centroid whose radius is 100px:
    # tol_frac=0.4 -> tol=40px, too far, rejected; tol_frac=0.6 -> tol=60px,
    # within range, accepted. Pins that tol scales with tol_frac * true
    # radius, not some fixed pixel budget.
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0], nm_per_px=0.5)
    result = _result([(150.0, 100.0)])

    ti_tight, mi_tight, _ = match_particles(result, truth, tol_frac=0.4)
    assert ti_tight.tolist() == []
    assert mi_tight.tolist() == []

    ti_loose, mi_loose, _ = match_particles(result, truth, tol_frac=0.6)
    assert ti_loose.tolist() == [0]
    assert mi_loose.tolist() == [0]


def test_tolerance_scales_with_each_truth_particles_own_radius():
    # Two truth particles of very different size at the same tol_frac: the
    # larger one's absolute tolerance (in px) is correspondingly larger, so
    # a detection that is "close" in absolute terms can match the big
    # particle but not an equally-distant small one. This is what makes the
    # tolerance per-truth rather than a single global pixel budget.
    truth = _truth(
        centres_px=[[100.0, 100.0], [400.0, 100.0]],
        diameters_nm=[200.0, 20.0],   # radii: 200px and 20px at nm_per_px=0.5
        nm_per_px=0.5,
    )
    # 90px from the big particle (tol 0.6*200=120px -> matches);
    # 90px from the small particle would need tol 0.6*20=12px -> would not.
    result = _result([(190.0, 100.0), (490.0, 100.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 2
    pairs = dict(zip(ti.tolist(), mi.tolist()))
    assert pairs == {0: 0}  # only the big particle's detection matches


def test_clipped_truth_particles_are_never_candidates():
    # A clipped particle is excluded from the match pool entirely (per
    # `keep = ~truth.clipped`), even when a detection sits right on top of
    # it -- it must never silently absorb a detection meant for nothing, nor
    # be reported as matched.
    truth = _truth(
        centres_px=[[100.0, 100.0], [400.0, 400.0]],
        diameters_nm=[100.0, 100.0],
        clipped=[True, False],
    )
    # Detection sits exactly on the clipped particle's centroid, nowhere
    # near the one real (unclipped) particle.
    result = _result([(100.0, 100.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 1
    assert ti.tolist() == []
    assert mi.tolist() == []


def test_greedy_matching_prefers_globally_closest_pair_first():
    # T0 (index 0) and T1 (index 1) are both within tolerance of the single
    # available detection M0, but T1 is the closer of the two (5px vs
    # 35px). A buggy implementation that greedily assigns each truth
    # particle its nearest free detection *in truth-index order* (T0 first,
    # since it comes first) would wrongly hand M0 to T0 -- it has no way to
    # know a later truth particle wants it more. The actual contract is
    # global: the single closest (truth, detection) pair across the *whole*
    # distance matrix is claimed first, so T1 (the closer claimant) must
    # win M0, leaving T0 -- which has no other candidate in range --
    # unmatched.
    truth = _truth(
        centres_px=[[100.0, 100.0], [100.0, 140.0]],
        diameters_nm=[100.0, 100.0],   # radius 100px each, tol = 60px
    )
    result = _result([
        (100.0, 135.0),   # 35px from T0, 5px from T1 -- T1 is the closer claimant
    ])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 1
    pairs = dict(zip(ti.tolist(), mi.tolist()))
    assert pairs == {1: 0}   # T1 wins the only detection; T0 stays unmatched


def test_each_detection_and_truth_used_at_most_once():
    # One truth particle, two detections both within its tolerance: only
    # the closer detection may be claimed, and the farther one must come
    # back unmatched (not double-counted against the same truth particle).
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0])
    result = _result([(120.0, 100.0), (110.0, 100.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 2
    assert ti.tolist() == [0]
    assert mi.tolist() == [1]   # the 10px-away detection (index 1), not the 20px one


def test_no_measured_particles_returns_empty_without_touching_truth():
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0])
    result = _result([])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 0
    assert ti.tolist() == []
    assert mi.tolist() == []


def test_all_truth_clipped_returns_empty_but_still_reports_n_measured():
    truth = _truth(centres_px=[[100.0, 100.0]], diameters_nm=[100.0], clipped=[True])
    result = _result([(100.0, 100.0), (200.0, 200.0)])

    ti, mi, n_meas = match_particles(result, truth)

    assert n_meas == 2   # still the number of detections, even with no truth to match
    assert ti.tolist() == []
    assert mi.tolist() == []

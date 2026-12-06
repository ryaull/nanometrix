"""
Tests for the occlusion scenario added to `synth.py`.

BACKLOG.md asked for a scenario where part of a particle is "hidden behind
another particle" (as opposed to clipped by the frame edge, which
`allow_clipped_edges` / `clipped` already covered) so `validate.py` can
measure how much that specific kind of partial visibility biases the
pipeline's reported sizes and shapes. This file tests the generator side of
that: the new `occlusion_prob` / `occlusion_gap_frac*` `SynthConfig` fields
and the `occluded_frac` ground truth they produce.
"""

from __future__ import annotations

import numpy as np
import pytest

from nanometrix import SynthConfig, generate
from nanometrix.synth import _place_particles


class _IntegersCountingRNG:
    """Thin proxy around a numpy Generator that counts `.integers()` calls.

    `numpy.random.Generator` instances don't allow monkeypatching their
    methods directly (they're read-only C-level attributes), so this wraps
    one instead of patching it. `_place_particles` only calls `.integers()`
    to pick an occlusion target, so the count is a direct, white-box check
    that disabling occlusion draws no extra randomness.
    """

    def __init__(self, rng):
        self._rng = rng
        self.integers_calls = 0

    def integers(self, *args, **kwargs):
        self.integers_calls += 1
        return self._rng.integers(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def test_default_occlusion_prob_draws_no_extra_randomness():
    """occlusion_prob=0.0 is the default every existing scenario in
    validate.py and the test suite already relies on. It must not consume
    any extra draws from `rng`, or every seeded image already pinned
    elsewhere (including outputs/validation_results.csv) would silently
    change the moment this feature was added.
    """
    rng = _IntegersCountingRNG(np.random.default_rng(7))
    cfg = SynthConfig(n_particles=40, occlusion_prob=0.0)
    wanted = np.full(cfg.n_particles, 40.0)
    _place_particles(cfg, wanted, rng)
    assert rng.integers_calls == 0


def test_occlusion_prob_only_draws_targets_when_enabled():
    rng = _IntegersCountingRNG(np.random.default_rng(7))
    cfg = SynthConfig(n_particles=40, occlusion_prob=0.6)
    wanted = np.full(cfg.n_particles, 40.0)
    _place_particles(cfg, wanted, rng)
    assert rng.integers_calls > 0


def test_baseline_occlusion_is_negligible():
    """With occlusion disabled, the only overlap left is the ordinary
    near-touching gap rule (min_centre_gap_frac), which should leave
    occluded_frac essentially zero -- nothing like the deep, deliberate
    hiding the new scenario produces.
    """
    truth = generate(SynthConfig(seed=1, n_particles=50, occlusion_prob=0.0))
    assert truth.occluded_frac.shape == truth.diameters_nm.shape
    assert (truth.occluded_frac >= 0).all()
    assert (truth.occluded_frac <= 1).all()
    assert truth.occluded_frac.mean() < 0.01


def test_occlusion_prob_produces_substantial_hiding():
    truth = generate(SynthConfig(seed=1, n_particles=50, occlusion_prob=0.5))
    assert (truth.occluded_frac >= 0).all()
    assert (truth.occluded_frac <= 1).all()
    # At least some particles should be meaningfully hidden by a neighbour.
    assert (truth.occluded_frac > 0.2).any()
    assert truth.occluded_frac.mean() > 0.02


def test_occlusion_is_deterministic_given_a_seed():
    a = generate(SynthConfig(seed=42, n_particles=30, occlusion_prob=0.4))
    b = generate(SynthConfig(seed=42, n_particles=30, occlusion_prob=0.4))
    np.testing.assert_array_equal(a.image, b.image)
    np.testing.assert_array_equal(a.occluded_frac, b.occluded_frac)


def test_occluded_particles_are_not_double_counted_as_clipped():
    """Occlusion (hidden by a neighbour) and clipping (cut by the frame) are
    tracked separately; a particle fully inside the frame that is heavily
    occluded must not show up as `clipped`.
    """
    truth = generate(SynthConfig(seed=3, n_particles=60, occlusion_prob=0.5,
                                  allow_clipped_edges=False))
    heavily_occluded = truth.occluded_frac > 0.3
    assert heavily_occluded.any()
    assert not truth.clipped[heavily_occluded].any()


def test_diameters_hidden_nm_isolates_the_occluded_subpopulation():
    truth = generate(SynthConfig(seed=5, n_particles=60, occlusion_prob=0.5))
    hidden = truth.diameters_hidden_nm(min_occluded_frac=0.2)
    complete = truth.diameters_complete_nm
    assert len(hidden) <= len(complete)
    # Every "hidden" diameter must also be a member of the complete
    # (non-clipped) population -- occlusion filtering only narrows it further.
    assert set(np.round(hidden, 6)).issubset(set(np.round(complete, 6)))


def test_unknown_occlusion_field_rejected_like_any_other_override():
    with pytest.raises(TypeError):
        generate(SynthConfig(), occlusion_probability=0.5)  # typo'd field name

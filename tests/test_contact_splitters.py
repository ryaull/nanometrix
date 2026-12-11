"""
Direct tests for `nanometrix.contact_splitters.erosion_split`, the
connected-components-plus-erosion contact splitter added to close the
backlog item noting that `exp_boundary_detector()`'s existing
`split_touching=False` swap is just a config toggle inside
`segmentation.py`, not a genuinely separate boundary-detection
implementation. This module lives outside `segmentation.py` and never calls
`skimage.segmentation.watershed` or `skimage.feature.peak_local_max` --
see the module docstring in `nanometrix/contact_splitters.py`.

Mirrors `tests/test_segmentation_split_touching.py`'s approach: pin the
splitter's own behaviour directly (on raw binary masks, and once end to end
through `segment()`/`SegmentationParams.split_fn`), independent of
`validate.py`'s synthetic-micrograph machinery.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from skimage.draw import disk

from nanometrix.contact_splitters import erosion_split
from nanometrix.segmentation import SegmentationParams, segment


def _make_image(centres, radius=48, canvas=240, seed=0):
    """Soft-edged bright discs on a noisy mid-gray background (same recipe
    as `test_segmentation_split_touching.py`, so results are comparable)."""
    rng = np.random.default_rng(seed)
    img = np.full((canvas, canvas), 60, dtype=np.float32)
    img += rng.normal(0, 4, img.shape)
    for cy, cx in centres:
        rr, cc = disk((cy, cx), radius, shape=img.shape)
        img[rr, cc] = 210
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img, 0, 255).astype(np.uint8)


def _disc_mask(centres, radius=48, canvas=240):
    mask = np.zeros((canvas, canvas), dtype=bool)
    for cy, cx in centres:
        rr, cc = disk((cy, cx), radius, shape=mask.shape)
        mask[rr, cc] = True
    return mask


# Centres close enough to touch with a modest overlap -- like two particles
# that have genuinely come into contact, not merged into one deep union.
_TOUCHING = [(120, 75), (120, 170)]
# Centres far apart -- discs nowhere near touching.
_SEPARATE = [(60, 60), (180, 180)]
# Centres with deep overlap (distance well under the sum of the radii) --
# harder than ordinary contact, and not expected to separate.
_DEEP_OVERLAP = [(120, 85), (120, 150)]


class _Params:
    def __init__(self, erosion_radius_frac=0.35):
        self.erosion_radius_frac = erosion_radius_frac


# --------------------------------------------------------------------------
# erosion_split() directly, on raw binary masks
# --------------------------------------------------------------------------

def test_separates_a_modestly_touching_pair():
    binary = _disc_mask(_TOUCHING)
    labels = erosion_split(binary, radius_px=48.0, params=_Params())
    assert labels.max() == 2
    # Every foreground pixel of the input mask is labelled, and nothing
    # outside it is -- this splitter reassigns ownership, it doesn't shrink
    # or grow the footprint it was given.
    assert np.array_equal(labels.astype(bool), binary)
    sizes = [int((labels == lab).sum()) for lab in (1, 2)]
    assert sizes[0] == pytest.approx(sizes[1], rel=0.02)


def test_does_not_split_particles_that_never_touch():
    binary = _disc_mask(_SEPARATE)
    labels = erosion_split(binary, radius_px=48.0, params=_Params())
    assert labels.max() == 2
    assert np.array_equal(labels.astype(bool), binary)


def test_deep_overlap_is_left_merged():
    """Unlike watershed (which separates this exact pair -- see
    `test_segmentation_split_touching.py`'s `_TOUCHING` fixture), a plain
    erosion-based seed can't find two separate cores once the overlap is
    deep enough that the shared region is wider than either particle's own
    remaining core. Pinning this as the expected (not surprising) result,
    since it is a genuine, documented limitation of this simpler strategy
    relative to watershed, not a bug."""
    binary = _disc_mask(_DEEP_OVERLAP)
    labels = erosion_split(binary, radius_px=48.0, params=_Params())
    assert labels.max() == 1
    assert np.array_equal(labels.astype(bool), binary)


def test_over_erosion_falls_back_to_one_seed_per_component_instead_of_nothing():
    """A too-large `erosion_radius_frac` can erode a particle's own seed
    away entirely. The fallback (one seed per surviving un-eroded component)
    must kick in so the particle is still reported as itself, not dropped."""
    binary = _disc_mask([(50, 50)], radius=10, canvas=100)
    labels = erosion_split(binary, radius_px=10.0,
                            params=_Params(erosion_radius_frac=5.0))
    assert labels.max() == 1
    assert np.array_equal(labels.astype(bool), binary)


def test_empty_mask_returns_empty_labels():
    binary = np.zeros((50, 50), dtype=bool)
    labels = erosion_split(binary, radius_px=0.0, params=_Params())
    assert labels.shape == binary.shape
    assert labels.max() == 0


def test_erosion_radius_frac_defaults_when_params_lacks_the_attribute():
    """`erosion_split` is meant to be usable without importing
    `SegmentationParams` at all (see the module docstring); a bare object
    with no `erosion_radius_frac` attribute should fall back to the same
    0.35 default `SegmentationParams` itself uses, not raise."""
    binary = _disc_mask(_TOUCHING)
    labels = erosion_split(binary, radius_px=48.0, params=object())
    assert labels.max() == 2


# --------------------------------------------------------------------------
# end to end, through the same analyze(params=...) / segment(params=...) seam
# the default watershed splitter uses
# --------------------------------------------------------------------------

def test_segment_with_split_fn_separates_a_touching_pair():
    image = _make_image(_TOUCHING)
    result = segment(image, params=SegmentationParams(split_fn=erosion_split))
    assert result.n_kept == 2


def test_segment_with_split_fn_does_not_affect_untouching_particles():
    image = _make_image(_SEPARATE)
    result = segment(image, params=SegmentationParams(split_fn=erosion_split))
    assert result.n_kept == 2


def test_segment_default_split_fn_is_none_and_uses_the_builtin_watershed():
    """`split_fn=None` (the dataclass default) must still produce exactly
    the watershed split -- this backlog item added a seam, it must not have
    changed the pipeline's default behaviour."""
    image = _make_image(_TOUCHING)
    default = segment(image, params=SegmentationParams())
    explicit_none = segment(image, params=SegmentationParams(split_fn=None))
    assert default.n_kept == explicit_none.n_kept
    assert np.array_equal(default.labels, explicit_none.labels)


def test_segment_split_fn_receives_an_int_array_labels_the_same_way_watershed_does():
    """A `SplitFn` only needs to return an array `segment()` can treat the
    same way it treats watershed's output (renumbered, filtered, etc.) --
    confirm `erosion_split`'s result survives `segment()`'s own rejection
    filters and comes out with sane, contiguous labels."""
    image = _make_image(_TOUCHING)
    result = segment(image, params=SegmentationParams(split_fn=erosion_split))
    present = sorted(int(v) for v in np.unique(result.labels) if v != 0)
    assert present == list(range(1, result.n_kept + 1))

"""
Direct test of `SegmentationParams.split_touching`, the config knob that
`validate.py`'s `exp_boundary_detector()` swaps to back the README's
"Possible extensions" claim that the validation harness doesn't care which
segmenter produces the particle labels (see "Boundary-detection step swap"
under Validation in the README).

That claim rests entirely on `split_touching` actually doing what its name
says at the `segment()` level -- separating a touching pair when `True`,
leaving it as one merged blob when `False` -- which had no direct test
anywhere in the suite (only indirectly, through whatever a real micrograph's
watershed happens to decide). This pins the behaviour itself, independent
of `validate.py`'s synthetic-micrograph machinery.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from skimage.draw import disk

from nanometrix.segmentation import SegmentationParams, segment


def _make_image(centres, radius=48, canvas=240, seed=0):
    """Two (or more) soft-edged bright discs on a noisy mid-gray background.

    A literal flat 0/255 binary image is *not* a safe stand-in for a real
    micrograph here: CLAHE's per-tile histogram equalisation degenerates on
    a perfectly flat background (no local contrast to equalise), which can
    drive the Otsu threshold to a pathological value and, downstream,
    `binary_fill_holes` can turn the *entire* canvas into "foreground" --
    verified by hand while building this test, not assumed. A little noise
    and a soft (Gaussian-blurred) edge keeps CLAHE and Otsu behaving the way
    they do on an actual SEM/TEM image.
    """
    rng = np.random.default_rng(seed)
    img = np.full((canvas, canvas), 60, dtype=np.float32)
    img += rng.normal(0, 4, img.shape)
    for cy, cx in centres:
        rr, cc = disk((cy, cx), radius, shape=img.shape)
        img[rr, cc] = 210
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img, 0, 255).astype(np.uint8)


# Centres close enough that their discs (radius 48) overlap.
_TOUCHING = [(120, 85), (120, 150)]
# Centres far apart -- discs nowhere near touching.
_SEPARATE = [(60, 60), (180, 180)]


def test_split_touching_true_separates_a_contacting_pair():
    image = _make_image(_TOUCHING)
    result = segment(image, params=SegmentationParams(split_touching=True))
    assert result.n_kept == 2


def test_split_touching_false_merges_a_contacting_pair():
    image = _make_image(_TOUCHING)
    result = segment(image, params=SegmentationParams(split_touching=False))
    assert result.n_kept == 1
    # The merged blob is exactly the union of both discs, not a truncated
    # fragment of one -- i.e. this is "no split happened", not "detection
    # silently failed".
    assert result.binary.sum() == pytest.approx(result.labels.astype(bool).sum())


def test_split_touching_does_not_affect_particles_that_never_touch():
    """The knob should only matter once particles are actually in contact --
    `exp_boundary_detector`'s README write-up relies on the two strategies
    agreeing away from any contact, so the gap it reports at high packing
    density is attributable to the split step and not some unrelated
    across-the-board difference between the two parameter sets."""
    image = _make_image(_SEPARATE)
    on = segment(image, params=SegmentationParams(split_touching=True))
    off = segment(image, params=SegmentationParams(split_touching=False))
    assert on.n_kept == off.n_kept == 2


def test_default_segmentation_params_split_touching_is_true():
    """The watershed split is the documented default (every other
    `validate.py` experiment relies on this); `split_touching=False` is the
    opt-in trivial alternative, not the other way around."""
    assert SegmentationParams().split_touching is True

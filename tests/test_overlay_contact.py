"""A particle partly hidden by the scale-bar plate must not be measured.

Uses the project's own generator, whose particles are placed without regard
to where the plate is later drawn, so some always end up partly under it.
"""

import cv2
import numpy as np
import pytest

from nanometrix.calibration import calibrate
from nanometrix.segmentation import SegmentationParams, segment
from nanometrix.synth import generate


def _labels_near_plate(labels, plate):
    near = cv2.dilate(plate.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return set(np.unique(labels[near])) - {0}


@pytest.fixture(scope="module", params=["SEM", "TEM"])
def scene(request):
    truth = generate(seed=5000, modality=request.param)
    plate = calibrate(truth.image, manual_nm_per_px=truth.nm_per_px).overlay_mask
    assert plate is not None and plate.any()
    return truth.image, plate


def test_particles_cut_by_plate_are_discarded(scene):
    image, plate = scene
    old = segment(image, SegmentationParams(exclude_overlay_contact=False),
                  overlay_mask=plate)
    new = segment(image, overlay_mask=plate)
    cut = _labels_near_plate(old.labels, plate)
    assert cut, "scene no longer exercises the bug"
    assert not _labels_near_plate(new.labels, plate)
    assert new.n_kept == old.n_kept - len(cut)
    assert new.n_border_removed == old.n_border_removed + len(cut)


def test_without_overlay_nothing_changes(scene):
    image, _ = scene
    on = segment(image)
    off = segment(image, SegmentationParams(exclude_overlay_contact=False))
    assert np.array_equal(on.labels, off.labels)


def test_ground_truth_marks_particles_under_the_plate_as_clipped():
    """Otherwise the pipeline is scored as missing particles nobody can see."""
    with_bar = generate(seed=5000)
    without = generate(seed=5000, draw_scale_bar=False)
    assert np.array_equal(with_bar.centres_px, without.centres_px)
    assert np.all(with_bar.clipped >= without.clipped)
    assert with_bar.clipped.sum() > without.clipped.sum()

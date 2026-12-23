"""
Tests for `score_external.py`, the harness that scores the pipeline against
an externally supplied, real annotated dataset.

BACKLOG.md asked to find an openly licensed, annotated real SEM/TEM dataset
and score the pipeline on it. Several candidates were found (a CC BY 4.0
gold-nanoparticle TEM set on data-collections.psdi.ac.uk, among others), but
every one is hosted outside this environment's network allowlist (GitHub and
the standard package registries only) -- confirmed directly by a blocked
request, not assumed -- so none could actually be downloaded and scored this
session. What *is* feasible, and genuinely useful work towards that same
goal, is the scoring harness itself: IoU-based mask matching against
`AnalysisResult.labels`, plus size/shape agreement on the matched particles,
ready for whoever next has network access to the real data. These tests
verify that harness is correct using small, hand-built label arrays with
known overlaps (so the expected IoU/precision/recall is exact, not
estimated) and the project's own synthetic generator as a stand-in fixture
-- never a real dataset, and never presented as a real-accuracy result.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from nanometrix import SynthConfig, generate
from score_external import (
    _find_pairs,
    greedy_iou_match,
    load_label_image,
    mask_iou_pairs,
    score_pair,
    self_test,
)


# --------------------------------------------------------------------------
# mask_iou_pairs
# --------------------------------------------------------------------------

def test_mask_iou_pairs_exact_known_overlap():
    # Two 4x4 squares (areas 16 each) overlapping in a 2x4 strip (area 8):
    # intersection 8, union 16+16-8=24, IoU = 1/3.
    pred = np.zeros((10, 10), dtype=np.int32)
    truth = np.zeros((10, 10), dtype=np.int32)
    pred[0:4, 0:4] = 1
    truth[2:6, 0:4] = 1
    p_ids, t_ids, ious = mask_iou_pairs(pred, truth)
    assert list(p_ids) == [1]
    assert list(t_ids) == [1]
    assert ious[0] == pytest.approx(8 / 24)


def test_mask_iou_pairs_no_overlap_returns_empty():
    pred = np.zeros((10, 10), dtype=np.int32)
    truth = np.zeros((10, 10), dtype=np.int32)
    pred[0:3, 0:3] = 1
    truth[7:10, 7:10] = 1
    p_ids, t_ids, ious = mask_iou_pairs(pred, truth)
    assert len(p_ids) == 0 and len(t_ids) == 0 and len(ious) == 0


def test_mask_iou_pairs_identical_masks_give_iou_one():
    pred = np.zeros((10, 10), dtype=np.int32)
    pred[3:7, 3:7] = 5  # arbitrary non-1 label id
    truth = np.zeros((10, 10), dtype=np.int32)
    truth[3:7, 3:7] = 9
    p_ids, t_ids, ious = mask_iou_pairs(pred, truth)
    assert list(p_ids) == [5]
    assert list(t_ids) == [9]
    assert ious[0] == pytest.approx(1.0)


def test_mask_iou_pairs_handles_multiple_particles_independently():
    pred = np.zeros((10, 10), dtype=np.int32)
    truth = np.zeros((10, 10), dtype=np.int32)
    # particle A: identical masks (IoU 1)
    pred[0:2, 0:2] = 1
    truth[0:2, 0:2] = 1
    # particle B: pred only (no overlap with any truth -> never appears)
    pred[5:7, 5:7] = 2
    # particle C: truth only
    truth[8:10, 8:10] = 2
    p_ids, t_ids, ious = mask_iou_pairs(pred, truth)
    assert len(p_ids) == 1
    assert p_ids[0] == 1 and t_ids[0] == 1 and ious[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# greedy_iou_match
# --------------------------------------------------------------------------

def test_greedy_iou_match_respects_threshold_and_one_to_one():
    pred_ids = np.array([1, 1, 2])
    truth_ids = np.array([10, 11, 11])
    ious = np.array([0.9, 0.4, 0.95])
    matches = greedy_iou_match(pred_ids, truth_ids, ious, iou_threshold=0.5)
    # Highest IoU first: (2, 11, 0.95) is taken, which uses up truth id 11,
    # so (1, 11, 0.4) can never be taken anyway (both below threshold and
    # truth already used); (1, 10, 0.9) is still free and clears the bar.
    assert sorted(matches, key=lambda m: m[0]) == [(1, 10, pytest.approx(0.9)),
                                                    (2, 11, pytest.approx(0.95))]


def test_greedy_iou_match_each_id_used_at_most_once():
    # pred 1 overlaps both truth 1 (IoU .9) and truth 2 (IoU .8); pred 2 only
    # overlaps truth 2 (IoU .6). Greedy must not double-book truth 2.
    pred_ids = np.array([1, 1, 2])
    truth_ids = np.array([1, 2, 2])
    ious = np.array([0.9, 0.8, 0.6])
    matches = greedy_iou_match(pred_ids, truth_ids, ious, iou_threshold=0.5)
    assert len(matches) == 2
    used_p = {m[0] for m in matches}
    used_t = {m[1] for m in matches}
    assert len(used_p) == 2 and len(used_t) == 2
    assert (1, 1, pytest.approx(0.9)) in matches


def test_greedy_iou_match_below_threshold_excluded():
    pred_ids = np.array([1])
    truth_ids = np.array([1])
    ious = np.array([0.3])
    assert greedy_iou_match(pred_ids, truth_ids, ious, iou_threshold=0.5) == []


# --------------------------------------------------------------------------
# score_pair, against hand-built label arrays (no analyze() involved on the
# truth side, but analyze() does run on a real pixel array for the prediction)
# --------------------------------------------------------------------------

def test_score_pair_perfect_detection_on_synthetic_image():
    truth = generate(SynthConfig(seed=3, n_particles=30))
    fair = truth.labels.copy()
    clipped_ids = np.nonzero(truth.clipped)[0] + 1
    fair[np.isin(fair, clipped_ids)] = 0

    row = score_pair(truth.image, fair, iou_threshold=0.5, nm_per_px=truth.nm_per_px)
    assert row["n_true"] > 0
    assert row["precision"] > 0.8
    assert row["recall"] > 0.8
    assert row["mean_size_error_frac"] < 0.25
    assert row["n_matched_for_shape"] == row["true_positives"]


def test_score_pair_raises_on_shape_mismatch():
    truth = generate(SynthConfig(seed=3, n_particles=10))
    bad_truth = np.zeros((5, 5), dtype=np.int32)
    with pytest.raises(ValueError, match="shape"):
        score_pair(truth.image, bad_truth)


def test_score_pair_handles_no_ground_truth_particles():
    truth = generate(SynthConfig(seed=3, n_particles=1))
    empty_truth = np.zeros_like(truth.labels)
    row = score_pair(truth.image, empty_truth, nm_per_px=truth.nm_per_px)
    assert row["n_true"] == 0
    assert row["false_negatives"] == 0
    # recall is defined as 1.0 when there was nothing to find and nothing was
    # reported as a false negative by definition; precision reflects however
    # many detections the (presumably near-empty) image still produced.
    assert row["recall"] == 1.0


# --------------------------------------------------------------------------
# load_label_image
# --------------------------------------------------------------------------

def test_load_label_image_grayscale_roundtrip(tmp_path):
    arr = np.zeros((20, 20), dtype=np.int32)
    arr[2:5, 2:5] = 1
    arr[10:15, 10:15] = 2
    path = tmp_path / "labels.tiff"
    Image.fromarray(arr, mode="I").save(path)
    loaded = load_label_image(path)
    assert loaded.shape == arr.shape
    assert set(np.unique(loaded)) == {0, 1, 2}
    np.testing.assert_array_equal(loaded == 1, arr == 1)
    np.testing.assert_array_equal(loaded == 2, arr == 2)


def test_load_label_image_rgb_remaps_colours_background_is_majority(tmp_path):
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    rgb[:, :] = (50, 50, 50)          # background colour, not black
    rgb[2:6, 2:6] = (255, 0, 0)       # particle A
    rgb[12:16, 12:16] = (0, 255, 0)   # particle B
    path = tmp_path / "labels.png"
    Image.fromarray(rgb, mode="RGB").save(path)

    loaded = load_label_image(path)
    assert loaded.shape == (20, 20)
    # exactly one id is background (the majority colour) and it must be 0
    ids, counts = np.unique(loaded, return_counts=True)
    assert 0 in ids
    background_id_is_majority = ids[np.argmax(counts)] == 0
    assert background_id_is_majority
    # the two particle regions survive as two distinct non-zero ids
    non_bg_ids = {int(loaded[4, 4]), int(loaded[14, 14])}
    assert len(non_bg_ids) == 2
    assert 0 not in non_bg_ids


# --------------------------------------------------------------------------
# _find_pairs
# --------------------------------------------------------------------------

def test_find_pairs_matches_by_stem_and_skips_unmatched(tmp_path, capsys):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    img = np.zeros((10, 10), dtype=np.uint8)
    Image.fromarray(img).save(images_dir / "a.png")
    Image.fromarray(img).save(images_dir / "b.png")  # no matching label file
    Image.fromarray(np.zeros((10, 10), dtype=np.int32), mode="I").save(
        labels_dir / "a.tiff"
    )

    pairs = _find_pairs(images_dir, labels_dir)
    assert len(pairs) == 1
    assert pairs[0][0].name == "a.png"
    assert pairs[0][1].name == "a.tiff"

    err = capsys.readouterr().err
    assert "b.png" in err and "no ground-truth label file" in err


# --------------------------------------------------------------------------
# self_test() -- the module's own documented synthetic stand-in check
# --------------------------------------------------------------------------

def test_self_test_passes(capsys):
    assert self_test() == 0
    out = capsys.readouterr().out
    assert "synthetic stand-in, not real data" in out
    assert "self-test passed" in out

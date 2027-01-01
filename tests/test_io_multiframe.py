"""
Regression test for `nanometrix.io.load_grayscale` silently analysing only
the first frame of a multi-page/multi-frame image (see BACKLOG.md).

Some instruments save a z-stack or multi-channel acquisition as a single
multi-page TIFF. Before this change, `load_grayscale` called `Image.open`
and `.load()`, which decodes only the *current* (first) frame -- PIL never
raises or warns about the other frames existing, so a user pointing
NanoMetrix at such a file got a full, ordinary-looking result for an
arbitrary single frame with no indication anything was skipped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nanometrix.io import load_grayscale


def _save_multiframe(path: Path, *means: int) -> Path:
    frames = [Image.fromarray(np.full((10, 10), m, dtype=np.uint8)) for m in means]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    return path


def test_load_grayscale_rejects_two_frame_tiff(tmp_path):
    path = _save_multiframe(tmp_path / "zstack.tif", 50, 200)

    with pytest.raises(ValueError, match="2 frames"):
        load_grayscale(path)


def test_load_grayscale_rejects_multiframe_tiff_naming_the_file(tmp_path):
    path = _save_multiframe(tmp_path / "zstack.tif", 50, 200)

    with pytest.raises(ValueError, match="zstack.tif"):
        load_grayscale(path)


def test_load_grayscale_rejects_many_frame_tiff_with_correct_count(tmp_path):
    path = _save_multiframe(tmp_path / "stack5.tif", 10, 20, 30, 40, 50)

    with pytest.raises(ValueError, match="5 frames"):
        load_grayscale(path)


def test_load_grayscale_still_accepts_ordinary_single_frame_tiff(tmp_path):
    # A plain single-page TIFF must not be mistaken for multi-frame: PIL
    # exposes `n_frames` (defaulting to 1) on formats that support it, and
    # the guard must only fire when there is genuinely more than one.
    path = tmp_path / "single.tif"
    Image.fromarray(np.full((10, 10), 123, dtype=np.uint8)).save(path)

    out = load_grayscale(path)

    assert out.shape == (10, 10)
    assert np.all(out == 123)


def test_load_grayscale_still_accepts_ordinary_png(tmp_path):
    # PNG has no `n_frames` concept at all (PIL doesn't set the attribute),
    # so the `getattr(..., 1)` default must keep these working unaffected.
    path = tmp_path / "plain.png"
    Image.fromarray(np.full((10, 10), 77, dtype=np.uint8)).save(path)

    out = load_grayscale(path)

    assert out.shape == (10, 10)
    assert np.all(out == 77)

"""
Regression tests for `nanometrix.io.load_grayscale`'s non-8-bit input paths.

`load_grayscale`'s own docstring and body handle this explicitly -- "16-bit
micrographs are common" -- but, before this file, nothing in the suite ever
exercised it: every image `tests/*.py` builds on the fly is created with
`Image.fromarray(np.uint8(...))`, and the five bundled `samples/*.png` files
are themselves ordinary 8-bit grayscale PNGs (see test_pipeline_smoke.py).
That leaves the entire non-`uint8` branch of `load_grayscale` --

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = ((arr - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros_like(arr)
        arr = arr.astype(np.uint8)

-- and the `img.mode not in ("L", "I;16", "I")` conversion above it completely
untested. That matters in practice, not just on paper: real microscope
detectors very commonly save 16-bit TIFFs (PIL decodes these as mode
`"I;16"`, `uint16` after `np.asarray`), and some tooling emits 32-bit integer
TIFFs (PIL mode `"I"`, `int32`) or RGB screenshots of an instrument's live
view. A silent off-by-something in the min-max stretch, the `hi == lo`
guard, or the "L"-conversion luminance weights would corrupt every
downstream size measurement for exactly the real-world inputs this
project's own docs call out as common, while every existing test (8-bit
synthetic PNGs only) stayed green throughout.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nanometrix import analyze
from nanometrix.io import load_grayscale
from nanometrix.synth import SynthConfig, generate


def _save(arr: np.ndarray, path: Path, mode: str | None = None) -> Path:
    img = Image.fromarray(arr) if mode is None else Image.fromarray(arr, mode=mode)
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# 16-bit grayscale (PIL mode "I;16", e.g. a real detector's TIFF output)
# ---------------------------------------------------------------------------

def test_load_grayscale_rescales_16bit_image_linearly_to_uint8(tmp_path):
    arr16 = np.array([[0, 65535], [16384, 49151]], dtype=np.uint16)
    path = _save(arr16, tmp_path / "scan16.tif")

    out = load_grayscale(path)

    assert out.dtype == np.uint8
    # min -> 0, max -> 255, and the two interior values at the formula's own
    # linear stretch (lo=0, hi=65535), truncated (not rounded) to uint8 --
    # matching load_grayscale's own `.astype(np.uint8)` on the float result.
    assert out.tolist() == [[0, 255], [63, 191]]


def test_load_grayscale_16bit_output_is_monotonic_in_the_input(tmp_path):
    # A stronger, less implementation-specific property than pinning exact
    # numbers: rescaling must preserve order. A bug that scrambled rows/cols
    # or mixed up lo/hi would still map 0->something and max->something, but
    # would very likely break monotonicity.
    values = np.array([0, 1000, 10000, 32768, 60000, 65535], dtype=np.uint16)
    arr16 = values.reshape(1, -1)
    path = _save(arr16, tmp_path / "ramp16.tif")

    out = load_grayscale(path)[0]

    assert out[0] == 0
    assert out[-1] == 255
    assert np.all(np.diff(out.astype(int)) >= 0), "rescale must not reorder values"


def test_load_grayscale_handles_constant_16bit_image_without_warning_or_nan(tmp_path):
    # hi == lo (a perfectly flat image -- a dead detector region, a blank
    # calibration frame) must hit the explicit `hi > lo` guard, not divide by
    # zero. Turn warnings into errors so a regression (removing the guard)
    # fails loudly here instead of only showing up as a silent all-NaN image
    # three steps downstream.
    arr16 = np.full((5, 5), 40000, dtype=np.uint16)
    path = _save(arr16, tmp_path / "flat16.tif")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = load_grayscale(path)

    assert out.dtype == np.uint8
    assert np.all(out == 0)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------------------------------
# 32-bit integer grayscale (PIL mode "I")
# ---------------------------------------------------------------------------

def test_load_grayscale_rescales_32bit_mode_I_image_to_uint8(tmp_path):
    arr32 = np.array([[0, 1_000_000], [250_000, 750_000]], dtype=np.int32)
    path = _save(arr32, tmp_path / "scan32.tif")

    out = load_grayscale(path)

    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 255], [63, 191]]


# ---------------------------------------------------------------------------
# RGB input (e.g. a screenshot of an instrument's colour live view)
# ---------------------------------------------------------------------------

def test_load_grayscale_converts_rgb_to_luminance_weighted_grayscale(tmp_path):
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 100  # R
    rgb[..., 1] = 150  # G
    rgb[..., 2] = 200  # B
    path = _save(rgb, tmp_path / "rgb.png")

    out = load_grayscale(path)

    assert out.dtype == np.uint8
    assert out.shape == (4, 4)
    # Luminance-weighted (ITU-R 601-2: ~0.299 R + 0.587 G + 0.114 B), not a
    # plain channel average (which would give 150) or a single-channel pick
    # (100, 150, or 200) -- a wrong conversion would land far outside this.
    expected = 0.299 * 100 + 0.587 * 150 + 0.114 * 200
    assert abs(int(out[0, 0]) - expected) <= 2
    assert np.all(out == out[0, 0]), "uniform RGB input must stay uniform"


# ---------------------------------------------------------------------------
# End-to-end: a real 16-bit TIFF must analyse the same as its 8-bit twin
# ---------------------------------------------------------------------------

def test_16bit_tiff_round_trips_byte_exact_when_spanning_the_full_range(tmp_path):
    """A 16-bit image that is an exact linear widening of a full-range 8-bit
    one (v16 = v8 * 257, so 0->0 and 255->65535) must decode back to the
    identical uint8 array -- the stretch load_grayscale applies is then an
    identity, byte for byte, not just "close"."""
    synth = generate(SynthConfig(
        seed=3, width=256, height=192, n_particles=15, draw_scale_bar=False,
    ))
    v8 = synth.image.copy()
    # Force two background (non-particle) pixels to the extremes so the
    # 16-bit array's own min/max exactly match uint8's native range.
    bg_rows, bg_cols = np.where(synth.labels == 0)
    assert len(bg_rows) >= 2, "synthetic frame has no background pixels"
    v8[bg_rows[0], bg_cols[0]] = 0
    v8[bg_rows[1], bg_cols[1]] = 255
    assert v8.min() == 0 and v8.max() == 255

    v16 = v8.astype(np.uint16) * 257
    path = _save(v16, tmp_path / "widened.tif")

    recovered = load_grayscale(path)

    assert np.array_equal(recovered, v8)


def test_full_pipeline_finds_identical_particles_on_16bit_tiff_vs_8bit_source(tmp_path):
    """The point of the byte-exact round trip above: feed both the original
    8-bit array and its 16-bit-widened, load_grayscale-recovered twin through
    the *actual* `analyze()` pipeline and confirm they report the same
    particles -- not just that the pixel array matches in isolation."""
    synth = generate(SynthConfig(
        seed=3, width=256, height=192, n_particles=15, draw_scale_bar=False,
    ))
    v8 = synth.image.copy()
    bg_rows, bg_cols = np.where(synth.labels == 0)
    v8[bg_rows[0], bg_cols[0]] = 0
    v8[bg_rows[1], bg_cols[1]] = 255

    v16 = v8.astype(np.uint16) * 257
    path = _save(v16, tmp_path / "widened.tif")
    recovered = load_grayscale(path)

    result_8bit = analyze(v8, nm_per_px=synth.nm_per_px)
    result_16bit = analyze(recovered, nm_per_px=synth.nm_per_px)

    assert result_16bit.n_particles == result_8bit.n_particles
    assert result_16bit.n_particles > 0
    pd_testing_cols = ["ecd_nm", "circularity", "solidity"]
    for col in pd_testing_cols:
        a = result_8bit.particles[col].to_numpy()
        b = result_16bit.particles[col].to_numpy()
        assert np.array_equal(a, b), f"{col} differs between 8-bit and 16-bit-sourced runs"

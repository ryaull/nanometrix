"""
Direct unit tests for nanometrix.viz's figure-building functions.

Before this file, viz.py was only exercised indirectly: via
test_app_smoke.py (which renders the app and checks it doesn't raise) and
test_pipeline_smoke.py's check on `result.report()`'s *text*. No test
called overlay_figure/distribution_figure/shape_figure directly, so a
regression in axis count, legend wiring, or an edge case (a single
particle, an empty particle table) could only surface as an opaque
Streamlit/matplotlib failure several calls away from its real cause.

Note on this backlog item's premise: viz.py defines three figure-building
functions, not four. The "report panel" the backlog item names is
`AnalysisResult.report()` / `metrics.format_report()`, which render a
*text* report (already covered elsewhere), not a `matplotlib.figure.Figure`
-- there is no fourth figure function to test here. So this file covers the
three real ones directly, on small synthetic particle data built the same
way tests/test_metrics.py does, rather than only through the app/pipeline
smoke tests.

Each test asserts a Figure comes back and checks the number of
axes/artists it is expected to contain, including the edge cases the
backlog item calls out: a single particle and an empty particle table.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from skimage.draw import disk
from skimage.measure import label

from nanometrix.metrics import measure_particles, summarize_sizes
from nanometrix.viz import distribution_figure, overlay_figure, shape_figure


# --------------------------------------------------------------------------
# synthetic fixtures -- same approach as tests/test_metrics.py: shapes drawn
# directly into small labelled arrays, no real micrograph or segmentation
# needed to know whether the figure functions handle their inputs correctly.
# --------------------------------------------------------------------------

def _labels_from_mask(mask: np.ndarray) -> np.ndarray:
    return label(mask.astype(np.uint8))


def _single_disk(radius: int = 20, canvas: int = 100, nm_per_px: float = 2.0):
    mask = np.zeros((canvas, canvas), dtype=np.uint8)
    rr, cc = disk((canvas // 2, canvas // 2), radius, shape=mask.shape)
    mask[rr, cc] = 1
    labels = _labels_from_mask(mask)
    image = (mask * 200).astype(np.uint8)
    df = measure_particles(labels, nm_per_px=nm_per_px)
    return image, labels, df


def _two_disks(canvas: int = 150, nm_per_px: float = 2.0):
    mask = np.zeros((canvas, canvas), dtype=np.uint8)
    rr, cc = disk((40, 40), 15, shape=mask.shape)
    mask[rr, cc] = 1
    rr, cc = disk((110, 110), 25, shape=mask.shape)
    mask[rr, cc] = 1
    labels = _labels_from_mask(mask)
    image = (mask * 180).astype(np.uint8)
    df = measure_particles(labels, nm_per_px=nm_per_px)
    return image, labels, df


def _empty(canvas: int = 60):
    image = np.zeros((canvas, canvas), dtype=np.uint8)
    labels = np.zeros((canvas, canvas), dtype=int)
    df = measure_particles(labels)
    return image, labels, df


# --------------------------------------------------------------------------
# overlay_figure
# --------------------------------------------------------------------------

def test_overlay_figure_single_particle_returns_figure_with_colorbar_axes():
    image, labels, df = _single_disk()
    diam = df["ecd_nm"].to_numpy()
    fig = overlay_figure(image, labels, diam, unit="nm")
    assert isinstance(fig, Figure)
    # Main image axes plus one colorbar axes, since there's a finite
    # diameter to colour by.
    assert len(fig.axes) == 2
    assert "n = 1" in fig.axes[0].get_title()
    assert len(fig.axes[0].lines) == 1   # one contour for one particle


def test_overlay_figure_multiple_particles_draws_one_contour_each():
    image, labels, df = _two_disks()
    diam = df["ecd_nm"].to_numpy()
    fig = overlay_figure(image, labels, diam, unit="nm")
    assert len(fig.axes) == 2
    assert "n = 2" in fig.axes[0].get_title()
    assert len(fig.axes[0].lines) == 2


def test_overlay_figure_show_index_adds_one_text_label_per_particle():
    image, labels, df = _two_disks()
    diam = df["ecd_nm"].to_numpy()
    fig = overlay_figure(image, labels, diam, unit="nm", show_index=True)
    assert len(fig.axes[0].texts) == 2


def test_overlay_figure_mismatched_diameters_falls_back_to_pixel_sizes():
    """If `diameters` doesn't line up 1:1 with the regions found, the
    function must recompute sizes from area in pixels rather than raising,
    or silently mislabelling a particle with someone else's diameter."""
    image, labels, _ = _two_disks()
    fig = overlay_figure(image, labels, diameters=np.array([1.0]), unit="nm")
    assert isinstance(fig, Figure)
    assert "px" in fig.axes[1].get_ylabel()


def test_overlay_figure_no_diameters_argument_computes_from_area():
    image, labels, _ = _single_disk()
    fig = overlay_figure(image, labels)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def test_overlay_figure_empty_label_image_does_not_raise():
    image, labels, _ = _empty()
    fig = overlay_figure(image, labels, np.array([]), unit="nm")
    assert isinstance(fig, Figure)
    assert "n = 0" in fig.axes[0].get_title()
    # No particles -> nothing finite to colour by -> no colorbar axes.
    assert len(fig.axes) == 1


# --------------------------------------------------------------------------
# distribution_figure
# --------------------------------------------------------------------------

def test_distribution_figure_normal_population_has_hist_fit_and_cumulative():
    d = np.array([10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 9.0, 11.0])
    stats = summarize_sizes(d, unit="nm")
    fig = distribution_figure(d, stats, unit="nm")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    hist_ax, cum_ax = fig.axes
    assert len(hist_ax.patches) > 0   # histogram bars
    assert len(hist_ax.lines) == 4    # log-normal fit curve + D10/D50/D90
    assert len(cum_ax.lines) == 7     # cumulative curve + 3 percentile markers (x2 each)


def test_distribution_figure_without_stats_omits_percentile_lines():
    d = np.array([10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 9.0, 11.0])
    fig = distribution_figure(d, stats=None, unit="nm")
    hist_ax, cum_ax = fig.axes
    assert len(hist_ax.lines) == 1   # just the log-normal fit curve, no D10/D50/D90
    assert len(cum_ax.lines) == 7    # the cumulative panel doesn't depend on `stats`


def test_distribution_figure_single_particle_does_not_raise():
    d = np.array([17.5])
    stats = summarize_sizes(d, unit="nm")
    fig = distribution_figure(d, stats, unit="nm")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def test_distribution_figure_empty_particle_table_shows_placeholder_text():
    fig = distribution_figure(np.array([]), None, unit="nm")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert any("no particles" in t.get_text() for t in ax.texts)


def test_distribution_figure_all_nonfinite_input_is_treated_as_empty():
    """-1, 0 and NaN are all filtered out before plotting, so this must hit
    the same empty-input path as an actually-empty array, not raise trying
    to histogram or log-transform them."""
    fig = distribution_figure(np.array([np.nan, -1.0, 0.0]), None, unit="nm")
    assert isinstance(fig, Figure)
    for ax in fig.axes:
        assert any("no particles" in t.get_text() for t in ax.texts)


# --------------------------------------------------------------------------
# shape_figure
# --------------------------------------------------------------------------

def test_shape_figure_single_particle_scatter():
    _, _, df = _single_disk()
    fig = shape_figure(df)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].collections) == 1   # one scatter collection


def test_shape_figure_multiple_particles_scatter():
    _, _, df = _two_disks()
    fig = shape_figure(df)
    assert len(fig.axes[0].collections) == 1
    offsets = fig.axes[0].collections[0].get_offsets()
    assert len(offsets) == 2


def test_shape_figure_uses_pixel_units_when_uncalibrated():
    _, labels, _ = _single_disk()
    df_uncalibrated = measure_particles(labels)   # no nm_per_px given
    fig = shape_figure(df_uncalibrated)
    assert "px" in fig.axes[0].get_xlabel()


def test_shape_figure_empty_dataframe_shows_placeholder_without_raising():
    _, _, empty_df = _empty()
    fig = shape_figure(empty_df)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert any("no particles" in t.get_text() for t in fig.axes[0].texts)


def test_shape_figure_none_input_shows_placeholder_without_raising():
    fig = shape_figure(None)
    assert isinstance(fig, Figure)
    assert any("no particles" in t.get_text() for t in fig.axes[0].texts)

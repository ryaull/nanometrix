"""
Smoke tests for app.py (the Streamlit UI).

Every other entry point -- cli.py and the library API (analyze()) -- already
has end-to-end coverage via test_pipeline_smoke.py; app.py had none. These
tests drive the actual Streamlit script with streamlit.testing.v1.AppTest
and check that it renders without raising, using the real bundled
samples/*.png images uploaded through the widget the way a user would
(not a mocked-out pipeline), so they catch a regression in app.py's own
code -- file loading, widget wiring, result rendering -- on top of what
test_pipeline_smoke.py already covers for analyze() itself.

AppTest.from_file() needs a real Streamlit script run in "bare mode"; it
does not need `streamlit run` or a browser.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nanometrix.segmentation import SegmentationParams

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_IMAGES = sorted(SAMPLES_DIR.glob("*.png"))

# Dense enough that the watershed and erosion contact-splitters genuinely
# disagree, deterministically -- the same image tests/test_cli_splitter.py
# uses to prove cli.py's --splitter flag reaches segment(): --splitter
# watershed (default) keeps 75 particles through the full analyze()
# pipeline, --splitter erosion keeps 73.
DENSE_SAMPLE = SAMPLES_DIR / "sem_dense_40nm.png"


def test_sample_images_are_present():
    # If this fails, every parametrized test below is meaningless -- make
    # that obvious rather than letting them all silently collect zero cases.
    assert SAMPLE_IMAGES, f"no sample images found under {SAMPLES_DIR}"


def test_app_renders_without_raising_on_default_demo_image():
    """With no file uploaded, the sidebar's "use a synthetic demo image"
    checkbox defaults on (`value=uploaded is None`), so the app should run
    end-to-end on its own, with no interaction needed."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    particles = next(m for m in at.metric if m.label == "Particles")
    assert int(particles.value) > 0


@pytest.mark.parametrize("image_path", SAMPLE_IMAGES, ids=lambda p: p.stem)
def test_app_renders_without_raising_on_bundled_sample(image_path):
    """Upload a real bundled micrograph (not the synthetic demo path) and
    check the app runs the real pipeline -- calibration, segmentation, all
    three plots, the per-particle table -- without an exception, the same
    way test_pipeline_smoke.py's test_full_pipeline_returns_nonempty_particle_table
    checks analyze() itself."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)

    at.file_uploader[0].set_value(
        (image_path.name, image_path.read_bytes(), "image/png")
    )
    at.run(timeout=120)

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    particles = next(m for m in at.metric if m.label == "Particles")
    assert int(particles.value) > 0

    # Every bundled sample has a genuine, burnt-in scale bar, so results
    # come back in nm, not pixels -- a silent fallback to "Mean circularity"
    # instead of "D50 (nm)"/"Surface area" would mean calibration failed.
    metric_labels = {m.label for m in at.metric}
    assert any(label.startswith("D50") for label in metric_labels)

    # The particle overlay, the size-distribution plot and the shape plot
    # (st.pyplot renders as a static image in the test tree).
    assert len(at.image) == 3
    assert len(at.dataframe) == 1


def test_app_reports_a_clear_error_on_an_unreadable_upload(tmp_path):
    """An uploaded file that isn't a decodable image should surface as the
    app's own `st.error(...)` + `st.stop()` -- the same `load_grayscale`
    `ValueError` path `test_image_validation.py` already covers for the
    library call, and `cli.py` for the command line -- not an uncaught
    traceback in the UI."""
    bad_file = tmp_path / "not_an_image.png"
    bad_file.write_bytes(b"this is not a png file")

    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)
    at.file_uploader[0].set_value(
        (bad_file.name, bad_file.read_bytes(), "image/png")
    )
    at.run(timeout=60)

    assert not at.exception, at.exception
    assert at.error, "expected a visible st.error(...) for an unreadable upload"
    assert "could not read the uploaded file" in at.error[0].value.lower()


def _particle_count(at: AppTest) -> int:
    return int(next(m for m in at.metric if m.label == "Particles").value)


def test_advanced_section_exposes_segmentationparams_knobs_with_matching_defaults():
    """Before this, `SegmentationParams.peak_min_distance_frac` and
    `.min_solidity` had no UI control at all -- every analysis run through
    the web app used the hardcoded dataclass default no matter what, unlike
    `cli.py`'s `--min-area`/`--polarity`/`--no-split`/`--keep-border`, which
    the sidebar already mirrored. This checks the collapsed "Advanced"
    sidebar expander exists and exposes exactly the three knobs most worth
    tuning per-sample (`min_area_px`, `peak_min_distance_frac`,
    `min_solidity`), each defaulting to `SegmentationParams`' own default --
    not a hand-copied number that can silently drift out of sync with the
    library's real default."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)

    assert not at.exception, at.exception
    advanced = next((e for e in at.expander if e.label == "Advanced"), None)
    assert advanced is not None, "expected a collapsed 'Advanced' expander"

    sliders_by_key = {s.key: s for s in advanced.slider}
    assert sliders_by_key.keys() == {
        "min_area_px", "peak_min_distance_frac", "min_solidity",
    }
    assert sliders_by_key["min_area_px"].value == SegmentationParams.min_area_px
    assert (sliders_by_key["peak_min_distance_frac"].value
            == SegmentationParams.peak_min_distance_frac)
    assert sliders_by_key["min_solidity"].value == SegmentationParams.min_solidity

    # Every slider should also carry real help text, not be left bare --
    # the whole point of the item was surfacing the README's existing
    # trade-off guidance for each knob.
    for slider in sliders_by_key.values():
        assert slider.help, f"{slider.key} has no help text"


def test_advanced_min_solidity_slider_actually_changes_the_result():
    """Not just decorative: driving `min_solidity` to the top of its range
    should reject essentially every detected particle on the demo image,
    the same way calling `analyze(..., params=SegmentationParams(
    min_solidity=0.999))` directly would. Proves the slider's value really
    reaches `analyze()` through the `SegmentationParams(...)` construction
    in `app.py`, rather than being shadowed by a hardcoded default."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)
    assert not at.exception, at.exception
    n_default = _particle_count(at)
    assert n_default > 0

    at.slider(key="min_solidity").set_value(0.999)
    at.run(timeout=60)

    assert not at.exception, at.exception
    n_strict = _particle_count(at)
    assert n_strict < n_default


def test_advanced_peak_min_distance_frac_slider_actually_changes_the_result():
    """Same wiring check for `peak_min_distance_frac`: a markedly lower vs.
    higher watershed peak-distance fraction should split the same demo
    image's touching particles differently and so change the particle
    count, proving this previously UI-inaccessible knob now reaches
    `segment()`."""
    at_low = AppTest.from_file(str(APP_PATH))
    at_low.run(timeout=60)
    at_low.slider(key="peak_min_distance_frac").set_value(0.30)
    at_low.run(timeout=60)
    assert not at_low.exception, at_low.exception
    n_low = _particle_count(at_low)

    at_high = AppTest.from_file(str(APP_PATH))
    at_high.run(timeout=60)
    at_high.slider(key="peak_min_distance_frac").set_value(0.95)
    at_high.run(timeout=60)
    assert not at_high.exception, at_high.exception
    n_high = _particle_count(at_high)

    assert n_low != n_high


def test_advanced_section_exposes_a_splitter_choice_defaulting_to_watershed():
    """BACKLOG.md: before this, `app.py`'s "Advanced" expander had no way to
    pick `nanometrix.contact_splitters.erosion_split` over the default
    watershed splitter -- `cli.py`'s `--splitter` flag and
    `profile_pipeline.py`'s `--splitter`/`--compare-splitters` could already
    reach it, but Streamlit UI users could not. This checks the "Advanced"
    expander exposes a "watershed"/"erosion" choice, defaulting to
    "watershed" so existing behaviour is unchanged for anyone who never
    touches it."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)

    assert not at.exception, at.exception
    advanced = next(e for e in at.expander if e.label == "Advanced")

    selectboxes_by_key = {s.key: s for s in advanced.selectbox}
    assert "splitter" in selectboxes_by_key
    splitter = selectboxes_by_key["splitter"]
    assert splitter.options == ["watershed", "erosion"]
    assert splitter.value == "watershed"
    assert splitter.help, "splitter has no help text"


def test_erosion_radius_slider_only_appears_once_erosion_is_selected():
    """`SegmentationParams.erosion_radius_frac` is the erosion splitter's
    one knob and has no meaning for watershed, so its slider should stay
    hidden until "erosion" is actually picked -- not clutter the Advanced
    expander for the common case, matching how `manual_nm_px`'s number
    input above is already conditional on `auto_cal`."""
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=60)
    advanced = next(e for e in at.expander if e.label == "Advanced")
    assert "erosion_radius_frac" not in {s.key for s in advanced.slider}

    at.selectbox(key="splitter").set_value("erosion")
    at.run(timeout=60)
    assert not at.exception, at.exception

    advanced = next(e for e in at.expander if e.label == "Advanced")
    sliders_by_key = {s.key: s for s in advanced.slider}
    assert "erosion_radius_frac" in sliders_by_key
    radius_slider = sliders_by_key["erosion_radius_frac"]
    assert radius_slider.value == SegmentationParams.erosion_radius_frac
    assert radius_slider.help, "erosion_radius_frac has no help text"


def test_splitter_choice_actually_changes_the_result():
    """Not just decorative: proves the selectbox's value really reaches
    `analyze()` through `SegmentationParams(split_fn=...)` in `app.py`,
    the same way test_advanced_min_solidity_slider_actually_changes_the_result
    proves that slider's wiring. Uses the same dense bundled sample and the
    same expected particle counts (75 vs. 73) that
    tests/test_cli_splitter.py's
    test_splitter_erosion_changes_real_particle_count_on_dense_sample
    already pins for cli.py's --splitter flag against the identical
    analyze() pipeline -- confirming the web app's split_fn reaches
    segment() the same way the CLI's does, not a coincidentally similar
    but separate code path."""
    at_watershed = AppTest.from_file(str(APP_PATH))
    at_watershed.run(timeout=60)
    at_watershed.file_uploader[0].set_value(
        (DENSE_SAMPLE.name, DENSE_SAMPLE.read_bytes(), "image/png")
    )
    at_watershed.run(timeout=120)
    assert not at_watershed.exception, at_watershed.exception
    n_watershed = _particle_count(at_watershed)

    at_erosion = AppTest.from_file(str(APP_PATH))
    at_erosion.run(timeout=60)
    at_erosion.file_uploader[0].set_value(
        (DENSE_SAMPLE.name, DENSE_SAMPLE.read_bytes(), "image/png")
    )
    at_erosion.run(timeout=60)
    at_erosion.selectbox(key="splitter").set_value("erosion")
    at_erosion.run(timeout=120)
    assert not at_erosion.exception, at_erosion.exception
    n_erosion = _particle_count(at_erosion)

    assert n_watershed == 75
    assert n_erosion == 73
    assert n_watershed != n_erosion


def _uncheck_separate_touching_particles(at: AppTest) -> None:
    checkbox = next(
        cb for cb in at.checkbox if cb.label == "Separate touching particles"
    )
    checkbox.set_value(False)


def test_splitter_ignored_when_separate_touching_particles_is_off():
    """Mirrors tests/test_cli_splitter.py's
    test_splitter_ignored_when_no_split_is_given: segment() never consults
    split_fn unless split_touching is True (see segmentation.py), so
    picking "erosion" while "Separate touching particles" is unchecked
    should behave exactly like leaving the splitter at "watershed" with
    splitting off."""
    at_plain = AppTest.from_file(str(APP_PATH))
    at_plain.run(timeout=60)
    at_plain.file_uploader[0].set_value(
        (DENSE_SAMPLE.name, DENSE_SAMPLE.read_bytes(), "image/png")
    )
    at_plain.run(timeout=60)
    _uncheck_separate_touching_particles(at_plain)
    at_plain.run(timeout=120)

    at_with_erosion = AppTest.from_file(str(APP_PATH))
    at_with_erosion.run(timeout=60)
    at_with_erosion.file_uploader[0].set_value(
        (DENSE_SAMPLE.name, DENSE_SAMPLE.read_bytes(), "image/png")
    )
    at_with_erosion.run(timeout=60)
    _uncheck_separate_touching_particles(at_with_erosion)
    at_with_erosion.selectbox(key="splitter").set_value("erosion")
    at_with_erosion.run(timeout=120)

    assert not at_plain.exception, at_plain.exception
    assert not at_with_erosion.exception, at_with_erosion.exception
    assert _particle_count(at_plain) == _particle_count(at_with_erosion)

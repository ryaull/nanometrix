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

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_IMAGES = sorted(SAMPLES_DIR.glob("*.png"))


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

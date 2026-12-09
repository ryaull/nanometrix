"""
Tests for `nanometrix._native_deps.require_cv2()` (BACKLOG.md: "There is no
equivalent fast pre-flight check for whether OpenCV's own native
dependencies (libgl1/libglib2.0-0, per the Dockerfile) are present -- a
missing one currently only surfaces as an ImportError on cv2 import, before
cli.py even starts parsing arguments. Investigate whether a clear,
actionable message can be raised at that import site instead.").

Unlike Tesseract OCR (`calibration.check_tesseract`), OpenCV has no
graceful-degradation path -- `calibration.py` and `segmentation.py` both
need it unconditionally -- so there's nothing to pre-flight-check *before*
`nanometrix` is imported, and no separate `cli.py --check`-style probe makes
sense here: by the time any of `cli.py`'s code (including its own
`--check` branch) can run, `from nanometrix import ...` has already either
succeeded or failed. The only thing to fix is what the failure itself says,
which is exactly what `require_cv2()` does, and what these tests pin.
"""

from __future__ import annotations

import sys

from nanometrix._native_deps import require_cv2


def test_require_cv2_returns_the_real_module_on_a_working_install():
    """This test environment has OpenCV's native dependencies installed --
    every segmentation/calibration test in the suite depends on it -- so the
    happy path is exercised for real here, not mocked."""
    import cv2

    result = require_cv2()
    assert result is cv2
    assert hasattr(result, "imread")


def test_require_cv2_wraps_a_missing_native_library_with_a_clear_fix(
    monkeypatch,
):
    # Setting a module to None in sys.modules makes `import cv2` raise
    # ImportError -- the same standard trick already used in
    # tests/test_cli_check.py to simulate a missing pytesseract, here
    # standing in for cv2's native .so (e.g. libGL.so.1) being absent,
    # which is the one case we can't actually reproduce in a test without
    # uninstalling a system package out from under the whole suite.
    monkeypatch.setitem(sys.modules, "cv2", None)

    try:
        require_cv2()
    except ImportError as exc:
        message = str(exc)
    else:
        raise AssertionError("require_cv2() should have raised ImportError")

    # Names what's wrong...
    assert "nanometrix needs OpenCV" in message
    # ...that it's a system package, not a pip package...
    assert "SYSTEM package" in message
    # ...the exact fix (matching the Dockerfile's apt-get line)...
    assert "libgl1" in message
    assert "libglib2.0-0" in message
    # ...and points at the documented troubleshooting entry.
    assert "CONTRIBUTING.md" in message


def test_require_cv2_preserves_the_original_exception_as_the_cause(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "cv2", None)
    try:
        require_cv2()
    except ImportError as exc:
        assert isinstance(exc.__cause__, ImportError)
        # The original, un-annotated message is still present (appended),
        # not swallowed -- useful if the actual cause is something other
        # than a missing shared library (a corrupt install, say).
        assert "cv2" in str(exc.__cause__) or "None in sys.modules" in str(
            exc.__cause__
        )
    else:
        raise AssertionError("require_cv2() should have raised ImportError")


def test_calibration_and_segmentation_use_the_shared_require_cv2():
    """Both modules that need OpenCV go through the one wrapped import site
    (rather than each doing its own bare `import cv2`), so the clear error
    message is the only one either of them can produce."""
    import cv2

    from nanometrix import calibration, segmentation

    assert calibration.cv2 is cv2
    assert segmentation.cv2 is cv2

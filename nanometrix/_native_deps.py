"""
A single place to wrap `import cv2` with a clear, actionable error message.

The problem
-----------
`opencv-python`'s wheel bundles its own compiled extension module, but that
extension dynamically links against system shared libraries the wheel does
*not* bundle -- most commonly `libGL.so.1` and `libgobject` (pulled in by
X11/GTK support compiled into the wheel even for headless use; see the
Dockerfile, which installs `libgl1`/`libglib2.0-0` for exactly this reason).
On a machine missing those system packages, a bare `import cv2` raises an
`ImportError` naming the missing `.so` file -- accurate, but cryptic unless
you already know OpenCV's native-dependency story, and because
`calibration.py` and `segmentation.py` both `import cv2` at module scope,
the failure happens the moment `cli.py` or `app.py` imports `nanometrix` at
all, as a raw multi-line traceback before `cli.py`'s argparse (or Streamlit)
even starts.

Why this isn't a `check_tesseract()`-style pre-flight check
-------------------------------------------------------------
Tesseract OCR (`calibration.check_tesseract`) is optional: every call site
that touches it already degrades gracefully when it is missing, so a
pre-flight probe can run *before* anything depends on it and `cli.py
--check` can report on it without needing OpenCV itself to be up yet.
OpenCV has no such fallback -- `segmentation.py` and `calibration.py` both
need it unconditionally -- so there is no reduced-functionality path to
pre-flight-check into, and the import has already happened (successfully or
not) before `cli.py` can even parse `--check` off the command line. The one
available improvement is this module: make the import failure itself name
the problem and the fix, instead of a bare `ImportError`.
"""

from __future__ import annotations

from types import ModuleType

_FIX = (
    "this is almost always a missing SYSTEM package, not a missing pip "
    "package: opencv-python needs libGL.so.1 and glib at import time, even "
    "for headless use with no display. On Debian/Ubuntu: "
    "'apt-get install -y libgl1 libglib2.0-0' (the exact two packages the "
    "bundled Dockerfile installs for this reason -- or use that image "
    "directly). See CONTRIBUTING.md's 'Common setup problems' section."
)


def require_cv2() -> ModuleType:
    """Import and return the `cv2` module, or raise a clear `ImportError`.

    Every other failure mode of `import cv2` (a corrupt install, a wrong
    architecture wheel, ...) also raises `ImportError` and is reported the
    same way: this isn't trying to distinguish the missing-shared-library
    case from others, just to make whatever `ImportError` cv2 raises land
    with an explanation and a fix attached, since the bare message alone
    (e.g. "libGL.so.1: cannot open shared object file") doesn't say what
    package is missing or that it's a system package at all.

    >>> cv2 = require_cv2()
    >>> hasattr(cv2, "imread")
    True
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            f"nanometrix needs OpenCV (cv2), but it failed to import: "
            f"{exc}\n{_FIX}"
        ) from exc
    return cv2

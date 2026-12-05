"""
Tests for `nanometrix.calibration.check_tesseract()` and `cli.py --check`
(BACKLOG.md: "Add a --list-formats / --help-adjacent note (or a short
cli.py --check subcommand) that reports whether Tesseract is actually
importable/runnable before a real run, so a missing-OCR environment fails
fast with the CONTRIBUTING.md fix instead of only surfacing as 'scale bar
found but label unreadable' on every image.").

`_ocr_votes()` swallows a missing/broken OCR engine silently (a bare
`except Exception: return votes` around `import pytesseract`, see its
docstring) so the pipeline can still fall back to pixel-only output with a
warning instead of crashing. The cost of that silence is that a missing or
broken Tesseract install is otherwise invisible until a real run, where it
looks exactly like a genuinely hard-to-read label -- every image's scale bar
comes back `note="scale bar found but label unreadable"` either way, with no
way to tell "OCR is broken here" from "this one label is just hard to read".

`check_tesseract()` probes the same two steps eagerly -- `import
pytesseract`, then actually invoking the Tesseract binary via
`pytesseract.get_tesseract_version()` -- so the two distinct failure modes
(missing Python binding vs. missing/broken engine) are each reported with
their own fix, in one command, before a real batch run.
"""

from __future__ import annotations

import sys

import pytest

from cli import main as cli_main
from nanometrix.calibration import TesseractCheck, check_tesseract


# --------------------------------------------------------------------------
# check_tesseract(): the three outcomes
# --------------------------------------------------------------------------

def test_check_tesseract_ok_on_a_working_install():
    """This test environment has Tesseract installed -- every other OCR
    test in the suite depends on it -- so the happy path is exercised for
    real here, not mocked."""
    result = check_tesseract()
    assert isinstance(result, TesseractCheck)
    assert result.ok is True
    assert "Tesseract" in result.detail
    assert result.fix is None


def test_check_tesseract_reports_missing_pytesseract(monkeypatch):
    # Setting a module to None in sys.modules makes `import pytesseract`
    # raise ImportError -- the standard way to simulate an uninstalled
    # optional dependency without actually uninstalling anything.
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    result = check_tesseract()
    assert result.ok is False
    assert "not importable" in result.detail
    assert result.fix is not None
    assert "pip install pytesseract" in result.fix


def test_check_tesseract_reports_broken_binary(monkeypatch):
    import pytesseract
    monkeypatch.setattr(
        pytesseract.pytesseract, "tesseract_cmd", "/nonexistent/tesseract",
    )
    result = check_tesseract()
    assert result.ok is False
    assert "could not be run" in result.detail
    assert result.fix is not None
    assert "CONTRIBUTING.md" in result.fix


# --------------------------------------------------------------------------
# cli.py --check
# --------------------------------------------------------------------------

def test_cli_check_exits_zero_and_prints_status_on_a_working_install(capsys):
    exit_code = cli_main(["--check"])
    assert exit_code == 0
    assert "Tesseract" in capsys.readouterr().out


def test_cli_check_exits_nonzero_and_prints_fix_on_a_broken_binary(
    monkeypatch, capsys,
):
    import pytesseract
    monkeypatch.setattr(
        pytesseract.pytesseract, "tesseract_cmd", "/nonexistent/tesseract",
    )
    exit_code = cli_main(["--check"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "could not be run" in captured.out
    assert "fix:" in captured.err
    assert "CONTRIBUTING.md" in captured.err


def test_cli_check_short_circuits_before_the_path_requirement():
    """--check alone (no image/folder, no --demo) must not hit the
    "give an image or folder, or use --demo" usage error below it."""
    exit_code = cli_main(["--check"])
    assert exit_code in (0, 1)


def test_bare_invocation_without_check_is_a_usage_error():
    """Contrast case: confirms the path/--demo requirement really is
    enforced when --check is absent, so the test above is actually pinning
    a bypass and not a requirement that was never there."""
    with pytest.raises(SystemExit):
        cli_main([])


def test_cli_check_combined_with_other_flags_still_short_circuits():
    # --check should report and exit even when other analysis flags are
    # also given, rather than going on to use them.
    exit_code = cli_main(["--check", "--confidence-threshold", "0.5"])
    assert exit_code == 0

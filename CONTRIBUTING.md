# Contributing to NanoMetrix

Setup, test, and troubleshooting notes for working on the codebase. This is
the condensed, task-oriented version of the "Install and run" and
"Engineering notes" sections of the [README](README.md).

## 1. Set up a virtual environment

Use a venv so NanoMetrix's pinned dependencies don't collide with anything
else on your system.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

`.venv/` is already in `.gitignore`, so it's safe to create it inside the
repo.

## 2. Install Python dependencies

```bash
pip install -r requirements.txt        # runtime deps
pip install -r requirements-dev.txt     # + pytest, for running the test suite
```

`requirements-dev.txt` pulls in `requirements.txt` itself (`-r
requirements.txt`), so installing only the dev file is also sufficient during
development.

## 3. Install Tesseract OCR

NanoMetrix reads the scale bar burnt into each micrograph with
[`pytesseract`](https://github.com/madmaze/pytesseract), which is a thin
wrapper around the **Tesseract** binary — `pip install` alone does not
install the engine itself, only the Python bindings.

**Debian / Ubuntu**
```bash
sudo apt install tesseract-ocr
```

**macOS** (Homebrew)
```bash
brew install tesseract
```

**Windows**
1. Install the binary from the [UB-Mannheim Tesseract build](
   https://github.com/UB-Mannheim/tesseract/wiki) (the standard Windows
   installer; it is not on PyPI).
2. Make sure the install directory (e.g.
   `C:\Program Files\Tesseract-OCR`) is on your `PATH`, **or** point
   `pytesseract` at the binary explicitly before calling into NanoMetrix:
   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

Verify the install with:
```bash
tesseract --version
```

or, from inside NanoMetrix itself, which also checks that `pytesseract` (the
Python binding, installed in step 2) can actually reach that binary — not
just that each half exists on its own:
```bash
python cli.py --check
```

**Tesseract is optional, not required, to run NanoMetrix.** If it isn't
installed, `nanometrix/calibration.py`'s OCR step catches the import/launch
failure, returns no votes, and the pipeline falls back to reporting sizes in
pixels with a warning instead of crashing. Install it when you need
nanometre output (which is most real usage). It's also needed to run the
full test suite — see step 4. A missing or broken install is otherwise easy
to miss until a real run, since it looks identical to a genuinely
hard-to-read scale bar (both come back "scale bar found but label
unreadable") — run `python cli.py --check` first if every image in a batch
is reporting that.

**Alternative: skip this step with Docker.** `docker build -t nanometrix .`
bundles Tesseract (and `libgl1`/`libglib2.0-0`, which `opencv-python` needs)
alongside the Python dependencies, so `docker run --rm nanometrix ...` works
with nothing installed on the host beyond Docker itself. See "Docker image"
under Engineering notes in the README.

## 4. Run the test suite

```bash
pytest
```

Most of the suite does not need Tesseract: `test_calibration.py` checks
`parse_label()` against hand-written OCR-style strings (`"100 nm"`,
`"100nm"`, `"1 um"`, `"500 Å"`, common misreads like a glyph `'O'` for
`'0'`) rather than running OCR itself. **`test_pipeline_smoke.py` is the
exception** — it runs `analyze()` on the bundled `samples/*.png` images
without an explicit nm/px override and asserts that scale-bar calibration
actually succeeds, so it exercises real OCR end-to-end and needs a working
Tesseract install to pass (verified: without `tesseract` on `PATH`, 5 of its
8 cases fail with "scale bar found but label unreadable"). If `pytest`
fails only in `test_pipeline_smoke.py` with that message, the fix is step 3
above, not a code change.

## 5. Optional: type checking

`metrics.py` and `viz.py` are fully type-hinted and are expected to pass
cleanly:

```bash
pip install mypy
mypy --ignore-missing-imports --follow-imports=silent nanometrix/metrics.py nanometrix/viz.py
```

Running `mypy` over the rest of `nanometrix/` currently surfaces five
pre-existing errors confined to `synth.py` (synthetic-micrograph generation
used for testing/validation, not the measurement path) — tracked as a
BACKLOG.md item, not something a new change needs to fix incidentally.

## 6. Quick sanity check

Before sending a change, confirm the demo pipeline still runs end-to-end:

```bash
python cli.py --demo
```

This generates a synthetic micrograph, analyses it, and writes a report —
useful smoke-test coverage for anything touching `segmentation.py`,
`metrics.py`, or `pipeline.py` beyond what the unit tests exercise.

## 7. Scoring against a real annotated dataset

`validate.py` only ever grades the pipeline against synthetic ground truth
(see its own docstring for why). `score_external.py` is the separate harness
for a real, externally supplied, human-annotated dataset — see the README's
"Real-micrograph scoring harness" section under Validation for the candidate
datasets found, which one is recommended, and the exact input format it
expects (one ground-truth instance-label image per micrograph: background
0, each particle a distinct positive integer, matching
`AnalysisResult.labels`'s own representation).

```bash
python score_external.py --self-test                     # sanity-checks the scoring code itself
python score_external.py --images-dir DIR --labels-dir DIR --summary scores.csv

# dataset ships COCO instance-segmentation JSON instead of label images
# (e.g. the recommended PSDI gold-nanoparticle set) -- converts first:
python score_external.py --images-dir DIR --coco-json annotations.json \
    --labels-dir converted_labels --summary scores.csv
```

Getting the actual images and ground truth onto disk is a manual step in
most development environments: these datasets are hosted on research-data
repositories (Dryad, Zenodo, PSDI/STFC), not GitHub or a package registry, so
some sandboxed CI/agent environments with restricted outbound network access
cannot download them directly (this was confirmed directly, not assumed, in
the environment this harness was built in — see BACKLOG.md). `--coco-json`
(see `coco_to_label_image()` in `score_external.py`) handles a COCO
instance-segmentation JSON's polygon or uncompressed-RLE segmentations
directly — no one-off adapter script needed for that case. Compressed RLE
(`counts` as a string) decodes too, automatically, if `pycocotools` is
installed (`pip install pycocotools`; it's an optional dependency, not in
`requirements.txt`, imported lazily only inside the function that needs
it) — without it, the same clear `NotImplementedError` as before names the
package and the two encodings that work without it. A dataset shipping one
binary mask file per particle, or some other bespoke format, still needs a
small adapter script that converts it into a label image before pointing
`--labels-dir` at it directly.

The per-image table (and `--summary` CSV) also breaks unmatched detections
down into splits, merges, and plain misses/spurious detections instead of
one undifferentiated false-positive/false-negative count — see the
README's "Real-micrograph scoring harness" section and
`classify_unmatched()`'s docstring in `score_external.py`.
`--merge-split-coverage` (default 0.5) controls how much of a particle's
area its unmatched partners must jointly cover to count as a split/merge.

## Common setup problems

- **`ImportError: nanometrix needs OpenCV (cv2), but it failed to import: ...
  libGL.so.1: cannot open shared object file`** (or `libgobject`,
  `libglib`) — `opencv-python` is installed (`pip` succeeded), but the
  system shared libraries it dynamically links against at import time
  aren't, even though NanoMetrix never opens a display. This is a *system*
  package, not a pip package:
  ```bash
  sudo apt install libgl1 libglib2.0-0   # Debian/Ubuntu -- see the Dockerfile
  ```
  or use the bundled Docker image, which already installs both (see "Docker
  image" under Engineering notes in the README). Unlike Tesseract below,
  OpenCV has no fallback mode — nothing in NanoMetrix runs without it — so
  this fails immediately on `import nanometrix`, before `cli.py` parses any
  arguments (including `--check`); see the README's "OpenCV import check"
  section for exactly what message you'll see and why.
- **`pytesseract.pytesseract.TesseractNotFoundError`** — the Tesseract
  *binary* isn't installed or isn't on `PATH`; see step 3. This is the
  single most common first-run error.
- **OCR reads a plausible but wrong value (e.g. "100 nm" as "200 nm") and
  everything downstream is silently off by that factor** — this is exactly
  why `calibration.py` takes a majority vote across several independent
  preprocessings rather than trusting one OCR pass (see the README's
  Engineering notes). If you hit a case the voting still gets wrong, add it
  as a regression case in `tests/test_calibration.py` rather than patching
  around it ad hoc.
- **A scale bar is detected but its label won't read, or isn't even found**
  (`calibration.note` says "scale bar found but label unreadable" or "no
  scale bar found", `nm_per_px` comes back `None`) — by far the most common
  cause in practice is the label text sitting too close to, or touching, the
  bar graphic itself; several instruments' default annotation layouts do
  this. Measured directly against `calibrate()` (see the README's "Scale-bar
  OCR troubleshooting" section and `tests/test_calibration_label_overlap.py`
  for the exact numbers): a close-but-separate label still gets the bar
  located but Tesseract can't parse the crop ("label unreadable"); a label
  that actually touches the bar merges with it in connected-components
  analysis, so the bar geometry itself is never found ("no scale bar
  found") — in the second case the failure is in the bar detector, not
  Tesseract. Either way, nanometrix cannot recover the true scale
  automatically. Read the value off the label by eye (or the instrument's
  own metadata, if it records one) and supply it directly:
  ```bash
  python cli.py micrograph.png --nm-per-px 0.37
  ```
  The bar is still located and masked out of particle analysis when the
  value is supplied manually, so a tight label doesn't also corrupt
  segmentation.
- **`ModuleNotFoundError` for `cv2`, `skimage`, etc.** — you're running
  outside the venv, or skipped step 2.
- **`test_pipeline_smoke.py` fails with "scale bar found but label
  unreadable" but everything else passes** — Tesseract isn't installed or
  isn't on `PATH`; see step 3. `test_calibration.py`'s unit tests don't
  touch real OCR and will still pass in that state, which is a useful way
  to tell a missing-Tesseract failure apart from an actual calibration
  regression.

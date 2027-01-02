# NanoMetrix Backlog

Small, real, incremental improvements. Each entry should be implemented as an
actual working change (code, tests, or docs) before being checked off — no
placeholder or no-op commits.

- [x] Add a `tests/` directory with pytest unit tests for `metrics.py`
      (equivalent circular diameter, circularity, aspect ratio, solidity
      formulas) using small synthetic contours with known values.
- [x] Add pytest unit tests for `calibration.py`'s `parse_label()` function
      covering common OCR string formats ("100 nm", "100nm", "1 um", "500 Å").
- [x] Add a `requirements-dev.txt` and a `tests/test_pipeline_smoke.py` that
      runs the full pipeline end-to-end on one of the bundled `samples/*.png`
      images and asserts it returns a non-empty particle table.
- [x] Add type hints to the public functions in `metrics.py` and `viz.py`
      that are missing them, and run `mypy` (document any issues found).
      Found and fixed a real narrowing bug in `measure_particles()`; see the
      "Static typing" subsection under Engineering notes in the README.
      - mypy also found 5 pre-existing errors in `synth.py` (out of scope for
        this item); see new backlog item below.
- [x] Add a `CONTRIBUTING.md` with setup instructions (venv, requirements,
      Tesseract OCR install per-OS) distilled from the README's troubleshooting
      notes. Also documents a real gotcha found while writing it:
      `test_pipeline_smoke.py` actually exercises real OCR (unlike
      `test_calibration.py`) and fails without Tesseract installed --
      verified by removing the binary and re-running the suite.
- [x] Add input validation + a clear error message in `pipeline.analyze()`
      for unreadable/corrupt image files, with a regression test.
      `analyze()` takes a decoded array, not a path, so it now validates the
      array itself (type/shape/dtype/finite-ness) with a `ValueError` naming
      the problem, instead of an opaque OpenCV/NumPy failure several calls
      deep. Also fixed the matching file-level bug this surfaced: `cli.py`
      and `app.py` each had their own image loader that let a truncated or
      unidentifiable file's PIL exception escape as a raw traceback;
      extracted both into `nanometrix/io.load_grayscale()`, which raises a
      clear `ValueError` instead, and the CLI now skips a bad file in a
      batch rather than aborting the run. See the new "Input validation"
      subsection under Engineering notes in the README.
- [x] Add a `--output-format` flag to `cli.py` supporting `csv` and `json`
      export of the per-particle table (currently CSV-only).
      Added `--output-format {csv,json}`, plus `--output` as a clearer alias
      for the existing `--csv` flag (kept working unchanged for backward
      compatibility). Format is inferred from the path's extension when
      `--output-format` is omitted, defaulting to CSV when neither says
      otherwise. JSON is written as `to_json(orient="records", indent=2)`.
      See the new "Output format" subsection under Engineering notes in the
      README, and `tests/test_cli_output_format.py`.
- [x] Add a GitHub Actions workflow (`.github/workflows/tests.yml`) that
      installs dependencies and runs the pytest suite on push/PR.
      Runs on `ubuntu-latest` across a Python 3.11/3.12 matrix, installs the
      `tesseract-ocr` apt package (the suite's `test_pipeline_smoke.py`
      exercises real OCR, per `CONTRIBUTING.md` step 3), installs
      `requirements-dev.txt`, and runs `pytest -v` on push and PR to `main`.
      Verified locally first: full suite (79 tests) passes against this
      environment's installed dependencies before adding the workflow.
- [x] Add a second, independent half-max-vs-Otsu comparison at a different
      packing density (20%) to `validate.py` and record the result in the
      README's validation table, to check the Section 5.5 conclusion holds
      outside the originally tested density.
      Generalized `exp_refinement()` to take `n_particles`/`seed_base`
      parameters (default unchanged, still the original ~39% coverage run)
      and added `exp_refinement_density20()`, which picks `n_particles=34`
      for all four modality/size configs -- chosen by directly measuring
      `SynthConfig(...).coverage` for each config (mean 20.0-21.0% across 5
      seeds), not by reusing `exp_density`'s n_particles-to-coverage mapping,
      which uses different particle sizes and so isn't comparable. Full
      `validate.py` run (new coverage ~20%): Otsu 1.17% size error / 0.925
      circularity vs half-max 1.77% / 0.883 -- same ranking as the original
      ~39% run, so Section 5.5's conclusion holds at this lower density too.
      See the new README table under "Boundary criterion".
- [x] Add a `--batch` mode to `cli.py` that processes every image in a
      directory and writes one combined summary CSV.
      Processing every image in a directory already worked (`cli.py
      samples/ --output all.csv` has done that since `--output-format` was
      added), so there was no gap there; what that produces is one row per
      *particle*, not a summary. Added `--summary PATH` instead of a
      same-named `--batch` flag, since the real gap was the summary output,
      not the directory handling: it writes one row per *image* (particle
      count, calibration, D10/D50/D90/mean/median/span/PDI/SSA/..., mean
      circularity/aspect ratio/solidity, warning count) to a CSV, built from
      the same `AnalysisResult` each image already produces. A corrupt image
      in the batch gets its own row (`n_particles=0` plus the error message)
      instead of silently disappearing, which the per-particle `--output`
      table already does for a skipped file. See the new "Batch summary"
      subsection under Engineering notes in the README, and
      `tests/test_cli_batch_summary.py`.
- [x] Add docstring examples (doctest-style) to the three or four most-used
      functions in `metrics.py` and `calibration.py`.
      Added runnable examples to `measure_particles`, `specific_surface_area`
      and `summarize_sizes` (metrics.py) and `parse_label` (calibration.py)
      -- the module's most-referenced public functions, picked by grepping
      call sites across `pipeline.py`/`cli.py`/tests, and ones with
      deterministic output with no image/Tesseract/GPU dependency.
      `calibrate()` was left out: it needs a real scale-bar image and a live
      OCR read, which isn't guaranteed reproducible across Tesseract
      versions. Wired into the test suite via `tests/test_doctests.py`
      (`doctest.testmod()` on just these two modules, not a blanket
      `--doctest-modules`) so a stale example fails CI instead of silently
      rotting. See the new "Doctest examples" subsection under Engineering
      notes in the README.
- [x] Review and tighten `segmentation.py`'s watershed parameters against the
      packing-density sweep data already in `outputs/validation_results.csv`;
      document any tuning in the README.
      Swept `peak_min_distance_frac` (0.55 default through 0.80) against the
      two degraded packing-density points (130/160 particles, ~68%/71%
      coverage) and found the old default was over-splitting: markers too
      close together cut the watershed boundary through a particle's own
      interior rather than its true neighbour contact, undersizing survivors
      and pulling the population D50 down. Raised the default to 0.70 --
      the point past which precision/D50-error gains slow sharply while
      recall is still within a few points of the old default. Verified no
      regression on the baseline, electron-dose, spatial-resolution and
      boundary-criterion (Otsu vs half-max, both coverages) experiments
      first; re-ran the full `validate.py` suite and refreshed
      `outputs/validation_results.csv`/`validation.png` to match. See the
      new "Watershed peak-distance tuning" subsection under Engineering
      notes in the README.
- [x] Add a minimal `Dockerfile` that bundles Tesseract OCR and the Python
      dependencies, so the CLI runs without manual OCR installation.
      `python:3.11-slim` base + `tesseract-ocr`, `libgl1`, `libglib2.0-0`
      (the two `opencv-python` needs at import time that the slim base
      lacks) + `requirements.txt`; `ENTRYPOINT`/`CMD` default to `--demo`,
      overridable with any `cli.py` arguments. This sandbox's network
      policy blocks Docker Hub, so `docker build` itself couldn't be run or
      verified here -- verified instead that the three system packages are
      already installed on this machine (confirming the apt names resolve)
      and that `--demo`, a real sample image, and the full pytest suite (86
      tests) all pass in a fresh venv built from exactly `requirements.txt`.
      See the new "Docker image" subsection under Engineering notes in the
      README.
      - Still needs: someone with Docker Hub access to run one real
        `docker build` + `docker run` and confirm the image itself builds
        and starts correctly end-to-end.
- [x] Add a `--confidence-threshold` CLI flag that warns (or exits non-zero)
      when scale-bar OCR confidence falls below a user-set bar.
      Added `--confidence-threshold 0-1`: for each image, if its scale bar
      was read by OCR (not `--nm-per-px`, not unreadable) and its confidence
      is below the given bar, the CLI prints a message naming the image, the
      confidence and the bar to stderr and the whole run exits 1 -- same
      "report it, keep analysing the rest, fail at the end" pattern already
      used for a corrupt file in a batch. This is separate from (and sits on
      top of) `analyze()`'s own fixed warning at 0.45, which still fires
      regardless of this flag; `--confidence-threshold` is for a caller (CI,
      a batch job) that wants a *scriptable* failure at a bar *they* choose.
      Verified end-to-end against a real bundled sample
      (`samples/sem_dense_40nm.png`), whose scale bar genuinely reads with
      split OCR votes (confidence 0.56, deterministic across runs) rather
      than a mocked-up value. See the new "Confidence threshold" subsection
      under Engineering notes in the README, and
      `tests/test_cli_confidence_threshold.py`.
- [x] Fix the 5 pre-existing `mypy` errors in `synth.py` (an `Optional`
      default on a non-optional dataclass field, two assignment-type
      mismatches, and a tuple passed where `cv2.GaussianBlur` wants a
      kernel-size sequence), found while type-checking `metrics.py`/`viz.py`.
      Retyped `SynthResult.labels` as `np.ndarray | None` (it already defaults
      to `None` and is checked with `is None`); gave `_place_particles()`'s
      index array its own name (`kept_idx`) instead of reassigning the
      `list[int]` variable `kept`; renamed `generate()`'s Gaussian-blur
      kernel-size variable from `k` to `ksize` (it was shadowing the
      `for k, v in overrides.items()` loop variable a hundred lines earlier,
      which pinned `k`'s type to `str`) -- this alone fixed two of the five
      reported errors; and added an explicit bare `np.ndarray` annotation to
      `field_`'s first assignment, which had pinned mypy to an overly narrow
      shape/dtype-parametrised alias that `cv2.GaussianBlur`'s return type
      then violated. `mypy --ignore-missing-imports --follow-imports=silent
      nanometrix/` now reports zero issues; full pytest suite (99 tests)
      still passes, and a manual `generate()` call confirms unchanged
      runtime output. See the updated "Static typing" section in the README.
- [x] Add a `--workers N` flag to `cli.py`'s batch/directory mode to process
      images in parallel (e.g. `concurrent.futures.ProcessPoolExecutor`),
      since each image's analysis is currently independent and single-image
      runtime is dominated by OCR + watershed on larger directories.
      Added `--workers N` (default 1, sequential): a folder/multi-file run
      submits each image to `analyse_one()` -- unchanged -- in its own
      worker process via `ProcessPoolExecutor`, resolving futures back in
      original file order so results match a sequential run exactly, not
      just in aggregate. A corrupt image still gets reported and given its
      own `--summary` row instead of crashing the pool. Verified against the
      real `samples/` folder: `--workers 1` and `--workers 4` produce
      byte-identical `--output`/`--summary` tables (`tests/test_cli_workers.py`,
      6 new tests, full suite now 105), and timed end-to-end at 11.1s vs
      7.9s locally on the 5 bundled samples. See the new "Parallel batch
      processing" subsection under Engineering notes in the README.
- [x] Add a round-trip test asserting `--output-format json` output,
      re-loaded with `pandas.read_json`, matches the CSV path's dtypes and
      values for the same run (currently only tested independently, not
      cross-checked against each other).
      Added `test_json_round_trip_matches_csv_dtypes_and_values`, which runs
      the same image through the CLI once to CSV and once to JSON and
      cross-checks the full table (columns, every column's dtype, every
      value) with `pd.testing.assert_frame_equal`. Along the way, found a
      real discrepancy: `pd.read_json(path)`'s default type inference
      silently downcasts an all-integral float column (`area_px`, a pixel
      count that is always a whole number) to `int64`, while
      `pd.read_csv(path)` on the same data keeps `float64` -- so the naive
      round-trip the backlog item describes does *not* actually match unless
      you pass `pd.read_json(path, dtype=False)`. Added a second test,
      `test_json_default_dtype_inference_diverges_from_csv_on_integral_columns`,
      that pins this discrepancy so a future pandas release changing the
      inference fails the suite instead of silently drifting, and documented
      the gotcha and the `dtype=False` fix in the README's "Output format"
      subsection.
- [x] Add a troubleshooting entry (README + CONTRIBUTING.md) for the most
      common real-world scale-bar OCR failure mode: a bar whose label text
      touches or overlaps the bar graphic itself, which Tesseract tends to
      misread. Include guidance on using `--nm-per-px` as a manual fallback.
      Measured directly against `calibrate()` with real Tesseract rather than
      assumed: shrinking the label-to-bar gap produces *two* distinct
      failures, not one -- a close-but-separate label is found geometrically
      but fails OCR ("scale bar found but label unreadable"), while a label
      that actually touches the bar merges with it in connected-components
      analysis and is never located at all ("no scale bar found"), so in
      that case the bar *geometry* detector gives up before Tesseract is
      even invoked. Documented both, with the exact gap thresholds measured,
      in a new "Scale-bar OCR troubleshooting" README subsection and a
      matching CONTRIBUTING.md entry, both pointing at `--nm-per-px` /
      `manual_nm_per_px` as the fallback. Pinned the finding as a regression
      test (not originally asked for, but matches how every other
      empirically-found gotcha in this backlog has been locked in):
      `tests/test_calibration_label_overlap.py` (8 new tests, full suite now
      115), which reproduces both failure messages -- and a clean read at a
      normal gap as a control -- against the project's own synthetic image
      generator.
- [x] Add a `--list-formats` / `--help`-adjacent note (or a short
      `cli.py --check` subcommand) that reports whether Tesseract is
      actually importable/runnable *before* a real run, so a missing-OCR
      environment fails fast with the CONTRIBUTING.md fix instead of only
      surfacing as "scale bar found but label unreadable" on every image.
      Added `cli.py --check` (shows in `--help`, needs no path/`--demo`) plus
      the underlying probe `nanometrix.calibration.check_tesseract()`, which
      tries `import pytesseract` and then `pytesseract.get_tesseract_version()`
      as two separate steps, since they fail independently (missing Python
      binding vs. missing/broken engine binary) and each needs a different
      fix. Exits 0 with the working version string, or 1 with which step
      failed and a one-line fix pointing at `CONTRIBUTING.md` step 3 or the
      bundled Docker image. Verified both outcomes for real: the working
      path against this machine's actual Tesseract install, and the broken
      path by pointing `pytesseract.pytesseract.tesseract_cmd` at a
      nonexistent binary (not by mocking the result). See the new
      "Environment check" subsection under Engineering notes in the README,
      the updated step 3 in `CONTRIBUTING.md`, and `tests/test_cli_check.py`.
- [x] `validate.py`'s synthetic sweeps never exercise occlusion: a real
      micrograph often has part of a particle cut off by the frame edge or
      hidden behind another particle. Add an occlusion/truncation scenario
      to `synth.py` + `validate.py` and report how much it biases size and
      shape statistics, so users with cropped-particle images know whether
      to trust the numbers.
      Frame-edge truncation turned out to already be fully handled: `synth.py`
      already renders clipped particles (`allow_clipped_edges`) and both the
      pipeline (`exclude_border`) and the ground truth (`clipped`) already
      drop them from every statistic, so there was nothing left to bias there
      and nothing to add. The real gap was the other half of the item --
      "hidden behind another particle" -- which the generator never modelled
      at all: particles could touch, but not meaningfully overlap. Added
      `occlusion_prob`/`occlusion_gap_frac`/`occlusion_gap_frac_max` to
      `SynthConfig`, which deliberately stacks a chosen fraction of particles
      on top of an existing one (a deep, forced overlap, not just a close
      placement), and a new `occluded_frac` ground-truth array on
      `SynthResult` giving each particle's actual hidden fraction, measured
      directly from the render (how much of its own in-frame disc area a
      later, nearer particle drew over), not inferred from the placement
      geometry. `occlusion_prob=0.0` is the default every existing scenario
      already uses, and short-circuits before touching `rng` at all, so every
      previously-pinned seeded image (and every number in
      `outputs/validation_results.csv`) is bit-for-bit unchanged -- verified
      directly by comparing `generate()`'s output image before and against
      this change, not just by re-reading the diff. New `exp_occlusion()` in
      `validate.py` runs 0/15/30/45% occlusion probability and scores every
      true, non-clipped particle by its actual `occluded_frac`, matched
      against what the pipeline detected. Full run (5 seeds,
      `outputs/occlusion_results.csv`): size error roughly quadruples the
      moment any real occlusion is present (1.8% at <1% hidden vs 7.7-12.6%
      once a neighbour hides 1%+), circularity drops from 0.95 to 0.79-0.87,
      recall drops 10-15 points, and bias flips from slightly negative at
      light occlusion to slightly positive at heavy occlusion. See the new
      "Occlusion" subsection under Validation in the README, and
      `tests/test_synth_occlusion.py` (8 new tests, full suite now 131).
- [x] `app.py` (the Streamlit UI) has no automated test coverage at all --
      every other entry point (`cli.py`, the library API) does. Add a
      smoke test (e.g. via `streamlit.testing.v1.AppTest`) that runs the app
      against a bundled sample image and asserts it renders without raising.
      Added `tests/test_app_smoke.py` using `streamlit.testing.v1.AppTest`
      (needed adding `streamlit` itself to this environment -- it wasn't
      installed). Covers the default synthetic-demo path (no upload needed,
      since the sidebar's demo checkbox defaults on) and, parametrized
      across every bundled `samples/*.png`, a real upload via
      `FileUploader.set_value()` with genuine file bytes -- exercising the
      real pipeline (actual scale-bar OCR, not a mock) and asserting
      calibration actually succeeded (a `D50 (nm)` metric present, not a
      silent pixel-unit fallback), not just that nothing raised. A third
      test uploads an undecodable file and checks the app's own
      `st.error(...)` + `st.stop()` fires (the same `load_grayscale`
      `ValueError` path already covered for `cli.py`/the library), rather
      than an uncaught traceback. 8 new tests, full suite now 139; verified
      locally (`pytest -v tests/test_app_smoke.py`, then the full suite).
      See the new "App smoke tests" subsection under Engineering notes in
      the README.
- [x] `nanometrix/viz.py`'s four figure-building functions (`overlay_figure`,
      `distribution_figure`, `shape_figure`, and whichever draws the report
      panel) have no direct tests -- only indirectly, via the app smoke
      tests and `test_pipeline_smoke.py`'s `report()` string check. Add
      tests that call each one directly on a small synthetic `AnalysisResult`
      and assert it returns a `matplotlib.figure.Figure` with the expected
      number of axes/artists, without raising on edge cases such as a
      single particle or an empty particle table.
      `viz.py` only defines three figure-building functions, not four: the
      "report panel" is `AnalysisResult.report()` / `metrics.format_report()`,
      which render a text report, not a `Figure` -- already covered by
      existing tests, so there was no fourth function to add here. Added
      `tests/test_viz.py`, calling `overlay_figure`, `distribution_figure`
      and `shape_figure` directly on small synthetic particle data (disks
      drawn into labelled arrays, as `tests/test_metrics.py` already does)
      and asserting axis/artist counts (contour lines, colorbar presence,
      histogram/fit/percentile lines, scatter point counts), including the
      single-particle, empty-table, mismatched-diameters and uncalibrated
      edge cases. 16 new tests, full suite now 155. See the new "Direct
      `viz.py` tests" subsection under Engineering notes in the README.
- [x] `cli.py --check`'s `TesseractCheck`/`check_tesseract()` probe (see the
      "Environment check" README section) is OCR-specific. There is no
      equivalent fast pre-flight check for whether OpenCV's own native
      dependencies (`libgl1`/`libglib2.0-0`, per the Dockerfile) are present
      -- a missing one currently only surfaces as an `ImportError` on `cv2`
      import, before `cli.py` even starts parsing arguments. Investigate
      whether a clear, actionable message can be raised at that import site
      instead.
      A `--check`-style pre-flight probe doesn't actually fit here: Tesseract
      is optional (every OCR call site already degrades gracefully without
      it), but OpenCV is a hard, unconditional dependency of both
      `calibration.py` and `segmentation.py`, so there's no
      reduced-functionality path to check ahead of, and `from nanometrix
      import ...` has already succeeded or failed before `cli.py`'s argparse
      -- `--check` included -- gets a chance to run at all. What *can* be
      fixed is the message: added `nanometrix/_native_deps.py`'s
      `require_cv2()`, the one place both modules now import `cv2` through
      (`cv2 = require_cv2()`, replacing a bare `import cv2` in each), which
      catches the `ImportError` and re-raises it naming the two actual
      Debian/Ubuntu packages (`libgl1`, `libglib2.0-0`, matching the
      Dockerfile), that it's a system package rather than a pip one, and a
      pointer to CONTRIBUTING.md -- instead of a bare `ImportError:
      libGL.so.1: cannot open shared object file` traceback. Verified with
      the same `sys.modules["x"] = None` trick already used in
      `test_cli_check.py` to simulate a missing `pytesseract` (this sandbox
      has both real system packages installed, so the failure can't be
      reproduced by actually removing them without breaking every other
      cv2-dependent test). See the new "OpenCV import check" subsection under
      Engineering notes in the README, the new "Common setup problems" entry
      in CONTRIBUTING.md, and `tests/test_native_deps.py` (5 new tests, full
      suite now 160).
- [x] `validate.py`'s experiments all use the classical watershed segmenter.
      Add a config knob (or a documented recipe) for swapping in an
      alternative boundary-detection step -- even a trivial one, like
      disabling the watershed split entirely (`split_touching=False`) run
      through the same validation harness -- so "Possible extensions"'s
      claim that the harness is model-agnostic has an actual worked example
      in the repo, not just a sentence in the README.
      The config knob already existed (`SegmentationParams.split_touching`,
      added with the watershed-tuning item) but no experiment or test ever
      exercised it as a *different segmenter*, so the "model-agnostic" claim
      had nothing backing it. Added `exp_boundary_detector()` to
      `validate.py`: it re-scores the exact same (seed, config) packing-
      density grid `exp_density()` already uses -- so the rendered images are
      bit-for-bit identical -- with `split_touching=False` instead of the
      default `True`, isolating the segmenter as the only variable. Wired in
      as step [8/8] of `main()`, printed as a new "BOUNDARY-DETECTION STEP
      SWAP" report section, and written to `validation_results.csv` under
      `experiment="density_no_split"`. Ran the real full suite (5 seeds) and
      recorded the measured numbers -- not invented ones -- in a new
      "Boundary-detection step swap" README subsection under Validation:
      recall for "no split" collapses from 88.9% to 24.2% as coverage rises
      from 7% to 71%, while watershed alone only falls to 86.5%; updated
      "Possible extensions" to point at this worked example instead of
      asserting the claim bare. Added direct regression tests,
      `tests/test_segmentation_split_touching.py` (4 new tests, full suite
      now 164), pinning `split_touching`'s actual effect at the `segment()`
      level (separates a touching pair when `True`, merges it when `False`,
      agrees with `True` when nothing touches) independent of the synthetic-
      micrograph machinery -- there was no direct test of this knob at all
      before, only indirect coverage through whatever a real image's
      watershed happened to decide.


- [x] `exp_boundary_detector()` only swaps the trivial `split_touching=False`
      alternative, which is a config change, not a different segmenter. Add
      a genuinely separate (if simple) boundary-detection implementation --
      e.g. a classical contour-based splitter (watershed on the raw distance
      transform with no peak smoothing, or a connected-components-plus-
      erosion splitter) -- behind the same `analyze(params=...)` seam, so the
      harness has been exercised against code that does not live inside
      `segmentation.py` at all, not just one of its own parameters.
      Pulled `segmentation.py`'s inline watershed split out into its own
      function (`_split_watershed`) and gave `SegmentationParams` a new
      `split_fn` field: `None` (default) keeps the exact existing watershed
      behaviour; any other `(binary, radius_px, params) -> labels` callable
      swaps in a different splitter through the unchanged
      `analyze(image, params=...)` seam. Added the connected-components-
      plus-erosion alternative the item itself suggested, in a brand new
      `nanometrix/contact_splitters.py` (`erosion_split`) that calls neither
      `skimage.segmentation.watershed` nor `skimage.feature.peak_local_max`
      and does not import `segmentation.py`. Verified the refactor changed
      nothing by default: full pre-existing suite (164 tests) still passes
      unchanged, and `exp_boundary_detector()`'s own numbers are bit-for-bit
      identical before and after. Added `tests/test_contact_splitters.py`
      (10 new tests, full suite now 174) and `exp_boundary_detector_erosion()`
      in `validate.py`, run through the full validation suite (5 seeds) for
      real measured numbers -- erosion-based splitting matches watershed
      almost exactly up to ~60% packing-density coverage, then falls behind
      at high density (64.0% recall vs watershed's 86.5% at 71% coverage).
      See the new "External boundary-detection seam" subsection under
      Engineering notes in the README, and the second table under "Boundary-
      detection step swap" in Validation.
- [x] `cli.py`'s `--workers` flag parallelises across images but not within
      one large image; a single very high-resolution micrograph with many
      particles still runs single-threaded end to end. Profile where time
      actually goes on a large synthetic image (CLAHE/denoise vs. watershed
      vs. per-particle measurement) before assuming splitting the image into
      tiles would help, since tiling a watershed stage incorrectly would
      silently reintroduce the touching-particle bias this tool exists to
      avoid.
      Added `profile_pipeline.py`, which profiles `analyze()` with `cProfile`
      on a representative large image and attributes time to pipeline stage
      by reading `pstats`' call-graph data directly (distinguishing, e.g.,
      `segment()`'s own `reg.solidity` calls in its rejection-filter loop
      from `measure_particles()`'s separate calls to the same property,
      rather than merging the two call sites). Measured on a 4096x3072 px
      (12.6 MP) image with 1,100 placed particles (mean of 3 seeds): contact
      splitting (distance transform + watershed) 33.2%, per-particle
      measurement 37.5%, shape/border rejection filtering 16.7%, OCR 5.7%,
      preprocessing 4.1% -- i.e. the two stages that actually dominate a
      large image are also the two least safe to tile naively (watershed
      needs the whole connected region; `regionprops`-based measurement's
      cost is driven by particle count, not by being handed one large array
      instead of several tiles), so tiling the *image* was not the right
      fix. The safe seam for parallelising one huge image, if ever needed,
      is segmenting once and then splitting the *final particle labels*
      (not the image) across workers for the already-independent per-particle
      steps -- not implemented here, since this item's job was the profiling
      question, not building that follow-up. See the new "Large-image
      profiling (and why tiling isn't the fix)" subsection under Engineering
      notes in the README, and `tests/test_profile_pipeline.py` (2 new tests,
      full suite now 176), which pins the stage-attribution logic itself so
      a future rename in `segmentation.py`/`metrics.py` fails loudly instead
      of silently reporting 0.0s for a stage that still runs.
- [x] `app.py`'s Streamlit UI has no way to adjust `SegmentationParams`
      (polarity, watershed peak-distance fraction, min/max particle area,
      etc.) -- every knob `cli.py` exposes via its own flags is fixed at the
      default in the web UI. Add a collapsed "Advanced" sidebar section
      exposing the handful of parameters most worth tuning per-sample
      (peak_min_distance_frac, min_area_px, min_solidity), with the README's
      existing guidance on what each one trades off surfaced as help text.
      Added a collapsed `st.expander("Advanced")` under the sidebar's
      "Segmentation" header with three sliders -- `min_area_px` (moved out
      of the top-level sidebar, unchanged default), and two knobs the UI
      never exposed at all before this: `peak_min_distance_frac` and
      `min_solidity`. Each slider's initial value reads directly off the
      `SegmentationParams` class's own dataclass default (e.g.
      `SegmentationParams.peak_min_distance_frac`) rather than a
      hand-copied literal, so the UI can't silently drift from the library
      default, and each help text is drawn from the README's existing
      "Watershed peak-distance tuning" subsection and the `min_solidity`
      field comment rather than written fresh. Both new sliders are
      threaded through to the `SegmentationParams(...)` construction that
      feeds `analyze()`.
      Verified they are not decorative: `tests/test_app_smoke.py` gained
      three tests (full suite now 179) that drive the real Streamlit script
      with `AppTest` -- one pins the Advanced expander's three slider keys
      and defaults against `SegmentationParams` itself (catches default
      drift), and two confirm that moving `min_solidity` to the top of its
      range collapses the particle count to near zero and that a low vs.
      high `peak_min_distance_frac` produces a different particle count on
      the same demo image, i.e. the slider values actually reach
      `segment()` and not just a hardcoded default.
- [x] `profile_pipeline.py` found that `segmentation.py`'s `segment()` (in
      its own shape/border rejection loop) and `metrics.py`'s
      `measure_particles()` each independently call `reg.solidity` on every
      surviving particle -- the same expensive convex-hull-based
      point-in-polygon test computed twice per particle, ~17% of total
      runtime on a large image by itself. Thread the value `segment()`
      already computed through to `measure_particles()` (e.g. by having
      `SegmentationResult` carry a label -> solidity map for kept particles)
      instead of recomputing it, and confirm with a before/after timing run
      that the duplicate work is actually gone.
      `SegmentationResult.solidity_by_label` now carries the value from
      segment()'s own regionprops pass, reused by `measure_particles()`
      instead of recomputed -- but a direct before/after timing check (not
      assumed) showed that alone saves *nothing*: `measure_particles()`
      always computes `reg.feret_diameter_max` too (for `feret_max_nm`),
      which depends on the identical convex hull, so skimage still built it
      from scratch for Feret regardless of a solidity-only cache (2,334 ms
      with the cache vs. 2,231 ms without, no real difference). Added a
      second map, `feret_max_px_by_label`, computed in the same segment()
      loop right after solidity (reusing the hull it just built, not a
      second one); `measure_particles()` only skips the hull entirely once
      *both* are supplied. With both: `measure_particles()` 2,231 ms -> 467
      ms on a 1,100-particle image (4.8x). End-to-end
      (`profile_pipeline.py --repeats 5 --seed 10`, before vs. after): mean
      `analyze()` wall time 8.062 s -> 7.199 s (-10.7%); the combined
      per-particle-measurement + rejection-filtering cost (the convex hull
      work neither stage can avoid) 4.235 s -> 3.029 s (-28.5%). Both maps
      describe the pre-refinement shape, so `pipeline.analyze()` only
      passes them through when `refine_boundaries=False` (the default);
      `tests/test_solidity_reuse.py` (11 new tests, full suite now 190)
      proves this with a real discrepancy, not just asserts it, and also
      proves the hull is genuinely skipped (patching skimage's
      `image_convex` and counting calls) only once both maps are present.
      `profile_pipeline.py` itself needed a small fix to stay accurate:
      `feret_diameter_max` is now a direct callee of `segment()`, so it was
      added to that stage's attribution label set (it was silently landing
      in "Other" otherwise). See the new "Solidity/Feret caching"
      subsection under Engineering notes in the README.
- [x] `cli.py`'s `--confidence-threshold` and `analyze()`'s own fixed 0.45
      warning both key off scale-bar OCR confidence, but there is no
      equivalent check for segmentation quality itself (e.g. a very low
      mean circularity, or an unusually high shape-rejection rate, both of
      which already appear in `AnalysisResult.warnings`/`shape` but are
      never surfaced as a scriptable exit-code condition the way OCR
      confidence is). Consider a `--min-circularity` (or similar) CLI flag
      with the same "report it, keep analysing the rest, fail at the end"
      pattern already used for low OCR confidence and corrupt files.
      Added `--min-circularity 0-1`, mirroring `--confidence-threshold`
      exactly: for each image with at least one measured particle, if its
      mean circularity falls below the given bar, the CLI prints a message
      naming the image, its circularity, the threshold and the
      segmentation's own rejection counts to stderr, and the whole run
      exits 1 -- same "report it, keep going, fail at the end" pattern,
      independent of `analyze()`'s own fixed 0.80 warning and of
      `--confidence-threshold`. Picked mean circularity over the
      shape-rejection-rate alternative the item also floated: circularity is
      already the one `analyze()` itself warns on (0.80), it is a
      per-image continuous signal rather than a count that is only
      meaningful relative to an unknown true particle count, and it is what
      actually drops when touching particles are not fully separated (the
      failure mode this item is about) -- an unsplit clump usually still
      *passes* the shape/size filters (it is simply one large, non-circular
      blob) and so would not move the rejection rate at all. Verified
      end-to-end against the real bundled samples rather than a mocked
      value: `samples/sem_dense_40nm.png`'s watershed split genuinely
      leaves 3 particles merged/irregular, so it segments at mean
      circularity ~0.889 deterministically (fails `--min-circularity 0.90`,
      passes `0.80`), while the other four bundled samples all segment
      above 0.92. See the new "Segmentation quality threshold" subsection
      under Engineering notes in the README, and
      `tests/test_cli_min_circularity.py` (13 new tests, full suite now
      203).
- [x] `nanometrix/contact_splitters.py`'s `erosion_split` has direct unit
      tests and one `validate.py` experiment, but unlike the default
      watershed path it has never been profiled. Add it to
      `profile_pipeline.py` (or a variant of it) as a second splitter to
      compare against watershed's contact-splitting time, now that the
      profiling harness and stage-attribution approach already exist.
      `profile_once()` no longer hard-codes `_split_watershed`: it now takes
      a `params: SegmentationParams | None` argument (threaded straight
      through to `analyze(params=...)`) and reads the active split
      function's own `__name__` to decide what the "Contact splitting"
      stage should match in the cProfile call graph, so the existing
      attribution logic generalizes to `erosion_split` -- or any future
      `SplitFn` -- without being rewritten per splitter. Added a
      `SPLITTER_PARAMS` registry ("watershed" -> `None`, i.e. `segment()`'s
      own default; "erosion" -> `SegmentationParams(split_fn=erosion_split)`,
      identical in every other field so the splitter is the only variable),
      a `--splitter {watershed,erosion}` CLI flag to profile either one
      alone, and `--compare-splitters` to run both on the same seeded
      image(s) and print a side-by-side "Contact splitting" time table plus
      a ratio summary. Measured for real
      (`profile_pipeline.py --repeats 3 --seed 10 --compare-splitters`, the
      same 4096x3072 px / 1,100-particle image "Large-image profiling"
      already used): `erosion_split`'s own contact-splitting time is 2.232 s
      vs. watershed's 4.077 s (0.55x, 45% less), and total `analyze()` wall
      time drops with it (7.387 s vs. 9.281 s) since every other stage costs
      the same either way -- consistent with `erosion_split`'s simpler
      algorithm (one erode, one connected-components pass, one nearest-seed
      distance transform, vs. watershed's smoothed distance transform +
      peak-finding + a full marker-controlled flood), but measured here
      rather than assumed. Doesn't change the recommended default:
      "Boundary-detection step swap" already found erosion's recall falls
      behind watershed's at high packing density, so the speed win is real
      headroom specifically at the sparser end where the two already track
      closely on accuracy, not a reason to prefer erosion everywhere. See
      the new "Profiling the alternative splitter (erosion vs. watershed)"
      subsection under Engineering notes in the README (and a
      cross-reference from the existing "Boundary-detection step swap"
      table under Validation), and `tests/test_profile_pipeline.py` (7 new
      tests, full suite now 210), which pins the new attribution logic
      directly (`erosion_split` is named, not silently misattributed to
      watershed) and runs `main()` end to end for `--splitter erosion` and
      `--compare-splitters`.


- [x] `nanometrix.contact_splitters.erosion_split` can currently only be
      selected by writing Python (`SegmentationParams(split_fn=erosion_split)`)
      or via `profile_pipeline.py --splitter erosion` -- `cli.py` has no flag
      for it at all, even though the README now documents it (see "Profiling
      the alternative splitter" under Engineering notes) as a real, usable
      option: ~45% cheaper, and competitive on accuracy away from heavy
      packing density. Add a `--splitter {watershed,erosion}` flag to
      `cli.py` that threads through to `SegmentationParams.split_fn`, so a
      batch run over a sparse sample can actually opt into the faster path
      without editing code.
      Added `--splitter {watershed,erosion}` (default `watershed`, the
      pre-existing behaviour, unchanged) to `cli.py`, via a small
      `SPLITTER_SPLIT_FN` registry mapping the choice to the `split_fn`
      `analyse_one()` now passes into `SegmentationParams(...)`: `None` for
      `"watershed"` (segment()'s own built-in splitter) and
      `nanometrix.contact_splitters.erosion_split` for `"erosion"` --
      mirroring `profile_pipeline.py`'s existing `SPLITTER_PARAMS` pattern
      rather than inventing a new one. Ignored when `--no-split` is given,
      since `segment()` never consults `split_fn` unless `split_touching` is
      true. Verified end-to-end against a real bundled sample rather than a
      mocked result: `samples/sem_dense_40nm.png` is dense enough that the
      two splitters genuinely disagree, deterministically, through the full
      CLI/`analyze()` pipeline -- `--splitter watershed` (default) measures
      75 particles, `--splitter erosion` measures 73 -- proving the flag
      actually reaches `segment()`, not just that it parses. See the updated
      "Profiling the alternative splitter" section's cross-reference in the
      README and `tests/test_cli_splitter.py` (6 new tests, full suite now
      216).
- [x] `app.py`'s "Advanced" sidebar (added for `peak_min_distance_frac`,
      `min_solidity`, `min_area_px`) has no way to pick
      `nanometrix.contact_splitters.erosion_split` over the default
      watershed splitter, or to tune its one knob
      (`SegmentationParams.erosion_radius_frac`) -- Streamlit UI users have
      no access to the alternative splitter at all, CLI or library code
      only. Add a splitter choice (and, when erosion is selected, its
      radius-fraction slider) to the same Advanced expander.
      Added a "Contact-splitting strategy" selectbox (`watershed`/`erosion`,
      default `watershed`, unchanged pre-existing behaviour) to the same
      Advanced expander, mirroring `cli.py`'s `SPLITTER_SPLIT_FN` registry:
      `None` for `"watershed"` and
      `nanometrix.contact_splitters.erosion_split` for `"erosion"`, fed into
      the existing `SegmentationParams(...)` construction via a new
      `split_fn=` argument. A second slider for
      `SegmentationParams.erosion_radius_frac` (default 0.35) appears only
      once `erosion` is selected, so the expander stays uncluttered for the
      common case -- the same pattern the sidebar already uses for
      `manual_nm_px` (conditional on `auto_cal`). Also renamed the "Separate
      touching particles (watershed)" checkbox to drop the now-inaccurate
      "(watershed)" suffix, since that checkbox toggles `split_touching`
      for either backend. Verified end-to-end against the same real bundled
      sample and real counts `tests/test_cli_splitter.py` already pins for
      the CLI flag, through the actual Streamlit script
      (`streamlit.testing.v1.AppTest`), not a mocked pipeline:
      `samples/sem_dense_40nm.png` with the dropdown left at `watershed`
      measures 75 particles; switching to `erosion` measures 73 --
      confirming the dropdown's value reaches `segment()`, not just that it
      renders. 5 new tests in `tests/test_app_smoke.py` (full suite now
      220).
- [x] `profile_pipeline.py --compare-splitters`'s erosion-vs-watershed timing
      comparison only measures one dense, default image (1,100 particles,
      ~68% coverage). "Boundary-detection step swap" under Validation shows
      erosion's accuracy is competitive at lower packing density, which is
      exactly where the README now recommends it as a live option -- confirm
      the ~45% speed advantage actually holds (rather than being an artefact
      of how much splitting work the dense default image forces) by
      sweeping `--n-particles` across a few densities and reporting how the
      gap moves.
      Added a `--density-sweep N1 N2 ...` flag to `profile_pipeline.py`: it
      runs the existing `--compare-splitters` comparison once per listed
      `--n-particles` value (`_profile_repeats()` grew an `n_particles=`
      override and now also returns mean `SynthResult.coverage`, so the
      summary table keys rows on actual areal coverage, not just the raw
      particle count fed into `SynthConfig`) and finishes with a
      `_print_density_sweep_summary()` table of the erosion/watershed ratio
      by density.
      The result was not what the backlog item assumed: the ~45% figure does
      **not** hold across densities -- it reverses. Real measurement
      (`python profile_pipeline.py --repeats 3 --seed 20 --density-sweep 150
      700 1100 1700`, same 4096x3072 canvas as the existing single-density
      number): watershed 0.860s/erosion 1.895s at 6.3% coverage (erosion
      2.20x *slower*), 1.859s/2.160s at 29.2% (1.16x slower), 2.780s/2.317s
      at 46.0% (0.83x faster), 4.017s/1.996s at 66.0% (0.50x faster, i.e. the
      gap keeps widening in erosion's favour past the crossover). This
      matches where each algorithm actually spends its time:
      `_split_watershed`'s cost scales with particle/touching-pair count,
      while `erosion_split`'s is dominated by two whole-image, roughly
      fixed-cost operations (`cv2.erode`, one `distance_transform_edt`), so
      its wall time stays close to flat across the sweep while watershed's
      climbs. This corrected a real, previously-unverified claim in the
      README (both "Profiling the alternative splitter" and the `--splitter`
      CLI flag section recommended erosion for *sparse* samples as "real
      headroom" -- backwards; the live option is the moderate-to-high
      density band, ~45-65% coverage, not the sparse end where it is
      actually slower with no accuracy upside either). See the updated
      "Profiling the alternative splitter" section in the README for the
      full table and mechanism, and `tests/test_profile_pipeline.py` (6 new
      tests: `_profile_repeats()`'s override/coverage return and
      non-mutation of `args`, `_print_density_sweep_summary()`'s ratio and
      range computation, and `main()` running `--density-sweep` end to end
      including that it ignores `--n-particles`/`--splitter` when given;
      full suite now 225).

- [x] `--density-sweep`'s finding (the erosion/watershed speed crossover
      sits somewhere between ~30% and ~45% coverage) was only bracketed by
      4 sample points, not located precisely. Add a `validate.py` experiment
      (alongside `exp_boundary_detector_erosion()`) that reuses
      `profile_pipeline.py`'s profiling machinery across `exp_density()`'s
      same packing-density grid, so the crossover coverage is tracked by the
      regression suite over time instead of only existing as a one-off
      manual measurement in the README.
      Added `exp_splitter_timing()` to `validate.py`: it reuses
      `exp_density()`'s exact 7-point packing-density grid (factored the grid
      itself out into `_density_sweep_configs()` so the two can never
      silently drift apart) and profiles each rendered image's contact-
      splitting time under both splitters with
      `profile_pipeline.profile_once()` -- the same measurement
      `--density-sweep` itself uses, not a re-implemented timer. Added
      `find_crossover_coverage()`, which linearly interpolates between the
      two grid points whose erosion/watershed ratio straddles 1.0. Wired in
      as step [10/10] of `main()`, written to the new
      `outputs/splitter_timing_results.csv`, and printed as a new "SPLITTER
      CONTACT-SPLITTING TIMING" report section.
      The real run (5 seeds, the full default grid) found something more
      interesting than just "a precise number instead of a bracket": the
      crossover on this grid is ~55% coverage, not ~30-45% -- and that
      difference is real, not noise (confirmed by re-running the 5-seed
      measurement three times: 55.1%, 56.5%, 67.9%, all well above the
      original bracket, though the exact figure is itself noisy since
      contact-splitting only takes 30-140ms on this grid's smaller images).
      The cause is `exp_density()`'s canvas (1024x768 px) being ~16x smaller
      than `profile_pipeline.py`'s own default sweep canvas (4096x3072 px):
      `erosion_split`'s cost is dominated by whole-image fixed-cost
      operations that don't shrink in proportion to a smaller canvas's
      (also smaller) particle count, so its relative overhead stays higher
      for longer and the crossover moves up. In other words, the crossover
      coverage is not a fixed property of the two algorithms -- it depends on
      absolute image size too, not just packing density. See the new
      "Locating the splitter crossover precisely, and that it moves with
      canvas size" subsection under Engineering notes in the README, and
      `tests/test_validate.py` (10 new tests: that `_density_sweep_configs()`
      really is the grid `exp_density()` uses, `exp_splitter_timing()`'s
      shape/columns/invariants, and `find_crossover_coverage()`'s
      interpolation, averaging-across-seeds, exact-tie and
      no-crossover-in-range cases pinned against small synthetic tables so
      they stay exact and fast). Full suite now 235 tests.
- [x] Neither `cli.py --splitter`'s argparse help text nor `app.py`'s
      "Contact-splitting strategy" selectbox mentions *when* `erosion` is
      actually a good choice -- a user has to go read the README's
      "Profiling the alternative splitter" section to learn it only wins in
      the ~45-65% coverage band. Add a one-line summary of that
      recommendation to both help strings (CLI `help=` text and the
      Streamlit selectbox's `help=` tooltip).
      Both help strings previously repeated the original, now-corrected
      claim that `erosion_split` is "~45% cheaper" and "competitive on
      accuracy away from heavy packing density" -- exactly backwards per
      the density-sweep finding checked off above (erosion is *slower* than
      watershed at low density and only wins from roughly 45-65% coverage,
      falling behind watershed on recall again above that). Rewrote
      `cli.py --splitter`'s `help=` text, its preceding comment block
      explaining `SPLITTER_SPLIT_FN`, and `app.py`'s "Contact-splitting
      strategy" selectbox `help=` tooltip to all state the same corrected,
      specific recommendation -- faster (and still recall-competitive) only
      in the moderate-to-high, roughly 45-65% coverage band; slower than
      watershed below it; behind it on recall above roughly 65% -- instead
      of the stale, inverted one, so a user picking `--splitter`/the
      selectbox sees the real recommendation without having to go find the
      README section. No behavioural change (`argparse`'s choices,
      defaults, and `SPLITTER_SPLIT_FN` are untouched), so no new tests were
      needed; confirmed by re-running the full suite (235 passed) plus a
      manual `cli.py --help` render to check the new help text still
      formats cleanly.
- [x] `tests/test_profile_pipeline.py`'s new density-sweep tests check that
      `_profile_repeats()` returns a plausible mean coverage, but nothing
      pins that coverage actually increases monotonically with the
      `n_particles` values passed to `--density-sweep` -- a regression in
      `SynthConfig`'s particle-placement logic (e.g. `max_place_attempts`
      silently capping how many particles actually get placed) could flatten
      real density differences between sweep points without any existing
      test noticing. Add a regression test asserting monotonicity for a
      `--density-sweep`-style run across a small increasing `n_particles`
      list.
      Added `test_profile_repeats_mean_coverage_increases_monotonically_with_n_particles`,
      which calls `_profile_repeats(args, "watershed", n_particles=n)` directly
      (the same function the existing n_particles-override tests already
      exercise, and what `--density-sweep` itself calls once per requested
      density) across `n_particles = [6, 15, 30, 50]` on a 320x240 canvas,
      averaging 2 repeats per density, and asserts the returned mean
      coverage strictly increases at every step. Fully deterministic
      (fixed `seed=0`, no randomness in the test itself), so this is a
      reproducible tripwire, not a statistical check. The `n_particles`
      list and canvas size were chosen empirically, not guessed: swept
      candidate lists and repeat counts directly against real `generate()`
      output first, since this canvas's particles are large relative to its
      area (median diameter 40nm at the default 0.5nm/px calibration is
      80px, vs. a 320x240 frame) and coverage saturates -- and can even dip
      slightly -- once `max_place_attempts` starts legitimately capping
      placement at higher densities; several candidate lists (e.g. one
      reaching `n_particles=150`) were measurably *not* monotonic for that
      reason alone, which is the real effect this test must stay clear of
      rather than mistake for a regression. The chosen list/repeat count
      was checked for determinism at its exact seed and margin (smallest
      step +0.059 mean coverage, well clear of per-run noise since both
      runs being compared use identical seeds). Verified the test actually
      catches a regression, not just that it passes today: monkeypatched
      `generate()` to silently clamp `n_particles` to 12 regardless of what
      was requested (simulating the exact failure mode this item describes
      -- placement quietly capping below the requested count) and confirmed
      the test's own mean-coverage sequence goes flat and fails as expected;
      a first attempt at this check (lowering `SynthConfig.max_place_attempts`
      to 1 alone) turned out *not* to trigger it at this canvas's density,
      since most particles still placed on their first attempt, so the
      clamped-`n_particles` simulation was used instead as a closer match to
      the regression the item actually describes. Full suite passes (241
      tests in this environment, which needed installing `streamlit` --
      listed in `requirements.txt` but not preinstalled in today's container
      -- for `test_app_smoke.py` to even collect; unrelated to this change).
- [ ] Per-particle confidence by edge disagreement was tested and did not beat
      circularity/solidity (README, "Per-particle confidence"). Do not add it
      to the pipeline. The open question is whether any of these results hold
      on real micrographs: find an openly licensed, annotated SEM/TEM set and
      score the pipeline on it.
      - Infeasible in this environment today, not skipped: found several real
        candidates with per-particle ground truth (a CC BY 4.0 gold-
        nanoparticle TEM set on data-collections.psdi.ac.uk, a CC BY-NC-ND
        TiO2 SEM set on Zenodo, a login-gated HRTEM set on Dryad -- see the
        README's new "Real-micrograph scoring harness" section for all
        three), but every one is hosted outside this sandbox's network
        allowlist (GitHub and the standard package registries only); a direct
        request to the PSDI host failed with the sandbox's own network-policy
        rejection, confirming this rather than assuming it. Built the
        scoring harness itself instead (`score_external.py`, new item below),
        which is real, tested, usable progress towards this same item and is
        ready the moment someone with network access fetches the PSDI
        dataset (recommended) or an equivalent.

- [x] Built `score_external.py`: IoU-matches `AnalysisResult.labels` against
      an externally supplied ground-truth instance-label image per
      micrograph, reporting detection precision/recall/F1 at a chosen IoU bar
      plus, for matched particles, mean size error and circularity difference
      -- the harness the item above needs but could not run against real data
      in this sandbox. Reuses `measure_particles()` to describe the
      ground-truth masks themselves (so predicted and true particles are
      measured by the exact same formula) and mirrors `validate.py`'s
      `match_particles` greedy, each-side-used-once matching discipline, on
      mask overlap instead of centroid distance. Deliberately does not parse
      any one published dataset's native annotation format (COCO JSON,
      per-instance binary masks, ...) -- that needs a small, dataset-specific
      adapter script someone can write once they actually have that dataset
      in hand, not a guess made against data this sandbox cannot download.
      `--self-test` verifies the scoring arithmetic against this project's
      own synthetic generator as a stand-in fixture, clearly labelled in its
      own output as an engineering self-check, not a real-accuracy claim.
      `tests/test_score_external.py` (14 new tests, full suite now 255) pins
      the IoU/matching math against small hand-built label arrays with exact
      known overlaps (not just the synthetic stand-in), including the
      zero-ground-truth and shape-mismatch edge cases. Also corrected a
      stale claim in the README's "Possible extensions" (pointing at the
      NFFA-EUROPE SEM dataset for real-micrograph validation): confirmed its
      annotations are image-level classification labels only, with no
      per-particle masks or sizes, so it cannot actually validate sizing or
      shape accuracy and is no longer recommended for this. See the new
      "Real-micrograph scoring harness" subsection under Validation in the
      README, and CONTRIBUTING.md step 7.

When this list empties, add 2-3 new concrete, genuinely useful items here
(not busywork) before implementing the next one.

- [x] `score_external.py` only accepted ground truth as one instance-label
      image per micrograph. The PSDI dataset identified above actually ships
      its validation split as a COCO instance-segmentation JSON (plus binary
      masks), and other real datasets found during the same search use COCO
      JSON only, with no label-image equivalent at all. Added a small,
      tested `coco_to_label_image()` conversion step (COCO dict + image id ->
      one instance-label array), `convert_coco_dataset()` (a whole COCO JSON
      file -> one instance-label TIFF per image, written to a directory), and
      a `--coco-json FILE` CLI flag that runs the conversion into
      `--labels-dir` before scoring -- so a COCO-annotated dataset no longer
      needs its own one-off adapter script before `score_external.py` can use
      it. Covers the two segmentation encodings that need no extra
      dependency: polygons (what every manual annotation tool behind the
      real datasets found produces) and uncompressed RLE (`counts` as a list
      of ints); `iscrowd` annotations are skipped by default
      (`--include-crowd` to keep them), and overlapping masks resolve by file
      order (later wins), both documented on `coco_to_label_image()` itself.
      Deliberately does *not* reimplement COCO's *compressed* RLE
      (`counts` as a string) -- that is `pycocotools`' own custom binary
      codec, not a dependency of this project, and a hand-rolled decoder for
      it could not be checked against real data this sandbox cannot
      download; `segmentation_to_mask()` raises a clear `NotImplementedError`
      naming `pycocotools` instead of guessing. 13 new tests in
      `tests/test_score_external.py` (full suite now 268: 253 passed in one
      run, plus `test_app_smoke.py`'s 15 run separately since it needs
      `streamlit` installed) pin the uncompressed-RLE decode against a
      hand-built, column-major-verified mask, the polygon rasterizer, both
      `segmentation_to_mask` error paths, crowd/overlap/unknown-image-id
      behaviour of `coco_to_label_image`, `convert_coco_dataset`'s file
      output, and one end-to-end run through `score_pair` on a real
      synthetic image + a hand-built COCO annotation of one of its own
      particles -- not just that conversion alone produces *some* array.
      README's "Real-micrograph scoring harness" and CONTRIBUTING.md step 7
      updated to match (the old
      text claiming COCO conversion was out of scope is now wrong and was
      corrected, not left stale next to the new code). Still not run against
      actual downloaded PSDI data -- that half of the original item (above)
      remains blocked on this sandbox's network allowlist, unchanged from
      before.
- [x] `score_external.py`'s IoU-matching treats every false positive and
      false negative as equally bad, but a detection that is merely split or
      merged with a touching neighbour (a watershed under- or over-split) is
      a different failure mode from missing a particle outright, and
      "Boundary-detection step swap" under Validation already shows this
      pipeline's recall failure mode at high packing density *is* mostly
      merge/split, not pure misses. Add a merge/split classification to
      `score_external.py`'s unmatched predictions/truths (e.g. one
      unmatched truth whose area is mostly covered by the union of several
      unmatched predictions is a split, and the symmetric case is a merge)
      instead of only accepting a single-IoU-threshold match/no-match.
      Added `classify_unmatched()`: among the ids `greedy_iou_match` left
      unmatched, one truth whose area is >= `coverage_threshold` (default
      0.5, a majority) covered by the union of *two or more* unmatched
      predictions is a split; the symmetric case (one prediction mostly
      covered by two or more unmatched truths) is a merge. A single
      contributing partner on either side is deliberately excluded from
      both -- that is a low-IoU near-miss, not a merge or split -- and a
      particle `greedy_iou_match` already used never re-enters this
      classification. Refactored `mask_iou_pairs`'s joint-id pixel-overlap
      pass out into a shared `_pairwise_overlaps()` (raw intersection
      counts, needed here; `mask_iou_pairs` turns those into IoUs as
      before) and pulled label-area counting into `_label_areas()`, used by
      both -- `mask_iou_pairs`'s own return value and existing callers are
      unchanged. `score_pair` now also returns `n_split_groups`/
      `n_split_predictions`, `n_merge_groups`/`n_merge_truths`, and
      `n_plain_false_positives`/`n_plain_false_negatives`, which always sum
      back up to the existing `false_positives`/`false_negatives` (pinned
      directly in a test); `score_external.py`'s CLI gained
      `--merge-split-coverage` (default 0.5) and prints/writes these columns
      alongside the existing ones, plus a one-line aggregate breakdown.
      8 new tests in `tests/test_score_external.py` (full suite now 276:
      261 passed in one run, plus `test_app_smoke.py`'s 15 run separately
      since it needs `streamlit` installed -- installed this session to run
      the full suite once, same gap noted in an earlier entry above) pin a
      clean split, a clean merge, the single-contributing-partner exclusion
      (even at 100% coverage), the below-coverage-threshold case, already-
      matched particles never reappearing in a split/merge, a true plain
      miss alongside a true plain spurious detection with zero overlap, and
      a combined scene exercising all of the above at once with the
      fp/fn-sum identity checked explicitly -- all against small, exact,
      hand-built label arrays, never real data (still blocked on this
      sandbox's network allowlist, unchanged from before). README's "Real-
      micrograph scoring harness" and CONTRIBUTING.md step 7 updated to
      describe and document the new fields/flag.
- [x] `samples/*.png` and `samples/ground_truth.json` are all synthetic
      (generated by `synth.py`), and nothing in the repository says so at a
      glance -- a new contributor skimming the file list, especially now
      that `score_external.py` also exists and deliberately works on *real*
      data, could reasonably mistake one for the other. Add a one-line
      `samples/README.md` (or a note in the main README's "Repository
      layout") stating plainly that every bundled sample is synthetic, not a
      real micrograph.
      Added `samples/README.md`, stating plainly that every file under
      `samples/` (including `ground_truth.json`) is synthetic output from
      `synth.py`, not a real micrograph, why ground truth can exist for it
      at all (a real micrograph has none unless hand-annotated), what the
      samples are actually for (`--demo`, the app's demo checkbox, and the
      test suite's fixtures), and a pointer to `score_external.py` /
      the README's "Real-micrograph scoring harness" section for the
      separate, still partly open question of real-data accuracy. Also
      added a short cross-reference to it in the main README's "Repository
      layout" section so it's visible without opening the `samples/`
      directory first. No code changes, so no new tests; verified nothing
      broke by re-running the full suite (276 tests, including
      `test_app_smoke.py` -- `streamlit` needed installing again in this
      environment, same recurring gap noted in several earlier entries
      above).

The real-micrograph item above is still blocked on this sandbox's network
allowlist (confirmed again, unchanged). With no other open item, add 2-3
new concrete, genuinely useful ones here before implementing the next one:

- [x] `validate.py`'s `match_particles()` -- the greedy, closest-pair-first,
      each-side-used-once centroid matching every `exp_*` accuracy
      experiment and the README's validation tables are built on -- had no
      direct unit test of its own; coverage showed it was exercised only
      indirectly through the much slower end-to-end experiments (render an
      image, segment it, measure it, *then* match), unlike
      `score_external.py`'s `greedy_iou_match()`/`classify_unmatched()`,
      which mirror this exact matching discipline on mask overlap instead
      of centroid distance and do have such hand-built pinning tests.
      Added `tests/test_validate_match_particles.py` (9 new tests, full
      suite now 285) building small, exact `SynthResult`/stub-particles
      fixtures by hand (no image rendering, so the expected match is known
      up front, not estimated): a basic in-tolerance match, a detection
      outside tolerance staying unmatched, `tol_frac` moving a borderline
      pair across the accept/reject line, tolerance scaling with *each
      truth particle's own* radius (a big and a small truth particle at the
      same `tol_frac` accept different absolute distances), a clipped truth
      particle never being a match candidate even when a detection sits
      exactly on its centroid, two truth particles contesting a single
      detection (each side used at most once), and the empty-truth /
      empty-detections edge cases. One test in particular
      (`test_greedy_matching_prefers_globally_closest_pair_first`) pins the
      *global* nature of the greedy order specifically -- two truth
      particles within range of one detection, the second (higher-index)
      one being the closer claimant -- and was verified to actually catch a
      regression: temporarily patched `match_particles()` to a naive
      per-truth-in-index-order greedy (assign each truth its own nearest
      free detection, visiting truths in order, instead of sorting all
      (truth, detection) pairs globally by distance first) and confirmed
      this one test fails against that buggy version (wrong truth index
      wins the detection) while the other 8 still pass, then restored the
      real implementation and reran clean. `validate.py` line coverage for
      `match_particles()` itself went from fully untested to fully covered
      (confirmed with `pytest --cov=validate`); the file's `exp_*`/
      `make_figure`/`main` plumbing remains coverage-untested, which is
      exactly the new item below.
- [x] `validate.py` is only 33% line-covered overall (`pytest --cov=validate
      --cov-report=term-missing`) even after the `match_particles()` item
      above -- almost everything past it (`evaluate()`'s `res.stats is
      None`/miscalibrated branch, every bare `exp_baseline`/`exp_resolution`/
      `exp_noise`/`exp_occlusion`/`summarize_occlusion` wrapper, `make_figure()`,
      `main()`) runs only when someone executes `python validate.py` by hand
      to regenerate the README's tables/figure, never under pytest. Add a
      small, fast (`seeds=1`, tiny `n_particles`) smoke test per `exp_*`
      wrapper asserting it returns a DataFrame with the columns the README
      table/`make_figure()` actually consumes, plus one test calling
      `evaluate()` directly with a config engineered to miscalibrate (no
      scale bar) to pin the `not res.calibration.ok` early-return row shape
      -- mirroring how `test_validate.py` already smoke-tests
      `exp_splitter_timing()`, just for the experiments that test file
      doesn't touch.
      Added one smoke test per remaining `exp_*` wrapper -- `exp_baseline`,
      `exp_resolution`, `exp_noise`, `exp_refinement`/
      `exp_refinement_density20`, `exp_occlusion`/`summarize_occlusion`,
      `exp_boundary_detector`/`exp_boundary_detector_erosion` -- each at
      `seeds=1` (and the smallest `n_particles` the wrapper's own signature
      allows), asserting the real DataFrame shape and the exact columns the
      README's printed tables / `make_figure()` read, measured directly
      against each wrapper's actual output rather than guessed. Also added
      `test_evaluate_with_no_scale_bar_returns_early_return_row_shape`,
      exercising `evaluate()`'s `not res.calibration.ok` branch with a real
      miscalibrated run (`SynthConfig(..., draw_scale_bar=False)`, confirmed
      by hand first to genuinely produce `calibration.ok=False` and a row
      missing `true_d50`/`meas_d50`, not a mocked `Calibration`). 19 new
      tests in `tests/test_validate.py` (full suite now 294); `validate.py`
      line coverage went 33% -> 51% (confirmed with `pytest --cov=validate
      --cov-report=term-missing` before and after). The remaining gap is
      almost entirely `make_figure()`/`main()` (lines 505-784), which is out
      of scope for an `exp_*`-style DataFrame smoke test and is exactly what
      the next backlog item below already covers. See the new "`validate.py`
      smoke test coverage" subsection under Engineering notes in the README.
- [x] `cli.py` is 88% line-covered; the two largest untested stretches are
      both real behaviour, not dead code: the `--demo` flag's path (lines
      ~397-419) never exercises its own low-confidence/low-circularity
      stderr-warning branches (every existing `--demo` test apparently uses
      clean synthetic input that triggers neither), and the `--workers`>1
      parallel path's per-file `ValueError` handling (lines ~216-222) --
      one worker's image failing inside `ProcessPoolExecutor` -- isn't
      covered by `test_cli_workers.py` either, even though the equivalent
      single-worker path has a dedicated corrupt-image regression test.
      Add a regression test for each: a `--demo` run against a config/
      threshold combination chosen to trip the warnings, and a
      `--workers 2` batch containing one corrupt image alongside good ones,
      asserting the batch still completes with the corrupt file reported
      and skipped (matching `test_workers_still_reports_corrupt_image`'s
      single-worker sibling).
      Measured first rather than assumed (`pytest --cov=cli
      --cov-report=term-missing tests/test_cli*.py`): `--demo` had *no*
      end-to-end test anywhere in the suite, not just its warning
      branches; and the parallel path's existing corrupt-image test
      already covers the `except ValueError` branch this item names --
      the actually-untested lines were the `low_confidence_warning()`/
      `low_circularity_warning()` *print* branches inside
      `_process_parallel()`'s `try` block, never reached because no test
      combines `--workers` > 1 with either threshold flag. Added
      `tests/test_cli_coverage_gaps.py`: a plain `--demo` smoke test, a
      `--demo --min-circularity` test that trips against the demo image's
      real ~0.961 mean circularity, and a `--workers 2` run over two real
      bundled samples with both threshold flags set to trip on the dense
      one only. The `--demo` confidence-warning half turned out to be
      unreachable, not just untested: `--demo` always analyses the same
      hardcoded `SynthConfig(seed=7, ...)` image, whose scale bar reads at
      OCR confidence 1.00 every time (checked by running `--demo` three
      times), and `--confidence-threshold`'s valid range tops out at 1.0,
      so `cal.confidence >= threshold` always holds at the maximum
      allowed value -- no threshold trips it without changing what
      `--demo` itself generates. Pinned this as
      `test_demo_cannot_trip_confidence_warning_at_max_threshold` (asserts
      exit 0 even at the max threshold) instead of silently skipping it,
      so a future change making that branch reachable fails the test
      rather than leaving it quietly uncovered forever. 6 new tests (full
      suite now 300, all passing); `cli.py` line coverage rose from 83%
      (not 88% -- today's number, measured fresh) to 92%. See the new
      "`cli.py` coverage: `--demo` and the `--workers` parallel path"
      subsection under Engineering notes in the README.
- [x] `mypy nanometrix/ cli.py app.py validate.py score_external.py`
      currently reports only "Library stubs not installed" for `pandas`
      (5 modules) and `scipy` (2 modules) -- confirmed by running it today
      -- which means every module importing either one has been silently
      *skipped* for real type errors this whole time, not just those two
      import lines. Add `pandas-stubs` and `scipy-stubs` to
      `requirements-dev.txt`, rerun `mypy` with them installed, and fix
      whatever it then reports for real (or narrow any unavoidable false
      positive with a targeted `# type: ignore[code]`, never a blanket
      one) -- continuing the project's existing "Static typing" work
      (which only had `synth.py`'s 5 errors to fix because pandas/scipy
      typing was never actually being checked) instead of leaving a blind
      spot mypy can't currently report on at all.
      - Pinned `pandas-stubs>=2.0` and `scipy-stubs>=1.10` (the same
        `>=`-style bound the rest of `requirements-dev.txt` uses) and
        installed them fresh today: pip resolved `pandas-stubs
        3.1.2.261202` and `scipy-stubs 1.18.1.3` against this
        environment's `pandas 3.0.5`/`scipy 1.18.1`, and also pulled in
        `numpy 2.6.0` (up from 2.5.3) as a transitive dependency -- ran
        the full test suite before committing specifically to check that
        upgrade (300 passed, same count as before).
      - This item's own premise ("only Library stubs not installed")
        undercounted what was actually silently skipped: re-running the
        exact command *before* touching stubs, fresh today, found 20
        errors in 11 files, not 7 "Library stubs not installed" lines --
        also 1 for `pytesseract` (a different, unrelated untyped import),
        1 for `streamlit` (`import-not-found` in `app.py`, since this
        environment didn't have it installed until this session), and 9
        *already-real* type errors in `profile_pipeline.py` and
        `validate.py`, reachable because this command (unlike the
        existing `mypy --ignore-missing-imports --follow-imports=silent
        nanometrix/` from the "Static typing" section) has no
        `--follow-imports=silent` to suppress errors in modules it only
        reaches indirectly (`validate.py` does `from profile_pipeline
        import ...` inside `exp_splitter_timing()`). Installed `streamlit`
        too (needed anyway for `tests/test_app_smoke.py` to collect, same
        as the previous item already found) so the command's own `app.py`
        target would resolve.
      - After installing `pandas-stubs`/`scipy-stubs`, all 7 "Library
        stubs not installed" lines and the `streamlit` line were gone, and
        of the 9 real errors found underneath them:
        - `profile_pipeline.py:145,159` -- `"Stats" has no attribute
          "stats"`: a genuine typeshed gap, not a real bug --
          `pstats.Stats.stats` is a real, documented, public attribute
          (set by `load_stats()`), just absent from mypy's bundled
          `pstats.pyi` (confirmed by reading that stub directly). Narrowed
          with `# type: ignore[attr-defined]` on each of the two lines
          that read it, each with a comment saying why, rather than a
          blanket per-file or per-module ignore.
        - `validate.py:119-121` -- `res.calibration.nm_per_px` used in a
          ternary guarded by `res.calibration.ok` (a property defined as
          `nm_per_px is not None and nm_per_px > 0`), the exact same
          "boolean implies not-None, but a type checker can't follow
          that" pattern `measure_particles()` already hit (see "Static
          typing" below). Fixed the same way: spelled `and
          res.calibration.nm_per_px is not None` into the condition
          itself, which changes nothing at runtime (the property already
          guarantees it) but gives the type checker the narrowing inline.
        - `validate.py:366-378` (`exp_splitter_timing()`) -- 7 of the 9
          errors, all from one root cause: its per-row `dict` literal
          includes `"seed": cfg.seed`, and `SynthConfig.seed` is typed
          `int | None` (the field's actual default), so mypy inferred the
          whole dict's value type as `int | float | None` -- which then
          made the *unrelated* arithmetic on `row["watershed_seconds"]`/
          `row["erosion_seconds"]` (always `float`, from `Stage.seconds`)
          fail to type-check, since a plain `dict[str, V]` has one value
          type for every key, not a per-key type. `_density_sweep_configs()`
          (the only caller feeding this loop) always passes an explicit
          `seed=200 + s`, never `None`, so added `assert cfg.seed is not
          None` (a real runtime check, not just a hint) right before the
          dict literal and an explicit `row: dict[str, int | float]`
          annotation, which narrows `cfg.seed` and stops the `None` from
          entering the dict's inferred type at all.
      - `mypy nanometrix/ cli.py app.py validate.py score_external.py` now
        reports exactly 1 error: the `pytesseract` one, which is out of
        this item's scope (no `pandas`/`scipy` stub involved) and isn't a
        false positive to silence -- checked `pip index versions` for
        both `types-pytesseract` and `pytesseract-stubs` and neither
        exists, so there is no stub package to add for it the way there
        was for `pandas`/`scipy`; it's exactly why the existing "Static
        typing" section already scopes its clean `mypy` run to
        `nanometrix/` with `--ignore-missing-imports`. Re-verified that
        existing command still reports "Success: no issues found in 10
        source files" after all of the above. Full suite: 300 passed.
- [x] `nanometrix.io.load_grayscale`'s own docstring says "16-bit micrographs
      are common", and its body has a whole non-`uint8` branch (min-max
      rescale to 0-255, plus an `"L"`/`"I;16"`/`"I"` mode check) to handle
      them -- but nothing in the suite ever exercised it: every test image is
      built as `Image.fromarray(np.uint8(...))`, and all five bundled
      `samples/*.png` are themselves ordinary 8-bit PNGs. Add
      `tests/test_io_bit_depth.py` covering what was previously silent:
      - A 16-bit grayscale TIFF (PIL mode `"I;16"`, `uint16`) rescales
        linearly and lands exactly on 0/255 at the extremes -- pinned
        against a hand-computed array, plus a separate monotonicity check
        (a strictly-increasing input must not produce an output that
        reorders) that doesn't depend on the exact formula.
      - A 32-bit integer TIFF (PIL mode `"I"`, `int32` -- distinct from
        `"I;16"` and reaches the same rescale branch through a different
        `img.mode` check) rescales the same way.
      - A perfectly flat (`hi == lo`) 16-bit image hits the code's explicit
        `hi > lo` guard rather than dividing by zero: turned warnings into
        errors around the call so a regression that removed the guard would
        fail the test loudly, not just produce a silent all-NaN image three
        steps downstream.
      - An RGB input (e.g. a colour screenshot of an instrument's live view)
        converts via luminance weights (~0.299R + 0.587G + 0.114B), not a
        plain channel average or a single-channel pick -- checked against a
        combination of R/G/B that makes those three wrong answers (150,
        100, 200) clearly distinguishable from the right one (~141).
      - End-to-end, not just at the array level: built a 16-bit TIFF that is
        an exact linear widening (`v16 = v8 * 257`) of a synthetic
        micrograph forced to span the full 0-255 range on two background
        pixels, confirmed `load_grayscale` recovers it byte-for-byte
        (`np.array_equal`, not a tolerance), and then ran the *actual*
        `analyze()` pipeline on both the original 8-bit array and the
        16-bit-sourced one, asserting identical particle count and
        per-particle `ecd_nm`/`circularity`/`solidity` -- not just that
        decoding looked right in isolation, but that it analyses the same.
      7 new tests, full suite now 307 (up from 300), all passing; also
      clean under this project's own `mypy --ignore-missing-imports
      --follow-imports=silent` check.

## New backlog items (found while closing out the above)

- [x] `load_grayscale` silently analysed only the first frame of a
      multi-page/multi-frame TIFF (confirmed directly: built a 2-frame TIFF
      with frame 0 mean 50 and frame 1 mean 200 via
      `Image.open(...).save(..., save_all=True, append_images=[...])`, and
      `load_grayscale` returned frame 0 with zero indication a second frame
      existed). Some instruments save a z-stack or multi-channel acquisition
      this way, so a user pointing NanoMetrix at one got a result for an
      arbitrary single frame with no warning at all. `load_grayscale` now
      checks `getattr(img, "n_frames", 1)` (PIL exposes `n_frames` for
      formats that support seeking, e.g. multi-page TIFF/GIF, and omits the
      attribute entirely for formats like PNG that don't -- the `getattr`
      default covers that case) right after the real decode, and raises a
      `ValueError` naming the file and frame count when it's greater than 1,
      the same way other unusable inputs are already rejected in this
      module, rather than silently picking one. `tests/test_io_multiframe.py`
      (5 new tests, full suite now 312) covers a 2-frame and a 5-frame TIFF
      (exact frame count in the message), plus two "must not false-positive"
      checks -- an ordinary single-page TIFF and a plain PNG (no `n_frames`
      attribute at all) -- both still load normally. Also clean under this
      project's own `mypy --ignore-missing-imports --follow-imports=silent`
      check. Documented in the README's "Input validation" section.
- [x] `score_external.py`'s `coco_to_label_image()` already decodes COCO
      polygon and uncompressed-RLE segmentations, but refuses *compressed*
      RLE (`counts` as a string) with a clear error pointing at
      `pycocotools`, which the README/CONTRIBUTING.md both note is "not a
      dependency of this project". `pycocotools` is on PyPI (not one of the
      research-data hosts this sandbox's network allowlist blocks), and its
      own `mask.encode`/`mask.decode` can build and round-trip a synthetic
      compressed-RLE fixture for tests without needing any real external
      dataset. Add it as an optional dependency (imported lazily, inside the
      function, not at module load) so compressed RLE decodes automatically
      when it's installed, and keep today's clear error as the fallback
      when it isn't -- so the recommended PSDI dataset (or any other COCO
      export using compressed RLE) works without a one-off adapter script
      the moment someone with network access to fetch it also has
      `pycocotools` installed.
      Confirmed `pycocotools` installs cleanly here (a prebuilt manylinux
      wheel, no compiler needed) before writing anything. Added
      `_compressed_rle_to_mask()`, which imports `pycocotools.mask` lazily
      inside the function (not at module load) and decodes a real
      `{"size": ..., "counts": <str>}` segmentation; `segmentation_to_mask()`
      now dispatches a `counts` string to it instead of raising immediately.
      When the import fails, it re-raises the exact same
      `NotImplementedError` (message reworded from "not installed (not a
      dependency)" to "not installed (an optional dependency)", now that it
      can be) as a fallback, not a regression -- pinned with the same
      `monkeypatch.setitem(sys.modules, "pycocotools", None)` trick already
      used in `tests/test_native_deps.py`/`test_cli_check.py` to simulate an
      uninstalled optional dependency without uninstalling a package the
      rest of the session needs. `pycocotools>=2.0` now in
      `requirements-dev.txt` (not `requirements.txt` -- it stays optional
      for actual users of this library), with a comment explaining it's
      there so the suite exercises the real decode path, not just the
      fallback. 4 new tests in `tests/test_score_external.py` (net +3 over
      the one replaced; full suite now 315): decoding a `pycocotools.mask.
      encode()`-built fixture back to the exact known mask, confirming the
      RLE's own `size` field (not the caller's `height`/`width` arguments)
      determines the decoded shape (mirroring the existing uncompressed-RLE
      test's same point), and one true end-to-end test through
      `coco_to_label_image()` mixing a compressed-RLE annotation with an
      ordinary polygon one in the same image.
      `mypy nanometrix/ cli.py app.py validate.py score_external.py`
      surfaced one new real error from this change: `pycocotools`' own
      stub types `decode()`'s argument as a private, `@type_check_only`
      `_EncodedRLE` TypedDict that can't be imported at runtime to annotate
      a variable with, and a plain `dict` bound to a variable first and
      *then* passed in is not assignable to it even with the identical
      shape. Fixed by passing the dict literal directly into
      `mask_utils.decode(...)` at the call site (TypedDict matching is
      structural for a literal mypy can check directly against the expected
      parameter type) -- no `# type: ignore` needed, since the shape was
      always correct. Also added `types-pycocotools` to
      `requirements-dev.txt` (unlike `pytesseract`'s gap, a real stub
      package exists for this one) so the plain, no-flags `mypy` command
      stays fully clean rather than gaining a new `import-untyped` line;
      confirmed it now reports only the pre-existing, already-documented
      `pytesseract` gap. Updated the README's "Real-micrograph scoring
      harness" and "Static typing" sections and CONTRIBUTING.md's harness
      walkthrough to describe the new behaviour instead of the old
      "deliberately not reimplemented" language.
- [ ] `nanometrix/__init__.py` defines `__version__ = "1.0.0"`, but nothing
      exposes it: `cli.py --help` has no `--version`, and there's no test
      pinning CLI/package version consistency. Add a standard `--version`
      flag to `cli.py` (printing `nanometrix.__version__` and exiting 0,
      argparse's usual `action="version"`) plus a regression test, so a bug
      report or a script can identify which NanoMetrix version produced a
      given output without reading source.
- [ ] Scale-bar calibration on real instrument status strips is still broken
      for 97 of 114 BAM images (see README, "First contact with real
      micrographs"). Known causes: the minimum bar width of 3% of image width
      rejects short bars at high magnification, and the label window can still
      catch neighbouring fields such as "Signal A". Fix against BAM, then
      measure on LNE/CEA, which must stay untouched until then.
- [ ] Warn when measured particles are not near-spherical. The tool reported
      an equivalent circular diameter for nanorods (aspect ratio p90 = 3.3)
      with no indication that the number is close to meaningless for that
      shape.
- [ ] Teach synth.py to draw a full-width instrument status strip carrying
      several labelled quantities (kV, mm, um, magnification) beside the
      scale bar, and bars drawn with end serifs. The generator's single
      clean plate is why none of this was caught before.

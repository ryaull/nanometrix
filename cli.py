#!/usr/bin/env python3
"""
NanoMetrix command line: analyse one micrograph or a whole folder.

Examples
--------
    python cli.py samples/sem_40nm.png --material Au
    python cli.py samples/ --outdir outputs --material Au --csv all.csv
    python cli.py samples/ --outdir outputs --output all.json --output-format json
    python cli.py samples/ --outdir outputs --summary batch_summary.csv
    python cli.py micrograph.tif --nm-per-px 0.37     # skip OCR
    python cli.py samples/ --confidence-threshold 0.6 # fail below 0.6 OCR confidence
    python cli.py samples/ --min-circularity 0.85     # fail below 0.85 mean circularity
    python cli.py samples/ --workers 4                # analyse a folder in parallel
    python cli.py samples/ --splitter erosion          # faster contact-splitter
    python cli.py --demo                              # generate and analyse
    python cli.py --check                             # is scale-bar OCR usable here?
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nanometrix import AnalysisResult, BULK_DENSITY_G_CM3, analyze  # noqa: E402
from nanometrix.contact_splitters import erosion_split         # noqa: E402
from nanometrix.io import load_grayscale                      # noqa: E402
from nanometrix.segmentation import SegmentationParams, SplitFn  # noqa: E402
from nanometrix.viz import (                                  # noqa: E402
    distribution_figure, overlay_figure, shape_figure,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# --splitter's choices -> the SegmentationParams.split_fn each one selects.
# "watershed" (the default) leaves split_fn at None, which segment() reads as
# "use its own built-in _split_watershed" -- so --splitter watershed (or no
# flag at all) is exactly the pre-existing behaviour, unchanged. "erosion"
# selects nanometrix.contact_splitters.erosion_split, the independent
# connected-components-plus-erosion splitter profile_pipeline.py's
# `--density-sweep` and validate.py's exp_splitter_timing() found is only a
# genuine win in the moderate-to-high packing-density band (roughly 45-65%
# coverage): slower than watershed below that, and -- despite still being
# fastest of all -- behind it on recall above roughly 65% (see the README's
# "Profiling the alternative splitter" section) -- until now only reachable
# by writing Python or through that profiling script, not from a real
# analysis run.
SPLITTER_SPLIT_FN: dict[str, SplitFn | None] = {
    "watershed": None,
    "erosion": erosion_split,
}


def load_image(path: Path) -> np.ndarray:
    return load_grayscale(path)


def analyse_one(path: Path, args, outdir: Path) -> tuple[pd.DataFrame, AnalysisResult]:
    image = load_image(path)
    params = SegmentationParams(
        polarity=args.polarity,
        min_area_px=args.min_area,
        split_touching=not args.no_split,
        exclude_border=not args.keep_border,
        split_fn=SPLITTER_SPLIT_FN[args.splitter],
    )
    result = analyze(
        image,
        nm_per_px=args.nm_per_px,
        params=params,
        refine_boundaries=args.refine,
        material=args.material,
        density_g_cm3=args.density,
    )

    print(f"\n=== {path.name} " + "=" * max(4, 58 - len(path.name)))
    print(result.report())

    stem = path.stem
    if not args.no_figures:
        outdir.mkdir(parents=True, exist_ok=True)
        f = overlay_figure(image, result.labels, result.diameters,
                           result.unit, title=f"Detected particles - {stem}")
        f.savefig(outdir / f"{stem}_overlay.png", dpi=150, bbox_inches="tight")
        g = distribution_figure(result.diameters, result.stats, result.unit)
        g.savefig(outdir / f"{stem}_distribution.png", dpi=150, bbox_inches="tight")
        h = shape_figure(result.particles)
        h.savefig(outdir / f"{stem}_shape.png", dpi=150, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close("all")

    df = result.particles.copy()
    if not df.empty:
        df.insert(0, "image", path.name)
        if result.calibration.ok:
            df["nm_per_px"] = result.calibration.nm_per_px
    if not args.no_figures:
        (outdir / f"{stem}_report.txt").write_text(result.report())
    return df, result


def image_summary_row(name: str, result: AnalysisResult) -> dict:
    """One combined-summary row for `name`: particle count, calibration, size
    statistics and mean shape descriptors -- everything `result.report()`
    prints for a single image, flattened to one row so a batch run over a
    folder produces one small table instead of requiring the full
    per-particle `--output` CSV to be grouped by `image` and re-aggregated.
    """
    row: dict = {
        "image": name,
        "n_particles": result.n_particles,
        "unit": result.unit,
        "calibration_ok": result.calibration.ok,
        "calibration_source": result.calibration.source,
        "nm_per_px": result.calibration.nm_per_px,
        "calibration_confidence": result.calibration.confidence,
    }
    if result.stats is not None:
        stats = result.stats.to_dict()
        # "unit" is already set above from result.unit (same value); keep
        # every other SizeStats field (mean/median/d10/d50/d90/span/PDI/
        # SSA/...) verbatim rather than hand-picking a subset.
        row.update({k: v for k, v in stats.items() if k != "unit"})
    if result.shape:
        row["mean_circularity"] = result.shape.get("circularity")
        row["mean_aspect_ratio"] = result.shape.get("aspect_ratio")
        row["mean_solidity"] = result.shape.get("solidity")
    row["n_warnings"] = len(result.warnings)
    row["warnings"] = "; ".join(result.warnings)
    row["error"] = ""
    return row


def error_summary_row(name: str, error: str) -> dict:
    """Summary row for an image that raised instead of analysing -- keeps it
    visible in the combined --summary table (with n_particles=0 and the
    message) instead of only ever appearing as a stderr line, like the
    --output per-particle table already drops it silently.
    """
    return {"image": name, "n_particles": 0, "error": error}


def _process_sequential(
    files: list[Path], args, outdir: Path,
) -> tuple[list[pd.DataFrame], list[dict], bool]:
    """Analyse `files` one at a time in this process.

    An unreadable or corrupt image shouldn't take the whole batch down:
    report it clearly, skip it, and keep analysing the rest. Returns
    (per-image particle frames, per-image summary rows, whether anything
    worth a non-zero exit happened) in the same order as `files`.
    """
    frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    had_error = False
    for p in files:
        try:
            df, result = analyse_one(p, args, outdir)
            frames.append(df)
            summary_rows.append(image_summary_row(p.name, result))
            warning = low_confidence_warning(p.name, result,
                                             args.confidence_threshold)
            if warning:
                print(warning, file=sys.stderr)
                had_error = True
            quality_warning = low_circularity_warning(p.name, result,
                                                       args.min_circularity)
            if quality_warning:
                print(quality_warning, file=sys.stderr)
                had_error = True
        except ValueError as exc:
            print(f"skipping {p.name}: {exc}", file=sys.stderr)
            had_error = True
            summary_rows.append(error_summary_row(p.name, str(exc)))
    return frames, summary_rows, had_error


def _process_parallel(
    files: list[Path], args, outdir: Path, workers: int,
) -> tuple[list[pd.DataFrame], list[dict], bool]:
    """Same contract as `_process_sequential`, but each image is analysed in
    its own worker process via `ProcessPoolExecutor`.

    Each image's analysis (OCR, segmentation, measurement, figure saving) is
    already independent of every other image's, so this is a plain
    embarrassingly-parallel map over `files` -- the only shared state is the
    filesystem (each image writes its own `{stem}_*.png`/`.txt` under
    `outdir`, so concurrent writes never collide).

    Submits all files up front and then resolves futures in `files` order
    (not completion order), so the returned frames/summary rows line up with
    `files` exactly like the sequential path -- callers and tests that
    depend on row order see identical results either way, only faster.
    """
    frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    had_error = False
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(analyse_one, p, args, outdir) for p in files]
        for p, future in zip(files, futures):
            try:
                df, result = future.result()
                frames.append(df)
                summary_rows.append(image_summary_row(p.name, result))
                warning = low_confidence_warning(p.name, result,
                                                 args.confidence_threshold)
                if warning:
                    print(warning, file=sys.stderr)
                    had_error = True
                quality_warning = low_circularity_warning(p.name, result,
                                                           args.min_circularity)
                if quality_warning:
                    print(quality_warning, file=sys.stderr)
                    had_error = True
            except ValueError as exc:
                print(f"skipping {p.name}: {exc}", file=sys.stderr)
                had_error = True
                summary_rows.append(error_summary_row(p.name, str(exc)))
    return frames, summary_rows, had_error


def low_confidence_warning(name: str, result: AnalysisResult,
                           threshold: float | None) -> str | None:
    """Return a stderr-ready message if `name`'s scale-bar OCR confidence is
    below the user-supplied --confidence-threshold, else None.

    This is a separate, user-controlled bar on top of the pipeline's own
    fixed low-confidence warning at 0.45 (see `analyze()`'s docstring) --
    that one still fires regardless of whether this flag is passed, or what
    it is set to. `--confidence-threshold` lets a caller who needs a
    stricter (or looser) bar than 0.45 get a reportable, scriptable failure
    (non-zero exit) at the bar *they* choose, instead of only a warning line
    buried in `result.report()`.

    Only an OCR-sourced calibration carries a meaningful confidence:
    `--nm-per-px` (manual calibration) is trusted outright and fixed at
    confidence 1.0, and a scale bar that could not be read at all is already
    covered by its own unconditional warning from `analyze()`.
    """
    if threshold is None:
        return None
    cal = result.calibration
    if cal.source != "ocr":
        return None
    if cal.confidence >= threshold:
        return None
    return (f"{name}: scale-bar OCR confidence {cal.confidence:.2f} is below "
            f"--confidence-threshold {threshold:.2f} "
            f"(read '{cal.label_text}')")


def low_circularity_warning(name: str, result: AnalysisResult,
                            min_circularity: float | None) -> str | None:
    """Return a stderr-ready message if `name`'s mean particle circularity is
    below the user-supplied --min-circularity, else None.

    Mirrors `low_confidence_warning()`'s "report it, keep analysing the
    rest, fail at the end" pattern, but for segmentation/shape quality
    rather than scale-bar OCR: `analyze()` already carries a *fixed*
    low-circularity warning at 0.80 (see `pipeline.py`), surfaced only as a
    line inside `result.report()`/`result.warnings` -- not scriptable, and
    not adjustable by the caller. A low mean circularity is the main
    symptom of touching particles that were not fully separated (an unsplit
    clump measures as one large, non-circular blob), so this gives a CI run
    or a batch job the same kind of user-chosen, exit-code-backed bar for
    "did segmentation actually work on this image" that
    `--confidence-threshold` already gives for calibration.

    Only an image with at least one measured particle has a mean
    circularity to compare -- an image where every region was rejected
    already gets its own unconditional "No particles survived..." warning
    from `analyze()`, so there is nothing for --min-circularity to add
    there.
    """
    if min_circularity is None:
        return None
    circularity = result.shape.get("circularity")
    if circularity is None:
        return None
    if circularity >= min_circularity:
        return None
    seg = result.segmentation
    return (f"{name}: mean particle circularity {circularity:.2f} is below "
            f"--min-circularity {min_circularity:.2f} "
            f"({seg.n_shape_rejected} rejected on size/shape, "
            f"{result.n_particles} kept)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Automated nanoparticle size and shape analysis "
                    "from electron micrographs.")
    ap.add_argument("path", nargs="?", help="image file or folder of images")
    ap.add_argument("--demo", action="store_true",
                    help="generate a synthetic micrograph and analyse it")
    ap.add_argument("--check", action="store_true",
                    help="report whether scale-bar OCR (pytesseract + the "
                         "Tesseract binary) is actually usable, then exit "
                         "without analysing any image or requiring a path")
    ap.add_argument("--outdir", default="outputs", help="where figures go")
    ap.add_argument("--csv", "--output", dest="output", default=None,
                    help="write the combined per-particle table to this path "
                         "(format set by --output-format, else guessed from "
                         "the extension, defaulting to CSV)")
    ap.add_argument("--output-format", default=None, choices=["csv", "json"],
                    help="file format for --csv/--output, overriding "
                         "whatever its extension would imply")
    ap.add_argument("--summary", default=None,
                    help="write one combined row per image (particle count, "
                         "calibration, size/shape statistics) to this CSV "
                         "path -- most useful when analysing a folder")
    ap.add_argument("--nm-per-px", type=float, default=None,
                    help="supply calibration instead of reading the scale bar")
    ap.add_argument("--confidence-threshold", type=float, default=None,
                    metavar="0-1",
                    help="warn, and make the run exit non-zero, when an "
                         "image's scale-bar OCR confidence falls below this "
                         "value; unset by default (the pipeline's own fixed "
                         "low-confidence warning at 0.45 applies either way)")
    ap.add_argument("--min-circularity", type=float, default=None,
                    metavar="0-1",
                    help="warn, and make the run exit non-zero, when an "
                         "image's mean particle circularity falls below "
                         "this value -- usually a sign that touching "
                         "particles were not fully separated; unset by "
                         "default (the pipeline's own fixed warning at "
                         "0.80 applies either way)")
    ap.add_argument("--material", default=None,
                    choices=sorted(BULK_DENSITY_G_CM3),
                    help="material, used for the specific-surface-area estimate")
    ap.add_argument("--density", type=float, default=None,
                    help="bulk density in g/cm3, overrides --material")
    ap.add_argument("--polarity", default="auto",
                    choices=["auto", "bright", "dark"])
    ap.add_argument("--min-area", type=int, default=40,
                    help="smallest accepted particle, in pixels")
    ap.add_argument("--no-split", action="store_true",
                    help="skip watershed separation of touching particles")
    ap.add_argument("--splitter", default="watershed",
                    choices=list(SPLITTER_SPLIT_FN),
                    help="contact-splitting strategy for touching particles: "
                         "'watershed' (default) is segmentation.py's own "
                         "built-in splitter; 'erosion' selects "
                         "nanometrix.contact_splitters.erosion_split, a "
                         "simpler alternative that is actually faster (and "
                         "still competitive on recall) only in the "
                         "moderate-to-high packing-density band, roughly "
                         "45-65%% coverage -- slower than watershed on "
                         "sparser images and behind it on recall above ~65%% "
                         "(see the README's 'Profiling the alternative "
                         "splitter' section) -- ignored when --no-split is "
                         "given")
    ap.add_argument("--keep-border", action="store_true",
                    help="keep particles clipped by the frame (biases sizes low)")
    ap.add_argument("--refine", action="store_true",
                    help="re-cut boundaries at each particle's half-maximum")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="analyse up to this many images at once, in "
                         "separate processes (default: 1, sequential); "
                         "only applies in folder/multi-file mode, since "
                         "each image's analysis is independent")
    args = ap.parse_args(argv)

    if args.check:
        from nanometrix.calibration import check_tesseract
        result = check_tesseract()
        print(result.detail)
        if not result.ok:
            print(f"fix: {result.fix}", file=sys.stderr)
            print("NanoMetrix will still run without it -- scale-bar OCR "
                  "just fails on every image (falling back to pixel sizes "
                  "with a warning) instead of reading nanometres.",
                  file=sys.stderr)
            return 1
        return 0

    if args.confidence_threshold is not None and not (0.0 <= args.confidence_threshold <= 1.0):
        ap.error("--confidence-threshold must be between 0.0 and 1.0")
    if args.min_circularity is not None and not (0.0 <= args.min_circularity <= 1.0):
        ap.error("--min-circularity must be between 0.0 and 1.0")
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    outdir = Path(args.outdir)
    had_error = False

    if args.demo:
        from nanometrix import SynthConfig, generate
        outdir.mkdir(parents=True, exist_ok=True)
        demo = outdir / "demo_micrograph.png"
        r = generate(SynthConfig(seed=7, modality="SEM",
                                 median_diameter_nm=40, nm_per_px=0.5,
                                 n_particles=70))
        Image.fromarray(r.image).save(demo)
        print(f"Synthetic micrograph written to {demo}")
        print(f"Ground truth: {len(r.diameters_complete_nm)} complete particles, "
              f"true D50 = {np.median(r.diameters_complete_nm):.2f} nm")
        demo_df, demo_result = analyse_one(demo, args, outdir)
        frames = [demo_df]
        summary_rows = [image_summary_row(demo.name, demo_result)]
        warning = low_confidence_warning(demo.name, demo_result,
                                         args.confidence_threshold)
        if warning:
            print(warning, file=sys.stderr)
            had_error = True
        quality_warning = low_circularity_warning(demo.name, demo_result,
                                                   args.min_circularity)
        if quality_warning:
            print(quality_warning, file=sys.stderr)
            had_error = True
    else:
        if not args.path:
            ap.error("give an image or folder, or use --demo")
        target = Path(args.path)
        if target.is_dir():
            files = sorted(p for p in target.iterdir()
                           if p.suffix.lower() in IMAGE_SUFFIXES
                           and not p.name.startswith("_"))
            if not files:
                print(f"no images found in {target}", file=sys.stderr)
                return 1
        elif target.is_file():
            files = [target]
        else:
            print(f"not found: {target}", file=sys.stderr)
            return 1

        # An unreadable or corrupt image shouldn't take the whole batch
        # down: report it clearly, skip it, and keep analysing the rest.
        # --workers > 1 only pays off with more than one file to spread
        # across processes; otherwise a single file just runs in-process.
        if args.workers > 1 and len(files) > 1:
            frames, summary_rows, batch_had_error = _process_parallel(
                files, args, outdir, args.workers)
        else:
            frames, summary_rows, batch_had_error = _process_sequential(
                files, args, outdir)
        had_error = had_error or batch_had_error

    if args.summary and summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_path, index=False)
        print(f"{len(summary_df)} image summaries written to {summary_path}")

    frames = [f for f in frames if not f.empty]
    if args.output and frames:
        allp = pd.concat(frames, ignore_index=True)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = args.output_format or (
            "json" if out_path.suffix.lower() == ".json" else "csv"
        )
        if fmt == "json":
            allp.to_json(out_path, orient="records", indent=2)
        else:
            allp.to_csv(out_path, index=False)
        print(f"\n{len(allp)} particles written to {out_path} ({fmt})")
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())

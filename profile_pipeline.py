"""
Profile nanometrix.pipeline.analyze() on a large synthetic micrograph, broken
down by pipeline stage.

Why this script exists
-----------------------
BACKLOG.md asks, before adding any tile-based parallelism for a single very
high-resolution image (as opposed to cli.py's existing `--workers`, which
only parallelises *across* images in a batch): find out where the time in a
large image's analysis actually goes. Tiling only pays off for a stage that
is both (a) actually the bottleneck and (b) safe to cut into independent
pieces -- and the one stage every intuition points at first, the watershed
contact-splitter, fails (b): a touching pair that straddles a tile boundary
would be cut as two separate blobs by a naive per-tile watershed, silently
reintroducing exactly the touching-particle sizing bias this tool exists to
avoid (see segmentation.py's module docstring). So this script measures (a)
for real, on a representative large, densely-packed image, instead of
guessing.

Method
------
cProfile profiles the whole `analyze()` call, then the stage breakdown below
reads call-graph data straight out of `pstats.Stats` -- specifically, each
function's `callers` attribution (the same data `pstats`' interactive
`print_callees()` shows) -- to attribute time to the function that actually
spent it, even where two different stages call the same leaf function
(`segmentation.segment()`'s own shape/border rejection loop and
`metrics.measure_particles()` both used to independently call `reg.solidity`,
for instance; this distinguishes the two call sites instead of merging them).

This script's own numbers are what found that duplicate `reg.solidity` call
in the first place (see the README's "Solidity/Feret caching" subsection and
"Large-image profiling" below) -- and, since fixing it, `segment()`'s own
rejection-filter loop now *also* calls `reg.feret_diameter_max` directly (to
build `SegmentationResult.feret_max_px_by_label`, so
`metrics.measure_particles()` can skip rebuilding the same particle's convex
hull a second time). That call is attributed to "Shape/border rejection
filtering" below alongside `reg.solidity`, same as it would be for any other
direct callee of `segment()` -- leaving it out would silently misattribute
its cost to "Other", exactly the kind of attribution drift this script's own
`tests/test_profile_pipeline.py` exists to catch.

This is an investigative tool, not library code: it reaches into
`nanometrix.segmentation`'s private helpers (`_preprocess`,
`_estimate_radius_px`, `_split_watershed`) purely as *labels* to classify
cProfile's call graph by pipeline stage. It never calls them directly and
does not duplicate their logic -- `analyze()`/`segment()` run exactly as
they do in production; profiling only observes which already-running
function each measured second was spent in.

Usage
-----
    python profile_pipeline.py
    python profile_pipeline.py --width 6000 --height 4000 --n-particles 1800
    python profile_pipeline.py --repeats 3 --seed 2
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from dataclasses import dataclass

import nanometrix.calibration as calibration_module
import nanometrix.metrics as metrics_module
import nanometrix.pipeline as pipeline_module
import nanometrix.segmentation as segmentation_module
from nanometrix.pipeline import analyze
from nanometrix.synth import SynthConfig, generate

StatsKey = tuple[str, int, str]
CalleeTotals = dict[StatsKey, tuple[int, int, float, float]]


def _key_for(stats: pstats.Stats, module, funcname: str) -> StatsKey | None:
    """The `pstats.Stats.stats` key for `funcname` as defined in `module`."""
    filename = module.__file__
    for key in stats.stats:
        if key[0] == filename and key[2] == funcname:
            return key
    return None


def _direct_callees(stats: pstats.Stats, caller_key: StatsKey | None) -> CalleeTotals:
    """{callee_key: (callcount, reccallcount, tottime, cumtime)} for every
    function `caller_key` called directly (at any recursion depth under that
    one call site), read off each callee's own `callers` attribution.
    """
    out: CalleeTotals = {}
    if caller_key is None:
        return out
    for key, (_cc, _nc, _tt, _ct, callers) in stats.stats.items():
        if caller_key in callers:
            out[key] = callers[caller_key]
    return out


def _sum_matching(
    callees: CalleeTotals, filename_substr: str, funcnames: set[str]
) -> tuple[int, float]:
    """Total (ncalls, cumtime) across callee entries whose function name is
    in `funcnames` and whose file path contains `filename_substr`.
    """
    ncalls = 0
    cumtime = 0.0
    for (filename, _lineno, funcname), (_cc, nc, _tt, ct) in callees.items():
        if funcname in funcnames and filename_substr in filename:
            ncalls += nc
            cumtime += ct
    return ncalls, cumtime


@dataclass
class Stage:
    label: str
    seconds: float


def profile_once(image, nm_per_px: float | None) -> tuple[float, list[Stage]]:
    """Run analyze() once under cProfile and return (wall_seconds, stages)."""
    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    analyze(image, nm_per_px=nm_per_px)
    profiler.disable()
    wall = time.perf_counter() - t0

    stats = pstats.Stats(profiler)

    analyze_key = _key_for(stats, pipeline_module, "analyze")
    top = _direct_callees(stats, analyze_key)

    segment_key = _key_for(stats, segmentation_module, "segment")
    seg = _direct_callees(stats, segment_key)

    def top_time(funcname: str) -> float:
        return _sum_matching(top, "nanometrix", {funcname})[1]

    def seg_time(filename_substr: str, funcnames: set[str]) -> float:
        return _sum_matching(seg, filename_substr, funcnames)[1]

    stages = [
        Stage("Scale-bar calibration (OCR)", top_time("calibrate")),
        Stage(
            "Preprocessing (CLAHE + denoise + threshold + morphology)",
            seg_time("nanometrix", {"_preprocess", "threshold", "morphologyEx"})
            + seg_time("scipy", {"binary_fill_holes"}),
        ),
        Stage("Polarity detection", seg_time("nanometrix", {"detect_polarity"})),
        Stage(
            "Contact splitting (distance transform + watershed)",
            seg_time("nanometrix", {"_estimate_radius_px", "_split_watershed"}),
        ),
        Stage(
            "Shape/border rejection filtering (segment()'s own regionprops pass)",
            seg_time(
                "skimage/measure/_regionprops",
                {
                    "solidity", "bbox", "regionprops", "wrapper",
                    "area_convex", "image_convex",
                    # segment() now also computes Feret here (cached onto
                    # SegmentationResult.feret_max_px_by_label), a direct
                    # callee of segment() exactly like "solidity" above --
                    # see the module docstring's "Method" section.
                    "feret_diameter_max",
                },
            ),
        ),
        Stage(
            "Per-particle measurement (measure_particles())",
            top_time("measure_particles"),
        ),
        Stage(
            "Population statistics (summarize_sizes())",
            top_time("summarize_sizes"),
        ),
        Stage(
            "Boundary refinement (refine_half_max(), off by default)",
            top_time("refine_half_max"),
        ),
    ]
    accounted = sum(s.seconds for s in stages)
    stages.append(Stage("Other / pipeline + cProfile overhead", max(wall - accounted, 0.0)))
    return wall, stages


def _print_report(width, height, n_particles, seeds, walls, stage_rows):
    n_runs = len(walls)
    mean_wall = sum(walls) / n_runs

    print(f"Image size        : {width} x {height} px ({width * height / 1e6:.1f} MP)")
    print(f"Particles placed  : {n_particles}")
    print(f"Repeats (seeds)   : {seeds}")
    print(f"Mean wall time    : {mean_wall:.3f} s  (per-run: "
          + ", ".join(f"{w:.3f}s" for w in walls) + ")")
    print()
    print(f"{'Stage':<70} {'seconds':>9} {'% of total':>11}")
    print("-" * 92)

    labels = [s.label for s in stage_rows[0]]
    for i, label in enumerate(labels):
        mean_secs = sum(run[i].seconds for run in stage_rows) / n_runs
        pct = 100.0 * mean_secs / mean_wall if mean_wall > 0 else 0.0
        print(f"{label:<70} {mean_secs:>9.3f} {pct:>10.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--width", type=int, default=4096,
                     help="synthetic image width in px (default: 4096, a "
                          "representative 'very high resolution' micrograph)")
    ap.add_argument("--height", type=int, default=3072,
                     help="synthetic image height in px (default: 3072)")
    ap.add_argument("--n-particles", type=int, default=1100,
                     help="particles placed, chosen dense enough to force "
                          "many real watershed splits (default: 1100)")
    ap.add_argument("--modality", choices=["SEM", "TEM"], default="SEM")
    ap.add_argument("--seed", type=int, default=0, help="first seed used")
    ap.add_argument("--repeats", type=int, default=1,
                     help="profile this many seeds (seed, seed+1, ...) and "
                          "report the mean, to smooth out run-to-run noise")
    args = ap.parse_args()

    walls: list[float] = []
    stage_rows: list[list[Stage]] = []
    n_placed = None

    for i in range(args.repeats):
        seed = args.seed + i
        cfg = SynthConfig(
            width=args.width, height=args.height, n_particles=args.n_particles,
            modality=args.modality, seed=seed, draw_scale_bar=True,
        )
        res = generate(cfg)
        n_placed = res.n_placed
        wall, stages = profile_once(res.image, nm_per_px=res.nm_per_px)
        walls.append(wall)
        stage_rows.append(stages)
        print(f"[seed {seed}] analyze() wall time: {wall:.3f} s "
              f"({n_placed} particles placed)")

    print()
    _print_report(
        args.width, args.height, n_placed,
        f"{args.seed}..{args.seed + args.repeats - 1}" if args.repeats > 1 else args.seed,
        walls, stage_rows,
    )


if __name__ == "__main__":
    main()

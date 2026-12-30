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

Comparing contact-splitters
----------------------------
`segmentation.py`'s `segment()` calls whichever contact-splitting function
`SegmentationParams.split_fn` names (`None`, the default, means its own
built-in `_split_watershed`; see "External boundary-detection seam" in the
README) as a *direct* callee, so the "Contact splitting" stage below does not
hard-code `_split_watershed` -- it reads the active split function's own
`__name__` off the `SegmentationParams` passed into `profile_once()` and
matches on that instead. That is what lets `--splitter erosion` profile
`nanometrix.contact_splitters.erosion_split` (an independent
connected-components-plus-erosion splitter that lives outside this module
entirely and was, until now, never timed) through the exact same attribution
logic, and what lets `--compare-splitters` run both on identical seeded
images -- same `SegmentationParams` apart from `split_fn` -- and print their
contact-splitting times side by side.

`--compare-splitters` only ever measures one packing density (whatever
`--n-particles` is set to), so it cannot tell a genuine, general speed
advantage apart from an artefact of that one image. `--density-sweep N1 N2
...` runs the same comparison once per listed `--n-particles` value and
finishes with a table of how the erosion/watershed ratio moves across them
-- see the README's "Profiling the alternative splitter" section for what
that sweep actually found (the ~45% speed advantage does not hold at low
density; it reverses).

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

    # Profile the alternative contact-splitter instead of the watershed
    # default (nanometrix/contact_splitters.py's erosion_split):
    python profile_pipeline.py --splitter erosion

    # Run both splitters on the same seeded image(s) and print a
    # side-by-side contact-splitting-time comparison:
    python profile_pipeline.py --compare-splitters

    # Does that comparison's ~45% speed advantage hold at other packing
    # densities, or is it an artefact of the single (dense, default)
    # 1,100-particle image --compare-splitters measures? Sweep --n-particles
    # across a few densities and report how the ratio moves:
    python profile_pipeline.py --density-sweep 150 400 700 1100 1700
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
from nanometrix.contact_splitters import erosion_split
from nanometrix.pipeline import analyze
from nanometrix.segmentation import SegmentationParams
from nanometrix.synth import SynthConfig, generate

StatsKey = tuple[str, int, str]
CalleeTotals = dict[StatsKey, tuple[int, int, float, float]]

# --splitter's choices, in the order they are printed by --compare-splitters
# (watershed first, as the existing default/baseline). Each value is what to
# pass as analyze()'s `params=` to select that splitter; `None` leaves
# SegmentationParams at its own default (split_fn=None -> segmentation.py's
# built-in `_split_watershed`), matching every previous call in this script
# before --splitter existed. "erosion" is the one new entry: same
# SegmentationParams in every other respect, only `split_fn` differs, so the
# splitter is the only variable between the two -- the same isolation
# validate.py's exp_boundary_detector_erosion() already uses for accuracy.
SPLITTER_PARAMS: dict[str, SegmentationParams | None] = {
    "watershed": None,
    "erosion": SegmentationParams(split_fn=erosion_split),
}

# Raw __name__ of the split function (what actually shows up as a direct
# callee of segment() in the cProfile call graph) -> a short, readable label
# for stage names and the --compare-splitters table. "watershed" here
# reproduces this script's original, pre-`--splitter` stage label exactly,
# so the default (--splitter watershed / no flag at all) is unchanged.
_SPLIT_FN_DISPLAY_NAMES = {
    "_split_watershed": "watershed",
    "erosion_split": "erosion",
}


def _key_for(stats: pstats.Stats, module, funcname: str) -> StatsKey | None:
    """The `pstats.Stats.stats` key for `funcname` as defined in `module`."""
    filename = module.__file__
    # `pstats.Stats.stats` is a real, documented, public attribute (set by
    # `load_stats()`/the stdlib profilers' `create_stats()`) -- just one
    # typeshed's bundled `pstats.pyi` doesn't declare, so this is a stub gap,
    # not a real type error.
    for key in stats.stats:  # type: ignore[attr-defined]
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
    # Same typeshed stub gap as `_key_for()` above: `.stats` is real at
    # runtime, just undeclared in `pstats.pyi`.
    for key, (_cc, _nc, _tt, _ct, callers) in stats.stats.items():  # type: ignore[attr-defined]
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


def profile_once(
    image, nm_per_px: float | None, params: SegmentationParams | None = None
) -> tuple[float, list[Stage]]:
    """Run analyze() once under cProfile and return (wall_seconds, stages).

    `params` is passed straight through to `analyze(params=...)`, so it also
    selects which contact-splitting function `segment()` calls
    (`SegmentationParams.split_fn`; see `SPLITTER_PARAMS` above). The
    "Contact splitting" stage below attributes time by that function's own
    `__name__` rather than hard-coding `_split_watershed`, so this works
    unchanged for `erosion_split` -- or any future `SplitFn` -- not just the
    watershed default.
    """
    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    analyze(image, nm_per_px=nm_per_px, params=params)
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

    # The split function segment() actually called for this run: whatever
    # params.split_fn names, or segmentation.py's own built-in default when
    # it is left at None (the same resolution segment() itself does).
    split_fn = (params.split_fn if params is not None else None)
    split_fn = split_fn or segmentation_module._split_watershed
    split_funcname = split_fn.__name__
    split_display = _SPLIT_FN_DISPLAY_NAMES.get(split_funcname, split_funcname)

    stages = [
        Stage("Scale-bar calibration (OCR)", top_time("calibrate")),
        Stage(
            "Preprocessing (CLAHE + denoise + threshold + morphology)",
            seg_time("nanometrix", {"_preprocess", "threshold", "morphologyEx"})
            + seg_time("scipy", {"binary_fill_holes"}),
        ),
        Stage("Polarity detection", seg_time("nanometrix", {"detect_polarity"})),
        Stage(
            f"Contact splitting (distance transform + {split_display})",
            seg_time("nanometrix", {"_estimate_radius_px", split_funcname}),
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


def _mean_stage_seconds(stage_rows: list[list[Stage]], label_substr: str) -> float:
    """Mean seconds, across repeats, of the one stage per run whose label
    contains `label_substr`. Used by `_print_comparison()` to pull out
    "Contact splitting" regardless of which splitter's display name is
    baked into that run's stage label (`profile_once()` makes it unique
    within one run's stage list; see its docstring).
    """
    n_runs = len(stage_rows)
    total = 0.0
    for stages in stage_rows:
        matches = [s.seconds for s in stages if label_substr in s.label]
        assert len(matches) == 1, (
            f"expected exactly one stage label containing {label_substr!r}, "
            f"found {len(matches)}: {[s.label for s in stages]}"
        )
        total += matches[0]
    return total / n_runs


def _print_report(width, height, n_particles, seeds, walls, stage_rows, splitter=None):
    n_runs = len(walls)
    mean_wall = sum(walls) / n_runs

    if splitter is not None:
        print(f"Splitter          : {splitter}")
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


def _print_comparison(
    results: dict[str, tuple[list[float], list[list[Stage]], int | None]],
) -> None:
    """Side-by-side contact-splitting time, watershed vs. erosion, on the
    same seeded image(s) -- the comparison BACKLOG.md asked for, now that
    both have been profiled through the identical harness above (same
    SynthConfig per seed, same SegmentationParams apart from split_fn, so
    the splitter is the only thing that can differ between the two rows).
    """
    print("=" * 92)
    print("SPLITTER COMPARISON (same seeded image(s), only split_fn differs)")
    print("=" * 92)
    print(f"{'Splitter':<12} {'contact splitting (s)':>24} "
          f"{'analyze() total (s)':>22} {'% of total':>12}")
    print("-" * 92)

    means: dict[str, tuple[float, float]] = {}
    for splitter, (walls, stage_rows, _n) in results.items():
        mean_wall = sum(walls) / len(walls)
        mean_split = _mean_stage_seconds(stage_rows, "Contact splitting")
        means[splitter] = (mean_split, mean_wall)
        pct = 100.0 * mean_split / mean_wall if mean_wall > 0 else 0.0
        print(f"{splitter:<12} {mean_split:>24.3f} {mean_wall:>22.3f} {pct:>11.1f}%")

    if "watershed" in means and "erosion" in means and means["watershed"][0] > 0:
        w_split, _ = means["watershed"]
        e_split, _ = means["erosion"]
        ratio = e_split / w_split
        verb = "faster" if ratio < 1 else "slower"
        print(f"\nerosion_split's contact-splitting time is {ratio:.2f}x "
              f"watershed's ({verb}, {abs(ratio - 1) * 100:.1f}% "
              f"{'less' if ratio < 1 else 'more'} time spent splitting contacts).")


def _profile_repeats(
    args, splitter: str, n_particles: int | None = None,
) -> tuple[list[float], list[list[Stage]], int | None, float]:
    """Run `args.repeats` profiled analyze() calls (seeds args.seed,
    args.seed+1, ...) using the SegmentationParams that selects `splitter`
    (a SPLITTER_PARAMS key), printing one line per seed as it completes.

    `n_particles` overrides `args.n_particles` when given, without mutating
    `args` itself -- this is what lets `--density-sweep` call this once per
    requested density. The fourth return value is the mean, across repeats,
    of `SynthResult.coverage` (actual areal coverage, not just the particle
    count fed into `SynthConfig`) -- `--density-sweep`'s summary table keys
    its rows on this, the same quantity `validate.py`'s own density sweep
    and the README's packing-density tables use, since two images with the
    same `n_particles` can differ in coverage (particle size is drawn from a
    log-normal, not fixed) while two with the same coverage are genuinely
    comparable.
    """
    params = SPLITTER_PARAMS[splitter]
    n_particles = args.n_particles if n_particles is None else n_particles
    walls: list[float] = []
    stage_rows: list[list[Stage]] = []
    coverages: list[float] = []
    n_placed = None

    for i in range(args.repeats):
        seed = args.seed + i
        cfg = SynthConfig(
            width=args.width, height=args.height, n_particles=n_particles,
            modality=args.modality, seed=seed, draw_scale_bar=True,
        )
        res = generate(cfg)
        n_placed = res.n_placed
        coverages.append(res.coverage)
        wall, stages = profile_once(res.image, nm_per_px=res.nm_per_px, params=params)
        walls.append(wall)
        stage_rows.append(stages)
        print(f"[{splitter}] [seed {seed}] analyze() wall time: {wall:.3f} s "
              f"({n_placed} particles placed)")

    mean_coverage = sum(coverages) / len(coverages) if coverages else float("nan")
    return walls, stage_rows, n_placed, mean_coverage


def _run_density_sweep(args) -> None:
    """`--density-sweep`: run the full `--compare-splitters` comparison once
    per requested `--n-particles` value, then print a summary table of how
    the erosion/watershed contact-splitting speed ratio moves across them.

    Each density gets the same per-density report `--compare-splitters`
    already prints (so the absolute numbers behind the summary row are
    still there to check), followed by the sweep table itself.
    """
    seeds_desc = (f"{args.seed}..{args.seed + args.repeats - 1}"
                  if args.repeats > 1 else args.seed)

    # (n_particles, mean coverage, {splitter: mean contact-splitting seconds})
    sweep_rows: list[tuple[int, float, dict[str, float]]] = []

    for n_particles in args.density_sweep:
        print("=" * 92)
        print(f"DENSITY: --n-particles {n_particles}")
        print("=" * 92)

        results: dict[str, tuple[list[float], list[list[Stage]], int | None]] = {}
        coverage_by_splitter: dict[str, float] = {}
        for splitter in SPLITTER_PARAMS:
            walls, stage_rows, n_placed, mean_coverage = _profile_repeats(
                args, splitter, n_particles=n_particles,
            )
            results[splitter] = (walls, stage_rows, n_placed)
            coverage_by_splitter[splitter] = mean_coverage
            print()
            _print_report(
                args.width, args.height, n_placed, seeds_desc, walls,
                stage_rows, splitter=splitter,
            )
            print()

        _print_comparison(results)
        print()

        split_seconds = {
            splitter: _mean_stage_seconds(stage_rows, "Contact splitting")
            for splitter, (_walls, stage_rows, _n) in results.items()
        }
        # Same seeded images for both splitters (only split_fn differs), so
        # their coverages should already agree; average the two rather than
        # picking one arbitrarily in case the splitter itself nudges which
        # pixels end up foreground at the margin.
        mean_coverage = sum(coverage_by_splitter.values()) / len(coverage_by_splitter)
        sweep_rows.append((n_particles, mean_coverage, split_seconds))

    _print_density_sweep_summary(sweep_rows)


def _print_density_sweep_summary(
    sweep_rows: list[tuple[int, float, dict[str, float]]],
) -> None:
    """The table `--density-sweep` exists to produce: does erosion_split's
    contact-splitting speed advantage over watershed hold across densities,
    or was the ~45% figure "Profiling the alternative splitter" measured at
    one (dense, default) image an artefact of how much splitting work that
    particular density forces? Printed so the answer is read off directly
    from real measurements at each density, not assumed from one of them.
    """
    print("=" * 92)
    print("DENSITY SWEEP: erosion vs. watershed contact-splitting time by density")
    print("=" * 92)
    print(f"{'n_particles':>11} {'coverage':>9} {'watershed (s)':>14} "
          f"{'erosion (s)':>12} {'erosion/watershed':>18}")
    print("-" * 92)

    ratios: list[float] = []
    for n_particles, coverage, split_seconds in sweep_rows:
        w = split_seconds.get("watershed", float("nan"))
        e = split_seconds.get("erosion", float("nan"))
        ratio = e / w if w > 0 else float("nan")
        if w > 0:
            ratios.append(ratio)
        print(f"{n_particles:>11d} {coverage:>8.1%} {w:>14.3f} {e:>12.3f} "
              f"{ratio:>17.2f}x")

    if len(ratios) >= 2:
        print(f"\nratio range across {len(ratios)} densities: "
              f"{min(ratios):.2f}x - {max(ratios):.2f}x "
              f"(spread {max(ratios) - min(ratios):.2f}). The per-density "
              "reports above have the absolute contact-splitting and "
              "analyze() times behind each row.")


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
    ap.add_argument(
        "--splitter", choices=list(SPLITTER_PARAMS), default="watershed",
        help="contact-splitting strategy to profile (default: watershed, "
             "segmentation.py's own built-in splitter; 'erosion' profiles "
             "nanometrix.contact_splitters.erosion_split through the same "
             "SegmentationParams.split_fn seam). Ignored when "
             "--compare-splitters is given.",
    )
    ap.add_argument(
        "--compare-splitters", action="store_true",
        help="profile every splitter in SPLITTER_PARAMS on the same seeded "
             "image(s) and print a side-by-side contact-splitting-time "
             "comparison, instead of just --splitter",
    )
    ap.add_argument(
        "--density-sweep", type=int, nargs="+", metavar="N_PARTICLES",
        help="run the --compare-splitters comparison once per each of these "
             "--n-particles values (instead of just one) and finish with a "
             "summary table of how the erosion-vs-watershed contact-"
             "splitting speed ratio moves with density. Exists to check "
             "whether 'Profiling the alternative splitter' in the README "
             "(the ~45%% speed advantage measured at the single, dense, "
             "default 1,100-particle image) generalizes to other densities "
             "or is an artefact of that one image. Implies "
             "--compare-splitters; --splitter and --n-particles are ignored "
             "when this is given.",
    )
    args = ap.parse_args()

    if args.density_sweep:
        _run_density_sweep(args)
        return

    seeds_desc = (f"{args.seed}..{args.seed + args.repeats - 1}"
                  if args.repeats > 1 else args.seed)
    splitters = list(SPLITTER_PARAMS) if args.compare_splitters else [args.splitter]

    results: dict[str, tuple[list[float], list[list[Stage]], int | None]] = {}
    for splitter in splitters:
        walls, stage_rows, n_placed, _coverage = _profile_repeats(args, splitter)
        results[splitter] = (walls, stage_rows, n_placed)
        print()
        _print_report(
            args.width, args.height, n_placed, seeds_desc, walls, stage_rows,
            splitter=splitter if args.compare_splitters else None,
        )
        print()

    if args.compare_splitters:
        _print_comparison(results)


if __name__ == "__main__":
    main()

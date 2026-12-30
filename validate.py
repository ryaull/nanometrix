#!/usr/bin/env python3
"""
Ground-truth validation of the NanoMetrix pipeline.

Why a synthetic ground truth
----------------------------
A sizing tool cannot be validated on real micrographs, because the "true"
diameter of a real nanoparticle is itself the output of a measurement -- in
practice a human drawing lines in ImageJ, which is the very procedure this
tool exists to replace. Agreeing with that reference would prove only that
the tool reproduces a human's bias. So the comparison is inverted: generate
micrographs from diameters we chose, degrade them the way an instrument
does, and ask how well the chosen numbers are recovered.

What is measured
----------------
1. Baseline accuracy at realistic imaging conditions.
2. Packing density, which tests whether the watershed stage holds up as
   particles come into contact.
3. Spatial resolution, i.e. how few pixels a particle can span before its
   diameter stops being trustworthy.
4. Noise, i.e. how low the electron dose can go before detection fails.
5. Global Otsu against per-particle half-maximum boundary cutting.
6. Occlusion, i.e. how much a particle genuinely hidden behind a nearer
   neighbour (not merely clipped by the frame, which is excluded from every
   other measurement here) biases the size and shape reported for it.
7. Boundary-detection step swap: the classical watershed split against the
   trivial alternative of disabling it, across the same packing-density
   sweep as (2) -- a worked example showing this harness does not care which
   segmenter produced the particle labels, backing the "Possible extensions"
   claim in the README with an actual comparison instead of only a sentence.
8. The same swap again, this time against a genuinely independent splitter
   (`nanometrix.contact_splitters.erosion_split`) whose code does not live
   inside segmentation.py at all, not just one of its own parameters.
9. Where the erosion/watershed contact-splitting speed crossover
   (`profile_pipeline.py --density-sweep`'s finding, bracketed there to
   ~30-45% coverage by 4 sample points) actually sits, located by
   interpolating across the same 7-point packing-density grid as (2),
   instead of a one-off manual measurement.

Run:  python validate.py            (full)
      python validate.py --quick    (fewer seeds)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nanometrix import SynthConfig, analyze, generate
from nanometrix.viz import INK_MUTED, INK_PRIMARY, INK_SECONDARY, SERIES_1, SERIES_2, SURFACE


# --------------------------------------------------------------------------
# matching measured particles to ground truth
# --------------------------------------------------------------------------

def match_particles(result, truth, tol_frac: float = 0.6):
    """Pair measured particles with the true ones by centroid proximity.

    Greedy nearest-neighbour matching, closest pair first, each truth and
    each detection used at most once. A pair is only allowed if the centroids
    agree to within a fraction of the true radius, which stops a detection
    being credited to a particle it merely happens to lie nearest to.
    """
    if result.particles is None or result.particles.empty:
        return np.zeros(0, int), np.zeros(0, int), 0

    meas = result.particles[["centroid_row", "centroid_col"]].to_numpy(float)
    keep = ~truth.clipped                       # only fully visible particles
    true_c = truth.centres_px[keep]
    true_d = truth.diameters_nm[keep]
    if len(true_c) == 0 or len(meas) == 0:
        return np.zeros(0, int), np.zeros(0, int), len(meas)

    true_r_px = (true_d / truth.nm_per_px) / 2.0
    d = np.linalg.norm(true_c[:, None, :] - meas[None, :, :], axis=2)
    tol = true_r_px[:, None] * tol_frac

    pairs = []
    used_t, used_m = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    for ti, mi in order:
        if ti in used_t or mi in used_m:
            continue
        if d[ti, mi] > tol[ti, 0]:
            continue
        pairs.append((ti, mi))
        used_t.add(ti); used_m.add(mi)
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int), len(meas)
    ti, mi = map(np.array, zip(*pairs))
    return ti, mi, len(meas)


def evaluate(cfg: SynthConfig, refine: bool = False, params=None) -> dict | None:
    """Generate one image, analyse it, and score the result against truth."""
    truth = generate(cfg)
    res = analyze(truth.image, refine_boundaries=refine, params=params)

    complete = truth.diameters_complete_nm
    if complete.size == 0:
        return None

    row = {
        "modality": cfg.modality,
        "median_nm": cfg.median_diameter_nm,
        "nm_per_px": cfg.nm_per_px,
        "diameter_px": cfg.median_diameter_nm / cfg.nm_per_px,
        "n_particles_cfg": cfg.n_particles,
        "noise_electrons": cfg.noise_electrons,
        "coverage": truth.coverage,
        "n_true": int(complete.size),
        "n_measured": res.n_particles,
        "calibrated": bool(res.calibration.ok),
        "calib_error_pct": (
            abs(res.calibration.nm_per_px - truth.nm_per_px) / truth.nm_per_px * 100
            # `nm_per_px is not None` is redundant with `ok` at runtime (`ok`
            # is defined as `nm_per_px is not None and nm_per_px > 0`), but
            # spelled out inline so a type checker can narrow `nm_per_px`
            # itself here -- it cannot follow the fact that `ok` already
            # implies it, the same pattern `measure_particles()` uses.
            if res.calibration.ok and res.calibration.nm_per_px is not None
            else np.nan
        ),
    }

    if res.stats is None or not res.calibration.ok:
        row.update({"recall": 0.0, "precision": 0.0, "d50_error_pct": np.nan,
                    "size_mape": np.nan, "size_bias_pct": np.nan,
                    "circularity": np.nan})
        return row

    ti, mi, n_meas = match_particles(res, truth)
    keep = ~truth.clipped
    true_d = truth.diameters_nm[keep]

    row["recall"] = len(ti) / max(len(true_d), 1)
    row["precision"] = len(mi) / max(n_meas, 1)

    if len(ti):
        md = res.particles.iloc[mi]["ecd_nm"].to_numpy(float)
        td = true_d[ti]
        rel = (md - td) / td * 100.0
        row["size_mape"] = float(np.mean(np.abs(rel)))
        row["size_bias_pct"] = float(np.mean(rel))
    else:
        row["size_mape"] = row["size_bias_pct"] = np.nan

    true_d50 = float(np.median(complete))
    row["d50_error_pct"] = (res.stats.d50 - true_d50) / true_d50 * 100.0
    row["true_d50"] = true_d50
    row["meas_d50"] = res.stats.d50
    row["circularity"] = res.shape.get("circularity", np.nan)
    return row


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

def _run(configs, refine=False, params=None) -> pd.DataFrame:
    rows = [evaluate(c, refine=refine, params=params) for c in configs]
    return pd.DataFrame([r for r in rows if r is not None])


def exp_baseline(seeds: int) -> pd.DataFrame:
    """Realistic conditions: moderate density, ordinary dose."""
    cfgs = []
    for s in range(seeds):
        for mod, med, npx in (("SEM", 40, 0.5), ("SEM", 90, 1.1),
                              ("TEM", 18, 0.22), ("TEM", 45, 0.55)):
            cfgs.append(SynthConfig(seed=100 + s, modality=mod,
                                    median_diameter_nm=med, nm_per_px=npx,
                                    n_particles=70, gsd=1.25))
    return _run(cfgs)


def _density_sweep_configs(seeds: int) -> list[SynthConfig]:
    """The exact packing-density grid `exp_density()` scores against,
    factored out of it so every caller that needs the identical (seed,
    config) pairs -- `exp_boundary_detector()`, `exp_boundary_detector_erosion()`,
    and now `exp_splitter_timing()` below -- provably shares one definition
    instead of a hand-copied duplicate that could silently drift out of sync.
    """
    return [
        SynthConfig(seed=200 + s, modality="SEM", median_diameter_nm=40,
                    nm_per_px=0.5, n_particles=n)
        for n in (12, 25, 45, 70, 100, 130, 160) for s in range(seeds)
    ]


def exp_density(seeds: int, params=None) -> pd.DataFrame:
    """Packing-density sweep. `params` lets a caller swap out the whole
    segmentation stage (see `exp_boundary_detector` below) while reusing
    exactly the same (seed, config) grid -- and therefore exactly the same
    rendered images -- as the default run, so the only thing that can differ
    between two calls is the segmenter itself.
    """
    return _run(_density_sweep_configs(seeds), params=params)


def exp_resolution(seeds: int) -> pd.DataFrame:
    """Vary how many pixels a particle spans, holding everything else fixed.

    The minimum-area filter is scaled to the particles being imaged rather
    than left at its default. Otherwise this experiment would not measure the
    resolution limit of the segmentation at all -- at 6 px across, a particle
    covers 28 px^2 and the default 40 px^2 floor discards every real particle
    while keeping the noise blobs that happen to exceed it. That is a
    misconfiguration, not a resolution limit, and conflating the two would
    report the wrong number.
    """
    from nanometrix.segmentation import SegmentationParams

    rows = []
    for px in (6, 9, 13, 20, 30, 45, 70, 100):
        expected_area = np.pi * (px / 2.0) ** 2
        params = SegmentationParams(min_area_px=max(int(0.25 * expected_area), 6))
        for s in range(seeds):
            med = 40.0
            cfg = SynthConfig(seed=300 + s, modality="SEM",
                              median_diameter_nm=med, nm_per_px=med / px,
                              n_particles=70)
            row = evaluate(cfg, params=params)
            if row is not None:
                rows.append(row)
    return pd.DataFrame(rows)


def exp_noise(seeds: int) -> pd.DataFrame:
    cfgs = [
        SynthConfig(seed=400 + s, modality="SEM", median_diameter_nm=40,
                    nm_per_px=0.5, n_particles=70, noise_electrons=ne)
        for ne in (8, 15, 30, 60, 120, 250, 500) for s in range(seeds)
    ]
    return _run(cfgs)


def exp_refinement(seeds: int, n_particles: int = 70,
                    seed_base: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Global Otsu vs per-particle half-maximum, at a chosen packing density.

    The four (modality, diameter, nm_per_px) combinations all render
    particles at approximately the same pixel footprint (~80 px across), so
    `n_particles` alone controls the areal coverage and is comparable across
    all four. Default `n_particles=70` reproduces the original ~40% coverage
    comparison; `n_particles=34` (see `exp_refinement_density20`) gives ~20%
    coverage instead -- a different point on the packing-density curve,
    picked by sampling `generate()`'s own `coverage` output directly rather
    than assumed from density-experiment line counts, which don't share this
    experiment's particle sizes.
    """
    cfgs = []
    for s in range(seeds):
        for mod, med, npx in (("SEM", 40, 0.5), ("TEM", 18, 0.22),
                              ("SEM", 90, 1.1), ("TEM", 45, 0.55)):
            cfgs.append(SynthConfig(seed=seed_base + s, modality=mod,
                                    median_diameter_nm=med, nm_per_px=npx,
                                    n_particles=n_particles))
    return _run(cfgs, refine=False), _run(cfgs, refine=True)


def exp_refinement_density20(seeds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same A/B as `exp_refinement`, at ~20% areal coverage instead of ~40%.

    `n_particles=34` was chosen by measuring `SynthConfig(...).coverage`
    directly for each of the four configs (mean 20.0-21.0% across 5 seeds),
    not estimated from the unrelated packing-density sweep in `exp_density`,
    which uses a different particle size and therefore a different
    n_particles-to-coverage mapping.
    """
    return exp_refinement(seeds, n_particles=34, seed_base=600)


def exp_boundary_detector(seeds: int) -> pd.DataFrame:
    """Worked example for the README's "Possible extensions" claim that
    `validate.py`'s harness is agnostic to the boundary-detection step, not
    just a sentence asserting it.

    The classical watershed split (`SegmentationParams.split_touching=True`,
    the default every other experiment here uses) is swapped for the
    trivial alternative the backlog item names: disabling the split
    entirely, so a cluster of touching particles is reported as one merged
    blob instead of being separated. A learned segmenter (U-Net/SAM) would
    be swapped in exactly the same way -- `analyze(..., params=...)` is the
    pipeline's one hook for the whole segmentation stage -- since neither
    `evaluate()` nor `match_particles()` below needs to change for either
    swap; that is the actual thing "model-agnostic" claims, and this is the
    worked example of it.

    Reuses `exp_density`'s exact (seed, config) grid, so the rendered images
    are bit-for-bit identical to the ones already scored in the "packing
    density" experiment -- the only difference between that result and this
    one is the segmenter, not the data. The two strategies are identical
    until particles actually start touching, so sweeping packing density
    (rather than a single point) is what makes the effect visible at all.
    """
    from nanometrix.segmentation import SegmentationParams
    return exp_density(seeds, params=SegmentationParams(split_touching=False))


def exp_boundary_detector_erosion(seeds: int) -> pd.DataFrame:
    """A second worked example of the same claim, this time swapping in code
    that does not live inside `segmentation.py` at all, not just one of its
    own parameters.

    `exp_boundary_detector` above only ever flips
    `SegmentationParams.split_touching` to disable the *existing* watershed
    splitter -- a config change, not a different segmenter. This instead
    hands `SegmentationParams.split_fn` an independent implementation,
    `nanometrix.contact_splitters.erosion_split` (a classical
    connected-components-plus-erosion splitter -- see its module docstring),
    which never calls `skimage.segmentation.watershed` or
    `skimage.feature.peak_local_max`. `evaluate()` and `match_particles()`
    still do not change for this swap either, which is the actual thing
    "the harness is model-agnostic" claims -- a learned segmenter (U-Net,
    SAM) would be wired in through the exact same `split_fn` seam.

    Reuses `exp_density`'s exact (seed, config) grid, like
    `exp_boundary_detector`, so all three boundary-detection strategies are
    scored against bit-for-bit identical rendered images.
    """
    from nanometrix.contact_splitters import erosion_split
    from nanometrix.segmentation import SegmentationParams
    return exp_density(seeds, params=SegmentationParams(split_fn=erosion_split))


def exp_splitter_timing(seeds: int) -> pd.DataFrame:
    """Where does the watershed/erosion contact-splitting speed crossover
    actually sit, as a coverage percentage?

    `profile_pipeline.py --density-sweep` already found that `erosion_split`
    is *slower* than watershed at low packing density and only overtakes it
    somewhere between ~30% and ~45% coverage (see the README's "Profiling
    the alternative splitter" section) -- but that was 4 sample points on one
    large (4096x3072 px) synthetic canvas, enough to bracket the crossover,
    not locate it. This instead reuses `exp_density()`'s own 7-point
    packing-density grid (`_density_sweep_configs()`, the same (seed,
    config) pairs already scored for accuracy by `exp_density()` /
    `exp_boundary_detector_erosion()` above, at that grid's own smaller
    default canvas size -- not profile_pipeline.py's default -- so this is a
    genuinely new measurement, not a re-plot of the README's existing
    numbers) and profiles each rendered image's contact-splitting time under
    both splitters with profile_pipeline.py's own `profile_once()`, rather
    than a hand-rolled timer that could disagree with how
    `profile_pipeline.py` itself measures the same thing.

    Unlike `evaluate()`, this does not re-run `analyze()` through cProfile a
    second time for scoring -- it calls `profile_once()` directly on each
    `generate()`'d image, so the measured contact-splitting seconds are not
    conflated with an unrelated accuracy pass.

    Returns one row per (config, seed) -- not aggregated across seeds, so a
    caller that wants the per-density means `find_crossover_coverage()`
    needs groups by `n_particles_cfg` itself: `n_particles_cfg`, `seed`,
    `coverage`, `watershed_seconds`, `erosion_seconds`, `ratio`
    (erosion/watershed; <1 means erosion is faster).
    """
    from profile_pipeline import SPLITTER_PARAMS, profile_once

    rows = []
    for cfg in _density_sweep_configs(seeds):
        truth = generate(cfg)
        # `_density_sweep_configs()` always passes an explicit `seed=200 + s`
        # (never the field's `None` default); asserted rather than silently
        # relied on so a type checker can narrow `cfg.seed` to `int` here --
        # without it, `row`'s inferred value type picks up `None` from
        # `SynthConfig.seed`'s `int | None` annotation and the unrelated
        # arithmetic on `watershed_seconds`/`erosion_seconds` below no longer
        # type-checks.
        assert cfg.seed is not None
        row: dict[str, int | float] = {
            "n_particles_cfg": cfg.n_particles,
            "seed": cfg.seed,
            "coverage": truth.coverage,
        }
        for splitter, params in SPLITTER_PARAMS.items():
            _wall, stages = profile_once(
                truth.image, nm_per_px=truth.nm_per_px, params=params)
            matches = [s.seconds for s in stages if "Contact splitting" in s.label]
            assert len(matches) == 1, (
                f"expected exactly one 'Contact splitting' stage for "
                f"splitter {splitter!r}, found {len(matches)}: "
                f"{[s.label for s in stages]}"
            )
            row[f"{splitter}_seconds"] = matches[0]
        row["ratio"] = (row["erosion_seconds"] / row["watershed_seconds"]
                         if row["watershed_seconds"] > 0 else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def find_crossover_coverage(df: pd.DataFrame) -> float | None:
    """Linearly interpolate the areal coverage at which erosion_split's mean
    contact-splitting time first drops below watershed's (the
    erosion/watershed ratio crosses 1.0), from `exp_splitter_timing()`'s
    per-(config, seed) rows.

    Aggregates to one point per `n_particles_cfg` first (mean coverage, mean
    watershed/erosion seconds across seeds), sorts by coverage, then walks
    the points looking for the first adjacent pair whose ratio straddles
    1.0 and interpolates linearly between them. Returns `None` if the grid
    never actually crosses -- every point lands on the same side (a grid too
    coarse or narrow to bracket it, or a future change to either splitter
    that removes the crossover entirely) -- rather than silently reporting a
    number the data doesn't support.
    """
    g = (df.groupby("n_particles_cfg")
           .agg(coverage=("coverage", "mean"),
                watershed_seconds=("watershed_seconds", "mean"),
                erosion_seconds=("erosion_seconds", "mean"))
           .reset_index()
           .sort_values("coverage"))
    g["ratio"] = g["erosion_seconds"] / g["watershed_seconds"]
    rows = g.to_dict("records")

    for a, b in zip(rows, rows[1:]):
        ra, rb = a["ratio"], b["ratio"]
        if ra == 1.0:
            return float(a["coverage"])
        if (ra - 1.0) * (rb - 1.0) < 0:  # straddles 1.0 -> interpolate
            frac = (1.0 - ra) / (rb - ra)
            return float(a["coverage"] + frac * (b["coverage"] - a["coverage"]))
    if rows and rows[-1]["ratio"] == 1.0:
        return float(rows[-1]["coverage"])
    return None


OCCLUSION_BIN_EDGES = [-0.001, 0.01, 0.15, 0.35, 1.001]
OCCLUSION_BIN_LABELS = ["none (<1%)", "light (1-15%)", "moderate (15-35%)",
                        "heavy (>35%)"]


def exp_occlusion(seeds: int) -> pd.DataFrame:
    """Per-particle size/shape error as a function of how occluded by a
    *neighbour* the particle is -- not clipped by the frame.

    `clipped` (a particle the frame itself cuts through) is already excluded
    from every statistic above, on both the truth and the pipeline side
    (`match_particles` drops it from truth, `exclude_border` drops it from
    the measurement): the pipeline can see a particle touches the image
    border and knows to discard it. Occlusion is different and harder: a
    particle stacked behind a nearer neighbour sits nowhere near the frame
    edge, so the pipeline has no positional cue that it is only partly
    visible, and whatever bias that causes lands silently in the reported
    numbers instead of being filtered out the way border truncation is.

    Returns one row per true, non-clipped particle (whether or not the
    pipeline ever detected it), labelled with `occluded_frac`: the fraction
    of that particle's own in-frame disc a nearer neighbour hid, from
    `SynthResult.occluded_frac`. `occlusion_prob_cfg=0.0` is the ordinary
    near-touching baseline every other experiment already uses; the higher
    values deliberately stack a growing share of particles on top of an
    existing one to push occlusion well beyond what touching alone produces.
    """
    rows = []
    for occ_prob in (0.0, 0.15, 0.30, 0.45):
        for s in range(seeds):
            cfg = SynthConfig(seed=700 + s, modality="SEM",
                              median_diameter_nm=40, nm_per_px=0.5,
                              n_particles=70, occlusion_prob=occ_prob)
            truth = generate(cfg)
            res = analyze(truth.image)

            keep = ~truth.clipped
            true_d = truth.diameters_nm[keep]
            true_occ = truth.occluded_frac[keep]
            if true_d.size == 0:
                continue

            detected = np.zeros(true_d.size, dtype=bool)
            size_err = np.full(true_d.size, np.nan)
            circ = np.full(true_d.size, np.nan)

            if (res.particles is not None and not res.particles.empty
                    and res.calibration.ok):
                ti, mi, _ = match_particles(res, truth)
                if len(ti):
                    detected[ti] = True
                    md = res.particles.iloc[mi]["ecd_nm"].to_numpy(float)
                    td = true_d[ti]
                    size_err[ti] = (md - td) / td * 100.0
                    circ[ti] = res.particles.iloc[mi]["circularity"].to_numpy(float)

            for occ, det, err, c in zip(true_occ, detected, size_err, circ):
                rows.append({
                    "occlusion_prob_cfg": occ_prob,
                    "occluded_frac": float(occ),
                    "detected": bool(det),
                    "size_error_pct": float(err),
                    "circularity": float(c),
                })
    return pd.DataFrame(rows)


def summarize_occlusion(df: pd.DataFrame) -> pd.DataFrame:
    """Bin per-particle occlusion rows into the bands reported in the README."""
    d = df.copy()
    d["bin"] = pd.cut(d["occluded_frac"], OCCLUSION_BIN_EDGES,
                      labels=OCCLUSION_BIN_LABELS)
    return d.groupby("bin", observed=True).agg(
        n=("detected", "size"),
        recall=("detected", "mean"),
        mape=("size_error_pct", lambda s: s.abs().mean()),
        bias=("size_error_pct", "mean"),
        circularity=("circularity", "mean"),
    ).reset_index()


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------

def make_figure(density, resolution, noise, baseline, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED); ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9, width=0.8)
        ax.grid(True, color=INK_MUTED, alpha=0.18, linewidth=0.7)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=130)

    ax = axes[0, 0]
    g = density.groupby("n_particles_cfg").agg(
        cov=("coverage", "mean"), bias=("d50_error_pct", "mean"),
        sd=("d50_error_pct", "std")).reset_index()
    ax.errorbar(g["cov"] * 100, g["bias"], yerr=g["sd"], color=SERIES_1,
                linewidth=2.0, marker="o", markersize=6, capsize=3,
                markeredgecolor=SURFACE)
    ax.axhline(0, color=INK_MUTED, linewidth=1.0, linestyle="--")
    ax.set_xlabel("Areal coverage (%)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("D50 error (%)", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Packing density drives the sizing bias",
                 color=INK_PRIMARY, fontsize=11, loc="left")
    style(ax)

    ax = axes[0, 1]
    g = resolution.groupby("diameter_px").agg(
        mape=("size_mape", "mean"), rec=("recall", "mean")).reset_index()
    ax.plot(g["diameter_px"], g["mape"], color=SERIES_1, linewidth=2.0,
            marker="o", markersize=6, markeredgecolor=SURFACE,
            label="Per-particle size error")
    ax.axhline(5, color=INK_MUTED, linewidth=1.0, linestyle="--")
    ax.text(g["diameter_px"].max(), 5.4, "5% ", ha="right", fontsize=8,
            color=INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_xlabel("Particle diameter (pixels)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Mean abs. size error (%)", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Resolution limit", color=INK_PRIMARY, fontsize=11, loc="left")
    style(ax)

    ax = axes[1, 0]
    g = noise.groupby("noise_electrons").agg(
        rec=("recall", "mean"), mape=("size_mape", "mean")).reset_index()
    ax.plot(g["noise_electrons"], g["rec"] * 100, color=SERIES_1,
            linewidth=2.0, marker="o", markersize=6, markeredgecolor=SURFACE,
            label="Detection recall")
    ax.plot(g["noise_electrons"], g["mape"], color=SERIES_2, linewidth=2.0,
            marker="s", markersize=6, markeredgecolor=SURFACE,
            label="Size error (%)")
    ax.set_xscale("log")
    ax.set_xlabel("Electron dose (counts/pixel)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Percent", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Tolerance to low dose", color=INK_PRIMARY, fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_SECONDARY)
    style(ax)

    ax = axes[1, 1]
    b = baseline.dropna(subset=["true_d50", "meas_d50"])
    ax.scatter(b["true_d50"], b["meas_d50"], s=34, color=SERIES_1,
               alpha=0.8, edgecolor=SURFACE, linewidth=0.8)
    if len(b):
        lim = [min(b["true_d50"].min(), b["meas_d50"].min()) * 0.9,
               max(b["true_d50"].max(), b["meas_d50"].max()) * 1.05]
        ax.plot(lim, lim, color=INK_MUTED, linestyle="--", linewidth=1.2)
        ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True D50 (nm)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Measured D50 (nm)", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Measured against true, all baseline runs",
                 color=INK_PRIMARY, fontsize=11, loc="left")
    style(ax)

    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()
    seeds = 2 if args.quick else 5
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    print("Running validation. Every number below is measured against a "
          "ground truth\nthe generator chose, not against a human annotation.\n")

    print("[1/10] baseline accuracy ...")
    baseline = exp_baseline(seeds)
    print("[2/10] packing density ...")
    density = exp_density(seeds)
    print("[3/10] spatial resolution ...")
    resolution = exp_resolution(seeds)
    print("[4/10] electron dose ...")
    noise = exp_noise(seeds)
    print("[5/10] boundary criterion A/B (~40% coverage) ...")
    ref_off, ref_on = exp_refinement(seeds)
    print("[6/10] boundary criterion A/B (~20% coverage) ...")
    ref_off_d20, ref_on_d20 = exp_refinement_density20(seeds)
    print("[7/10] occlusion (hidden behind a neighbour, not frame-clipped) ...")
    occlusion = exp_occlusion(seeds)
    print("[8/10] boundary-detection step swap (split_touching=False) ...")
    no_split = exp_boundary_detector(seeds)
    print("[9/10] boundary-detection step swap (external erosion splitter) ...")
    erosion = exp_boundary_detector_erosion(seeds)
    print("[10/10] splitter contact-splitting timing (erosion/watershed crossover) ...")
    splitter_timing = exp_splitter_timing(seeds)

    pd.concat([
        baseline.assign(experiment="baseline"),
        density.assign(experiment="density"),
        resolution.assign(experiment="resolution"),
        noise.assign(experiment="noise"),
        ref_off.assign(experiment="refine_off"),
        ref_on.assign(experiment="refine_on"),
        ref_off_d20.assign(experiment="refine_off_density20"),
        ref_on_d20.assign(experiment="refine_on_density20"),
        no_split.assign(experiment="density_no_split"),
        erosion.assign(experiment="density_erosion_split"),
    ], ignore_index=True).to_csv(out / "validation_results.csv", index=False)
    # Separate files: these two experiments are per-*particle*
    # (occlusion) or keyed on wall-clock seconds rather than size/shape
    # accuracy (splitter_timing), so neither shares the per-image accuracy
    # schema every row above does.
    occlusion.to_csv(out / "occlusion_results.csv", index=False)
    splitter_timing.to_csv(out / "splitter_timing_results.csv", index=False)

    line = "=" * 68
    print(f"\n{line}\nBASELINE (70 particles, ~40% coverage, ordinary dose)\n{line}")
    b = baseline
    print(f"  images analysed            : {len(b)}")
    print(f"  scale bar read             : {b['calibrated'].mean()*100:.0f}% "
          f"of images, mean error {b['calib_error_pct'].mean():.2f}%")
    print(f"  detection recall           : {b['recall'].mean()*100:.1f}%")
    print(f"  detection precision        : {b['precision'].mean()*100:.1f}%")
    print(f"  per-particle size error    : {b['size_mape'].mean():.2f}% (mean abs)")
    print(f"  per-particle bias          : {b['size_bias_pct'].mean():+.2f}%")
    print(f"  population D50 error       : {b['d50_error_pct'].abs().mean():.2f}% "
          f"(mean abs), bias {b['d50_error_pct'].mean():+.2f}%")
    if len(b.dropna(subset=['true_d50'])) > 2:
        r = np.corrcoef(b['true_d50'].dropna(), b['meas_d50'].dropna())[0, 1]
        print(f"  true vs measured D50       : r = {r:.4f}")

    print(f"\n{line}\nPACKING DENSITY\n{line}")
    g = density.groupby("n_particles_cfg").agg(
        coverage=("coverage", "mean"), recall=("recall", "mean"),
        d50_err=("d50_error_pct", "mean"), mape=("size_mape", "mean")).reset_index()
    print(f"  {'particles':>9s} {'coverage':>9s} {'recall':>8s} "
          f"{'D50 err':>9s} {'size err':>9s}")
    for _, r in g.iterrows():
        print(f"  {int(r['n_particles_cfg']):9d} {r['coverage']*100:8.1f}% "
              f"{r['recall']*100:7.1f}% {r['d50_err']:+8.2f}% {r['mape']:8.2f}%")

    print(f"\n{line}\nBOUNDARY-DETECTION STEP SWAP: watershed split vs. "
          f"split_touching=False\n{line}")
    print("  Same images as PACKING DENSITY above (identical seeds/configs); "
          "only the\n  segmentation params differ -- a worked example of "
          "swapping the whole\n  boundary-detection step through the "
          "unchanged validation harness.")
    g_on = density.groupby("n_particles_cfg").agg(
        coverage=("coverage", "mean"), recall=("recall", "mean"),
        mape=("size_mape", "mean"), circ=("circularity", "mean")).reset_index()
    g_off = no_split.groupby("n_particles_cfg").agg(
        recall=("recall", "mean"), mape=("size_mape", "mean"),
        circ=("circularity", "mean")).reset_index()
    print(f"  {'particles':>9s} {'coverage':>9s} "
          f"{'recall (on/off)':>17s} {'size err (on/off)':>20s} "
          f"{'circ. (on/off)':>16s}")
    for (_, ron), (_, roff) in zip(g_on.iterrows(), g_off.iterrows()):
        print(f"  {int(ron['n_particles_cfg']):9d} {ron['coverage']*100:8.1f}% "
              f"{ron['recall']*100:8.1f}%/{roff['recall']*100:<6.1f}% "
              f"{ron['mape']:9.2f}%/{roff['mape']:<8.2f}% "
              f"{ron['circ']:7.3f}/{roff['circ']:<7.3f}")

    print(f"\n{line}\nBOUNDARY-DETECTION STEP SWAP: watershed split vs. "
          f"external erosion splitter\n{line}")
    print("  Same images again, but this time swapped against "
          "`SegmentationParams.split_fn`\n  =\n  "
          "nanometrix.contact_splitters.erosion_split -- code that does not "
          "live inside\n  segmentation.py at all, unlike the "
          "split_touching=False toggle above.")
    g_ero = erosion.groupby("n_particles_cfg").agg(
        recall=("recall", "mean"), mape=("size_mape", "mean"),
        circ=("circularity", "mean")).reset_index()
    print(f"  {'particles':>9s} {'coverage':>9s} "
          f"{'recall (ws/ero)':>17s} {'size err (ws/ero)':>20s} "
          f"{'circ. (ws/ero)':>16s}")
    for (_, ron), (_, rero) in zip(g_on.iterrows(), g_ero.iterrows()):
        print(f"  {int(ron['n_particles_cfg']):9d} {ron['coverage']*100:8.1f}% "
              f"{ron['recall']*100:8.1f}%/{rero['recall']*100:<6.1f}% "
              f"{ron['mape']:9.2f}%/{rero['mape']:<8.2f}% "
              f"{ron['circ']:7.3f}/{rero['circ']:<7.3f}")

    print(f"\n{line}\nSPATIAL RESOLUTION\n{line}")
    g = resolution.groupby("diameter_px").agg(
        recall=("recall", "mean"), mape=("size_mape", "mean"),
        bias=("size_bias_pct", "mean")).reset_index()
    print(f"  {'diam (px)':>9s} {'recall':>8s} {'size err':>9s} {'bias':>9s}")
    for _, r in g.iterrows():
        print(f"  {r['diameter_px']:9.0f} {r['recall']*100:7.1f}% "
              f"{r['mape']:8.2f}% {r['bias']:+8.2f}%")

    print(f"\n{line}\nELECTRON DOSE\n{line}")
    g = noise.groupby("noise_electrons").agg(
        recall=("recall", "mean"), mape=("size_mape", "mean"),
        calib=("calibrated", "mean")).reset_index()
    print(f"  {'dose':>8s} {'recall':>8s} {'size err':>9s} {'scale bar read':>15s}")
    for _, r in g.iterrows():
        print(f"  {int(r['noise_electrons']):8d} {r['recall']*100:7.1f}% "
              f"{r['mape']:8.2f}% {r['calib']*100:14.0f}%")

    print(f"\n{line}\nBOUNDARY CRITERION: global Otsu vs per-particle half-max "
          f"(~{ref_off['coverage'].mean()*100:.0f}% coverage)\n{line}")
    for name, d in (("global Otsu   ", ref_off), ("half-maximum  ", ref_on)):
        print(f"  {name} size err {d['size_mape'].mean():5.2f}%  "
              f"bias {d['size_bias_pct'].mean():+5.2f}%  "
              f"D50 err {d['d50_error_pct'].abs().mean():5.2f}%  "
              f"circularity {d['circularity'].mean():.3f}")

    print(f"\n{line}\nBOUNDARY CRITERION at a different packing density "
          f"(~{ref_off_d20['coverage'].mean()*100:.0f}% coverage)\n{line}")
    for name, d in (("global Otsu   ", ref_off_d20), ("half-maximum  ", ref_on_d20)):
        print(f"  {name} size err {d['size_mape'].mean():5.2f}%  "
              f"bias {d['size_bias_pct'].mean():+5.2f}%  "
              f"D50 err {d['d50_error_pct'].abs().mean():5.2f}%  "
              f"circularity {d['circularity'].mean():.3f}")
    same_winner = (ref_off_d20['size_mape'].mean() < ref_on_d20['size_mape'].mean()) == \
                  (ref_off['size_mape'].mean() < ref_on['size_mape'].mean())
    print(f"  -> Otsu still wins on size error at this density: {same_winner}")

    print(f"\n{line}\nOCCLUSION: hidden behind a neighbour, not frame-clipped\n{line}")
    occ_summary = summarize_occlusion(occlusion)
    print(f"  {'band':>18s} {'n true':>7s} {'recall':>8s} "
          f"{'size err':>9s} {'bias':>8s} {'circularity':>12s}")
    for _, r in occ_summary.iterrows():
        print(f"  {str(r['bin']):>18s} {int(r['n']):7d} {r['recall']*100:7.1f}% "
              f"{r['mape']:8.2f}% {r['bias']:+7.2f}% {r['circularity']:11.3f}")

    print(f"\n{line}\nSPLITTER CONTACT-SPLITTING TIMING: erosion/watershed "
          f"crossover (exp_density's own grid)\n{line}")
    st_g = (splitter_timing.groupby("n_particles_cfg")
            .agg(coverage=("coverage", "mean"),
                 watershed_s=("watershed_seconds", "mean"),
                 erosion_s=("erosion_seconds", "mean"))
            .reset_index().sort_values("coverage"))
    # Ratio of the per-density means, not the mean of each row's own ratio
    # (which differ by Jensen's inequality) -- the same quantity
    # find_crossover_coverage() interpolates between, so this table and the
    # crossover line below describe the same numbers.
    st_g["ratio"] = st_g["erosion_s"] / st_g["watershed_s"]
    print(f"  {'particles':>9s} {'coverage':>9s} {'watershed (s)':>14s} "
          f"{'erosion (s)':>12s} {'erosion/watershed':>18s}")
    for _, r in st_g.iterrows():
        print(f"  {int(r['n_particles_cfg']):9d} {r['coverage']*100:8.1f}% "
              f"{r['watershed_s']:14.3f} {r['erosion_s']:12.3f} "
              f"{r['ratio']:17.2f}x")
    crossover = find_crossover_coverage(splitter_timing)
    if crossover is not None:
        print(f"  -> erosion/watershed contact-splitting crossover at "
              f"~{crossover*100:.1f}% coverage (this grid's own canvas size; "
              f"see 'Profiling the alternative splitter' in the README for "
              f"the earlier 4-point bracket on a larger canvas).")
    else:
        print("  -> no crossover in this grid's coverage range (every point "
              "falls on the same side).")

    make_figure(density, resolution, noise, baseline, out / "validation.png")
    print(f"\nWrote {out/'validation_results.csv'}, {out/'occlusion_results.csv'}, "
          f"{out/'splitter_timing_results.csv'} and {out/'validation.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

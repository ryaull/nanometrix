"""Can two edge-finding methods disagreeing warn us a measurement is wrong?

On a real micrograph nobody knows the true size, so a per-particle warning
that needs no ground truth would be valuable. The idea tested here: measure
each particle with both the global Otsu edge and the per-particle
half-maximum edge, and treat disagreement between them as a warning sign.
Simulated images, where the truth is known, say whether that works.

The bar to beat is circularity and solidity, which the pipeline already
computes for free. Logistic models are fitted on one set of seeds and scored
on another. A "bad" measurement has no matching real particle, or a diameter
more than 10% off.

    python experiments/edge_disagreement.py            # ~8 min on 2 cores
    python experiments/edge_disagreement.py --seeds 3  # quick look

Calibration is supplied, not read: edge disagreement cannot reveal a
misread scale bar, which scales both methods identically.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nanometrix.calibration import calibrate  # noqa: E402
from nanometrix.metrics import measure_particles  # noqa: E402
from nanometrix.segmentation import refine_half_max, segment  # noqa: E402
from nanometrix.synth import SynthConfig, generate  # noqa: E402

BASE = dict(median_diameter_nm=40, nm_per_px=0.5)
CONDITIONS = {
    "SEM 40nm": dict(BASE, modality="SEM"),
    "SEM 90nm": dict(modality="SEM", median_diameter_nm=90, nm_per_px=1.1),
    "TEM 18nm": dict(modality="TEM", median_diameter_nm=18, nm_per_px=0.22),
    "TEM 45nm": dict(modality="TEM", median_diameter_nm=45, nm_per_px=0.55),
    "SEM crowded": dict(BASE, modality="SEM", n_particles=130),
    "TEM crowded": dict(BASE, modality="TEM", n_particles=130),
    "SEM low dose": dict(BASE, modality="SEM", noise_electrons=20),
    "TEM low dose": dict(BASE, modality="TEM", noise_electrons=20),
    "SEM overlapping": dict(BASE, modality="SEM", occlusion_prob=0.3),
    "TEM overlapping": dict(BASE, modality="TEM", occlusion_prob=0.3),
}
FIT_SEED, TEST_SEED = 5000, 6000
SHAPE = ["one_minus_circularity", "one_minus_solidity"]


def score_image(job: tuple[str, int]) -> pd.DataFrame:
    """One row per detected particle: its scores and its true error."""
    name, seed = job
    truth = generate(SynthConfig(seed=seed, **CONDITIONS[name]))
    cal = calibrate(truth.image, manual_nm_per_px=truth.nm_per_px)
    seg = segment(truth.image, overlay_mask=cal.overlay_mask)
    if seg.n_kept == 0:
        return pd.DataFrame()
    df = measure_particles(seg.labels)
    half = measure_particles(
        refine_half_max(truth.image, seg.labels, seg.polarity)
    ).set_index("label")["ecd_px"]

    shift = 100 * (df["label"].map(half) / df["ecd_px"] - 1)
    out = pd.DataFrame({
        "condition": name, "seed": seed,
        # The two methods differ by a systematic offset that depends on the
        # imaging mode, so judge each particle against its own image's median.
        "disagreement": (shift - shift.median()).abs(),
        "one_minus_circularity": 1 - df["circularity"],
        "one_minus_solidity": 1 - df["solidity"],
    })

    # Match one-to-one, nearest first, within 0.6 of the true radius.
    true_px = truth.diameters_nm / truth.nm_per_px
    dist = np.linalg.norm(
        df[["centroid_row", "centroid_col"]].to_numpy()[:, None]
        - truth.centres_px[None], axis=2)
    size = np.full(len(df), np.nan)
    clipped = np.zeros(len(df), dtype=bool)
    used_i: set[int] = set()
    used_j: set[int] = set()
    for i, j in zip(*np.unravel_index(np.argsort(dist, axis=None), dist.shape)):
        if i in used_i or j in used_j or dist[i, j] > 0.3 * true_px[j]:
            continue
        used_i.add(i)
        used_j.add(j)
        size[i], clipped[i] = true_px[j], truth.clipped[j]
    out["abs_error_pct"] = 100 * (df["ecd_px"] / size - 1).abs()
    out["bad"] = np.isnan(size) | (out["abs_error_pct"] > 10)
    return out[~clipped]


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "outputs/edge_disagreement.csv"))
    args = ap.parse_args()

    jobs = [(c, start + s) for start in (FIT_SEED, TEST_SEED)
            for s in range(args.seeds) for c in CONDITIONS]
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.concat(pool.map(score_image, jobs, chunksize=5), ignore_index=True)
    fit, test = df[df.seed < TEST_SEED], df[df.seed >= TEST_SEED].copy()
    for name, cols in (("shape", SHAPE), ("shape+disagreement", [*SHAPE, "disagreement"])):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        test[name] = model.fit(fit[cols], fit.bad).predict_proba(test[cols])[:, 1]

    scores = ["disagreement", *SHAPE, "shape", "shape+disagreement"]
    n_flag = int(round(0.05 * len(test)))
    print(f"held-out: {len(test)} particles, {test.bad.sum()} bad\n")
    print(f"{'score':>24s} {'AUROC':>7s} {'bad caught, flagging 5%':>25s}")
    for s in scores:
        caught = test.nlargest(n_flag, s).bad.sum() / test.bad.sum()
        print(f"{s:>24s} {roc_auc_score(test.bad, test[s]):7.3f} {caught:24.1%}")

    summary = test.groupby("condition", sort=False).apply(
        lambda g: pd.Series({
            "n": len(g), "bad": int(g.bad.sum()),
            **{s: roc_auc_score(g.bad, g[s]) if g.bad.any() else np.nan
               for s in scores}}), include_groups=False)
    summary.round(4).to_csv(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

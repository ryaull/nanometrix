"""Score NanoMetrix against the nPSize collection of real micrographs.

nPSize (EMPIR 17NRM04, Zenodo 10.5281/zenodo.5577401, CC0) publishes real
SEM, TSEM, TEM and AFM micrographs from four metrology institutes with
per-particle outlines and a stated pixel size per image. This is the
dataset-specific adapter that `score_external.py` deliberately does not
include: it turns nPSize's own JSON into the arrays the rest of the
scoring code expects.

Three things are measured, and they are separable because each fails
independently of the others:

  shapes   What the laboratories' own outlines say about particle shape.
           Worth checking before anything else: this pipeline reports an
           equivalent circular diameter, which describes a sphere well and
           a rod barely at all, so a rod dataset cannot test sizing however
           well the rest of the run goes.

  calib    Scale-bar OCR against the stated pixel size. The stated value is
           independently checkable against the instrument's own status
           strip ("Width = 3.760 um" over 2048 px gives 1.8359 nm/px
           against a stated 1.836), so this is a real target, not an
           annotator's opinion.

  size     Detected diameters against the annotated outlines, with
           calibration supplied rather than read, so that a calibration
           failure does not masquerade as a sizing failure.

The annotations cover only some of the particles in each image, so recall
here is recall over annotated particles and precision is not reported at
all: an unmatched detection is usually a real particle nobody outlined.

    python experiments/score_npsize.py shapes  --ann annotations.json
    python experiments/score_npsize.py calib   --ann annotations.json --images BAM/
    python experiments/score_npsize.py size    --ann annotations.json --images BAM/

Needs h5py for the .h5 images, and Tesseract for `calib`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def status_strip_row(image: np.ndarray, threshold: float = 15.0) -> int | None:
    """First row of a burnt-in status strip, or None if there is not one.

    Instruments print their settings on a band across the bottom of the
    frame. It is not specimen and it has no business in a size
    distribution, but it cannot be cropped at a fixed row: BAM writes a
    black band from row 1424 and LNE a light one from about 1380. What the
    two share is the step -- the boundary is the first full-width jump in
    row brightness near the bottom of the frame, and steps further down are
    inside the strip itself, so the topmost qualifying one is the edge.
    """
    means = image.mean(axis=1).astype(np.float64)
    low = int(len(means) * 0.75)
    steps = np.flatnonzero(np.abs(np.diff(means[low:])) > threshold)
    return int(steps[0]) + low + 1 if steps.size else None


def load_annotations(path: Path) -> dict[str, dict]:
    """nPSize's nested JSON, flattened to one record per image name."""
    raw = json.loads(Path(path).read_text())
    out: dict[str, dict] = {}
    for lab in raw.values():
        for key, scope in lab.items():
            if not key.startswith("microscope"):
                continue
            for image in scope.get("data", {}).values():
                particles = image["particles"]
                outlines = []
                for i in range(particles["total"]):
                    p = particles.get(f"particle_{i}")
                    if p is None:
                        continue
                    a = p["annotation"]
                    if a.get("unit") != "pixel":        # polygons are in pixels
                        continue
                    outlines.append((np.asarray(a["x"], float),
                                     np.asarray(a["y"], float)))
                out[image["name"]] = dict(
                    lab=lab["name"], mode=scope["type"], name=image["name"],
                    nm_per_px=image["pixel_size"], outlines=outlines)
    return out


def outline_metrics(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Area-equivalent diameter, centroid and aspect ratio of one outline."""
    area = 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    pts = np.c_[x, y] - np.c_[x, y].mean(0)
    ev = np.linalg.eigvalsh(np.cov(pts.T))
    aspect = float(np.sqrt(max(ev) / max(min(ev), 1e-9)))
    return 2*np.sqrt(area/np.pi), float(x.mean()), float(y.mean()), aspect


def read_image(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as h:
        return h[list(h.keys())[0]][:]


def cmd_shapes(records: dict[str, dict], _images: Path | None) -> int:
    rows = [(r["lab"], r["mode"], *outline_metrics(x, y)[3:], m*r["nm_per_px"])
            for r in records.values() for (x, y) in r["outlines"]
            for m in [outline_metrics(x, y)[0]]]
    df = pd.DataFrame(rows, columns=["lab", "mode", "aspect", "ecd_nm"])
    print(df.groupby(["lab", "mode"]).agg(
        particles=("aspect", "size"),
        median_aspect=("aspect", "median"),
        p90_aspect=("aspect", lambda s: s.quantile(0.90)),
        near_spherical=("aspect", lambda s: (s < 1.3).mean()),
        median_ecd_nm=("ecd_nm", "median")).round(3).to_string())
    print("\nA set whose 90th-percentile aspect ratio is well above ~1.5 is "
          "not a fair test of equivalent-circular-diameter sizing.")
    return 0


def cmd_calib(records: dict[str, dict], images: Path) -> int:
    from nanometrix.calibration import calibrate
    rows = []
    for name, r in sorted(records.items()):
        path = images / name
        if not path.exists():
            continue
        cal = calibrate(read_image(path))
        rows.append(dict(name=name, mode=r["mode"], stated=r["nm_per_px"],
                         read=cal.nm_per_px, label=cal.label_text,
                         confidence=cal.confidence, note=cal.note))
    if not rows:
        print(f"no annotated images found in {images}")
        return 1
    df = pd.DataFrame(rows)
    df["error_pct"] = 100*(df["read"]/df.stated - 1)
    got = df[df["read"].notna()]
    print(f"{len(df)} images; a value came back for {len(got)}")
    for bar in (1, 5):
        within = (got.error_pct.abs() < bar).sum() if len(got) else 0
        print(f"  within {bar}%: {within}/{len(df)}")
    print("\nby stated pixel size:")
    print(df.groupby("stated").apply(lambda g: pd.Series({
        "images": len(g),
        "within_5pct": int((g.error_pct.abs() < 5).sum()),
        "labels_read": dict(g.label.value_counts().head(3)),
    }), include_groups=False).to_string())
    df.to_csv("npsize_calibration.csv", index=False)
    print("\nwrote npsize_calibration.csv")
    return 0


def cmd_size(records: dict[str, dict], images: Path) -> int:
    from nanometrix.pipeline import analyze
    pairs, per_image = [], []
    for name, r in sorted(records.items()):
        path = images / name
        if not path.exists() or not r["outlines"]:
            continue
        image = read_image(path)
        strip = status_strip_row(image)
        if strip is not None:
            image = image[:strip]
        # Calibration is supplied, not read: this command scores sizing, and
        # a failed scale-bar read would otherwise swamp the result.
        result = analyze(image, nm_per_px=r["nm_per_px"])
        det = result.particles
        truth = np.array([outline_metrics(x, y)[:3] for (x, y) in r["outlines"]])
        if len(det) == 0:
            per_image.append(dict(name=name, mode=r["mode"], annotated=len(truth),
                                  detected=0, matched=0))
            continue
        centres = det[["centroid_col", "centroid_row"]].to_numpy()
        dist = np.linalg.norm(centres[:, None] - truth[None, :, 1:], axis=2)
        used_d, used_t = set(), set()
        for k in np.argsort(dist, axis=None):
            i, j = np.unravel_index(k, dist.shape)
            # Nearest-first, each side used once, within half a true radius.
            if i in used_d or j in used_t or dist[i, j] > 0.5*truth[j, 0]:
                continue
            used_d.add(i)
            used_t.add(j)
            pairs.append(dict(name=name, mode=r["mode"],
                              detected_px=det.ecd_px.iloc[i], annotated_px=truth[j, 0],
                              circularity=det.circularity.iloc[i]))
        per_image.append(dict(name=name, mode=r["mode"], annotated=len(truth),
                              detected=len(det), matched=len(used_t)))
    if not pairs:
        print(f"no annotated images found in {images}")
        return 1
    p, im = pd.DataFrame(pairs), pd.DataFrame(per_image)
    p["error_pct"] = 100*(p.detected_px/p.annotated_px - 1)
    print(im.groupby("mode").agg(images=("name", "size"), annotated=("annotated", "sum"),
                                 detected=("detected", "sum"),
                                 matched=("matched", "sum")).to_string())
    print("\nmatched particles (annotations are partial, so no precision):")
    for mode, g in p.groupby("mode"):
        print(f"  {mode}: n={len(g)}  median {g.error_pct.median():+.1f}%  "
              f"MAE {g.error_pct.abs().mean():.1f}%  "
              f"within 10% {100*(g.error_pct.abs() < 10).mean():.0f}%  "
              f"r={np.corrcoef(g.detected_px, g.annotated_px)[0, 1]:.3f}")
    p.to_csv("npsize_pairs.csv", index=False)
    print("\nwrote npsize_pairs.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["shapes", "calib", "size"])
    ap.add_argument("--ann", type=Path, required=True, help="annotations.json")
    ap.add_argument("--images", type=Path, help="directory of .h5 micrographs")
    args = ap.parse_args(argv)
    if args.command in ("calib", "size") and args.images is None:
        ap.error(f"{args.command} needs --images")
    records = load_annotations(args.ann)
    print(f"{len(records)} annotated images in {args.ann.name}\n")
    return {"shapes": cmd_shapes, "calib": cmd_calib,
            "size": cmd_size}[args.command](records, args.images)


if __name__ == "__main__":
    raise SystemExit(main())

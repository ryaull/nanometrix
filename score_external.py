#!/usr/bin/env python3
"""
Score the pipeline against an externally supplied, *real* annotated dataset.

Why this is separate from validate.py
--------------------------------------
`validate.py` grades the pipeline against a synthetic ground truth because,
as its own docstring explains, a real micrograph has no true answer other
than a human's own prior measurement -- agreeing with one would only prove
the tool reproduces that human's bias, not that it is accurate. That
reasoning still holds. What it does not settle is a narrower, different
question: does the pipeline's *segmentation* agree with a human-drawn
particle boundary on a real micrograph, independent of whether either one is
"true"? A published, openly-licensed, human-annotated dataset answers that
question, and this script is the harness for it -- kept apart from
validate.py because its ground truth is somebody else's labels, not numbers
this project chose, and the two should never be mixed into one score.

This script was written, but **not yet run against real data**: this
environment's network access reaches only GitHub and the standard package
registries (see CONTRIBUTING.md), not the research-data repositories
(Dryad, Zenodo, PSDI/STFC, NIST) that host the openly-licensed candidate
datasets found while working on this -- confirmed directly, not assumed, by
a request to one of them (data-collections.psdi.ac.uk) failing with a
sandbox network-policy rejection. See BACKLOG.md and the README's
"Real-micrograph scoring harness" section for the specific datasets found,
which one is recommended, and why. Everything in this file is instead
verified against a synthetic stand-in fixture (tests/test_score_external.py
and this file's own --self-test), which proves the IoU-matching and scoring
arithmetic are correct; it is not a claim about real-micrograph accuracy.

Expected input format
----------------------
--images-dir DIR   : one image file per micrograph (png/jpg/tif/...).
--labels-dir DIR   : one ground-truth *instance-label* image per micrograph,
                     with the same file stem as its image. Background is 0;
                     each true particle is a distinct positive integer pixel
                     value. This is exactly the representation
                     `AnalysisResult.labels` / `SynthResult.labels` already
                     use internally -- chosen so this script, and the
                     `measure_particles()` machinery it reuses, need no new
                     ground-truth code path, not because any specific
                     published dataset ships labels this way. A real
                     dataset whose own format already *is* one label image
                     per micrograph (per-instance binary masks, say) needs a
                     small, dataset-specific adapter script to turn it into
                     this form; that adapter is intentionally not included
                     here, since it cannot be verified against data this
                     environment cannot download.
--coco-json FILE   : alternative to pre-existing label images: a COCO
                     instance-segmentation JSON (the format the recommended
                     PSDI gold-nanoparticle dataset ships its validation
                     split in -- see the README's "Real-micrograph scoring
                     harness" section). Converted into one instance-label
                     image per `images["file_name"]` stem, written into
                     --labels-dir (created if missing), before scoring --
                     see `coco_to_label_image()` below for exactly which
                     segmentation encodings this covers.

Usage
-----
    python score_external.py --images-dir DATA/images --labels-dir DATA/labels
    python score_external.py --images-dir ... --labels-dir ... \\
        --iou-threshold 0.75 --nm-per-px 0.12 --summary real_scores.csv
    python score_external.py --images-dir DATA/images --coco-json DATA/ann.json \\
        --labels-dir DATA/converted_labels   # COCO-annotated dataset, converted first
    python score_external.py --self-test   # runs the synthetic stand-in check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nanometrix import analyze                                # noqa: E402
from nanometrix.io import load_grayscale                      # noqa: E402
from nanometrix.metrics import measure_particles               # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load_label_image(path: Path) -> np.ndarray:
    """Load a ground-truth instance-label image: background 0, each particle
    a distinct positive integer pixel value.

    Accepts a plain integer-valued grayscale PNG/TIFF directly. An RGB or
    palette image (as an annotation tool might export) is also accepted: its
    distinct colours are remapped to small integer ids first, since the raw
    RGB values themselves are not meaningful particle ids.
    """
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        flat = arr.reshape(-1, arr.shape[-1])
        colours, inverse = np.unique(flat, axis=0, return_inverse=True)
        # Whichever colour is most common is treated as background (0) --
        # almost always correct for a real annotation image, where the
        # background is one uniform colour and every particle is its own --
        # rather than assuming black/(0,0,0) is background, which an
        # annotation tool need not use.
        bg_colour_idx = int(np.bincount(inverse).argmax())
        ids = inverse.reshape(arr.shape[:2]).astype(np.int32)
        if bg_colour_idx != 0:
            # swap whatever id landed on the background colour with 0
            is_bg = ids == bg_colour_idx
            is_zero = ids == 0
            ids[is_bg] = 0
            ids[is_zero] = bg_colour_idx
        return ids
    return arr.astype(np.int32)


def _polygon_to_mask(polygon: list[float], height: int, width: int) -> np.ndarray:
    """Rasterize one COCO polygon (a flat `[x0, y0, x1, y1, ...]` coordinate
    list) into a boolean mask, filling the interior and its own boundary."""
    points = list(zip(polygon[0::2], polygon[1::2]))
    canvas = Image.new("L", (width, height), 0)
    ImageDraw.Draw(canvas).polygon(points, outline=1, fill=1)
    return np.array(canvas, dtype=bool)


def _uncompressed_rle_to_mask(counts: list[int], height: int, width: int) -> np.ndarray:
    """Decode COCO's *uncompressed* RLE (`counts` as a plain list of ints) --
    alternating background/foreground run lengths, column-major -- into a
    boolean (height, width) mask.

    Column-major (COCO/Fortran order, first axis fastest) because that is the
    order the format's own run lengths are counted in: a 1-D array of length
    height*width where index `k = col * height + row`. Reshaping that to
    (width, height) and transposing recovers the (row, col) mask directly.
    """
    flat = np.zeros(height * width, dtype=bool)
    pos = 0
    value = False
    for run in counts:
        if value:
            flat[pos:pos + run] = True
        pos += run
        value = not value
    return flat.reshape((width, height)).T


def segmentation_to_mask(segmentation, height: int, width: int) -> np.ndarray:
    """Turn one COCO annotation's `segmentation` field into a boolean mask.

    Supports the two shapes that need no extra dependency: polygons (a list
    of flat `[x, y, ...]` coordinate lists -- several polygons means several
    disjoint or occluded parts of one instance, unioned together -- what
    every manual annotation tool behind the real datasets in BACKLOG.md's
    "Real-micrograph scoring harness" produces) and uncompressed RLE (a dict
    with `counts` as a list of ints). COCO's *compressed* RLE (`counts` as a
    string) is `pycocotools`' own custom binary codec, which is not a
    dependency of this project (see requirements.txt) -- this raises with
    that explanation instead of guessing at a hand-rolled decoder that
    cannot be checked against real data this environment cannot download.
    """
    if isinstance(segmentation, list):
        mask = np.zeros((height, width), dtype=bool)
        for polygon in segmentation:
            mask |= _polygon_to_mask(polygon, height, width)
        return mask
    if isinstance(segmentation, dict):
        counts = segmentation.get("counts")
        if isinstance(counts, str):
            raise NotImplementedError(
                "compressed COCO RLE segmentation ('counts' given as a "
                "string) needs pycocotools to decode, which is not installed "
                "(not a dependency of this project); install pycocotools "
                "and decode with it, or re-export this dataset's masks as "
                "polygons or uncompressed RLE (counts as a list of ints)"
            )
        if isinstance(counts, list):
            size = segmentation.get("size", [height, width])
            return _uncompressed_rle_to_mask(counts, size[0], size[1])
    raise ValueError(f"unrecognised COCO segmentation format: {segmentation!r}")


def coco_to_label_image(
    coco: dict, image_id: int, include_crowd: bool = False,
) -> np.ndarray:
    """Build one ground-truth instance-label image for `image_id` from an
    already-parsed COCO instance-segmentation dict (`json.load`ed from the
    dataset's own annotation file).

    Background is 0; each of this image's annotations becomes one distinct
    positive integer id, assigned in the order it appears in
    `coco["annotations"]` -- exactly the representation `score_external.py`
    already expects (`load_label_image`, `score_pair`), so a COCO-annotated
    dataset needs no further one-off adapter script. `iscrowd` annotations
    are skipped by default -- a COCO "crowd" region is explicitly not one
    countable instance, and this project's ground truth is per-particle --
    pass `include_crowd=True` to include them anyway. Where two annotations'
    masks overlap, the later one (by file order) wins on the shared pixels;
    COCO instance masks are expected not to overlap in practice, so this only
    matters for a noisy dataset or one scored with `include_crowd=True`.
    """
    image_info = next(
        (img for img in coco["images"] if img["id"] == image_id), None,
    )
    if image_info is None:
        raise ValueError(f"image_id {image_id} not found in coco['images']")
    height, width = image_info["height"], image_info["width"]

    label_image = np.zeros((height, width), dtype=np.int32)
    next_id = 1
    for ann in coco.get("annotations", []):
        if ann["image_id"] != image_id:
            continue
        if ann.get("iscrowd", 0) and not include_crowd:
            continue
        mask = segmentation_to_mask(ann["segmentation"], height, width)
        label_image[mask] = next_id
        next_id += 1
    return label_image


def convert_coco_dataset(
    coco_json: Path, output_dir: Path, include_crowd: bool = False,
) -> list[Path]:
    """Convert every image in a COCO instance-segmentation JSON file into one
    instance-label TIFF in `output_dir`, named after that image's own
    `file_name` stem -- so `score_external.py --images-dir ... --labels-dir
    output_dir` can pair them up the normal way via `_find_pairs`. This is
    the one-off adapter step BACKLOG.md asked for, made generic to any
    COCO-annotated dataset (within `segmentation_to_mask`'s documented
    limits) instead of written once per dataset.
    """
    coco = json.loads(Path(coco_json).read_text())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for image_info in coco["images"]:
        label_image = coco_to_label_image(coco, image_info["id"], include_crowd)
        stem = Path(image_info["file_name"]).stem
        out_path = output_dir / f"{stem}.tiff"
        Image.fromarray(label_image, mode="I").save(out_path)
        written.append(out_path)
    return written


def mask_iou_pairs(
    pred: np.ndarray, truth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IoU for every (predicted label, ground-truth label) pair that shares
    at least one pixel, as three parallel arrays (pred ids, truth ids, iou).

    Sparse by construction: most label pairs never touch on a real image, so
    this only ever looks at pairs that do, via one joint-id pass over the
    foreground pixels, rather than looping over every combination of
    predicted and true particle (which is what a naive nested loop, or a
    dense n_pred x n_truth matrix, would do).
    """
    fg = (pred != 0) & (truth != 0)
    if not np.any(fg):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)

    truth_card = int(truth.max()) + 1
    combo = pred[fg].astype(np.int64) * truth_card + truth[fg].astype(np.int64)
    vals, inter_counts = np.unique(combo, return_counts=True)
    p_ids = (vals // truth_card).astype(np.int64)
    t_ids = (vals % truth_card).astype(np.int64)

    pred_vals, pred_counts = np.unique(pred, return_counts=True)
    truth_vals, truth_counts = np.unique(truth, return_counts=True)
    pred_area = dict(zip(pred_vals.tolist(), pred_counts.tolist()))
    truth_area = dict(zip(truth_vals.tolist(), truth_counts.tolist()))

    unions = np.array([
        pred_area[int(p)] + truth_area[int(t)] - inter
        for p, t, inter in zip(p_ids, t_ids, inter_counts)
    ])
    ious = np.divide(inter_counts, unions, out=np.zeros_like(unions, dtype=float),
                      where=unions != 0)
    return p_ids, t_ids, ious


def greedy_iou_match(
    pred_ids: np.ndarray, truth_ids: np.ndarray, ious: np.ndarray,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Pair predicted and true particles by descending IoU, each used once.

    Mirrors validate.py's `match_particles` (closest pair first, greedy,
    each side used at most once) but on mask overlap rather than centroid
    distance, since a real dataset's ground truth is a particle boundary,
    not a diameter this project already assumed.
    """
    order = np.argsort(-ious)
    used_p: set[int] = set()
    used_t: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for idx in order:
        iou = float(ious[idx])
        if iou < iou_threshold:
            break  # order is descending, so nothing later clears the bar either
        p, t = int(pred_ids[idx]), int(truth_ids[idx])
        if p in used_p or t in used_t:
            continue
        used_p.add(p)
        used_t.add(t)
        matches.append((p, t, iou))
    return matches


def score_pair(
    image: np.ndarray, truth_labels: np.ndarray,
    iou_threshold: float = 0.5, nm_per_px: float | None = None,
) -> dict:
    """Analyse `image` and score the result against `truth_labels`.

    Returns one row: detection precision/recall/F1 at `iou_threshold`, plus,
    for matched particles only, mean absolute size error and mean circularity
    difference against the ground-truth mask's own shape (measured the same
    way `measure_particles` measures a detection, so the comparison uses one
    consistent formula on both sides instead of two different ones).
    """
    result = analyze(image, nm_per_px=nm_per_px)
    pred_labels = result.labels
    if pred_labels.shape != truth_labels.shape:
        raise ValueError(
            f"predicted label image shape {pred_labels.shape} does not match "
            f"ground-truth shape {truth_labels.shape}"
        )

    truth_df = measure_particles(truth_labels)
    pred_df = result.particles

    n_truth = int(len(truth_df))
    n_pred = int(result.n_particles)

    pred_ids, truth_ids, ious = mask_iou_pairs(pred_labels, truth_labels)
    matches = greedy_iou_match(pred_ids, truth_ids, ious, iou_threshold)
    tp = len(matches)
    fp = n_pred - tp
    fn = n_truth - tp

    # Zero on the denominator side is vacuously perfect, not zero: no
    # predictions means no false positives (precision undefined -> 1.0), and
    # no ground truth means nothing could have been missed (recall
    # undefined -> 1.0), independent of what the other side's count is.
    precision = tp / n_pred if n_pred else 1.0
    recall = tp / n_truth if n_truth else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    size_errs, circ_diffs = [], []
    if matches:
        pred_by_label = pred_df.set_index("label")
        truth_by_label = truth_df.set_index("label")
        for p_id, t_id, _iou in matches:
            p_row = pred_by_label.loc[p_id]
            t_row = truth_by_label.loc[t_id]
            if t_row["ecd_px"] > 0:
                size_errs.append(
                    abs(p_row["ecd_px"] - t_row["ecd_px"]) / t_row["ecd_px"]
                )
            circ_diffs.append(p_row["circularity"] - t_row["circularity"])

    return {
        "n_true": n_truth,
        "n_measured": n_pred,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_size_error_frac": float(np.mean(size_errs)) if size_errs else np.nan,
        "mean_circularity_diff": float(np.mean(circ_diffs)) if circ_diffs else np.nan,
        "n_matched_for_shape": len(size_errs),
    }


def _find_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    """Pair every image in `images_dir` with the label file of the same stem
    in `labels_dir`, skipping (and reporting) any image with no match."""
    images = sorted(p for p in images_dir.iterdir()
                     if p.suffix.lower() in IMAGE_SUFFIXES)
    pairs = []
    for img_path in images:
        candidates = [p for p in labels_dir.glob(f"{img_path.stem}.*")]
        if not candidates:
            print(f"skipping {img_path.name}: no ground-truth label file "
                  f"named {img_path.stem}.* in {labels_dir}", file=sys.stderr)
            continue
        pairs.append((img_path, candidates[0]))
    return pairs


def self_test() -> int:
    """Prove the scoring machinery itself is correct, using this project's
    own synthetic generator as a stand-in for a real annotated dataset --
    NOT a claim about real-micrograph accuracy (see module docstring)."""
    from nanometrix import SynthConfig, generate

    truth = generate(SynthConfig(seed=7, n_particles=60))
    assert truth.labels is not None  # generate() always populates this field
    # The pipeline deliberately discards particles the frame (or the scale-bar
    # plate) cuts through -- `exclude_border`, same reasoning validate.py's
    # own `diameters_complete_nm` documents -- so grading it against those
    # labels as missed detections would be scoring it against ground truth it
    # never claimed to measure. Zero them out of the truth label image before
    # scoring, exactly as validate.py excludes them from its own truth arrays.
    fair_truth_labels = truth.labels.copy()
    clipped_ids = np.nonzero(truth.clipped)[0] + 1  # labels are 1-based
    fair_truth_labels[np.isin(fair_truth_labels, clipped_ids)] = 0

    row = score_pair(truth.image, fair_truth_labels, iou_threshold=0.5,
                      nm_per_px=truth.nm_per_px)
    print("Self-test (synthetic stand-in, not real data):")
    for k, v in row.items():
        print(f"  {k}: {v}")
    ok = (row["recall"] > 0.8 and row["precision"] > 0.8
          and row["mean_size_error_frac"] < 0.2)
    if not ok:
        print("self-test FAILED: scores look implausible for a synthetic "
              "image the pipeline is already known to handle well",
              file=sys.stderr)
        return 1
    print("self-test passed.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--labels-dir", type=Path, default=None,
                     help="directory of ground-truth instance-label images "
                          "(one per micrograph); with --coco-json, used as "
                          "the output directory for the converted labels "
                          "instead of a pre-existing input")
    ap.add_argument("--coco-json", type=Path, default=None,
                     help="COCO instance-segmentation JSON to convert into "
                          "--labels-dir before scoring (see module docstring)")
    ap.add_argument("--include-crowd", action="store_true",
                     help="with --coco-json, also convert 'iscrowd' "
                          "annotations instead of skipping them")
    ap.add_argument("--iou-threshold", type=float, default=0.5,
                     help="minimum mask IoU to count as a matched detection "
                          "(default 0.5, the usual instance-segmentation bar)")
    ap.add_argument("--nm-per-px", type=float, default=None,
                     help="skip scale-bar OCR; most real crops have no "
                          "burnt-in scale bar at all")
    ap.add_argument("--summary", type=Path, default=None,
                     help="write the per-image score table to this CSV")
    ap.add_argument("--self-test", action="store_true",
                     help="verify the scoring code against a synthetic "
                          "stand-in instead of real data, and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.images_dir or not args.labels_dir:
        ap.error("--images-dir and --labels-dir are required "
                 "(or pass --self-test)")

    if args.coco_json:
        written = convert_coco_dataset(
            args.coco_json, args.labels_dir, include_crowd=args.include_crowd,
        )
        print(f"converted {len(written)} image(s)' COCO annotations to "
              f"instance-label images in {args.labels_dir}", file=sys.stderr)

    pairs = _find_pairs(args.images_dir, args.labels_dir)
    if not pairs:
        print("no image/label pairs found", file=sys.stderr)
        return 1

    rows = []
    for img_path, lbl_path in pairs:
        try:
            image = load_grayscale(img_path)
            truth_labels = load_label_image(lbl_path)
            row = score_pair(image, truth_labels, args.iou_threshold, args.nm_per_px)
        except ValueError as exc:
            print(f"error scoring {img_path.name}: {exc}", file=sys.stderr)
            continue
        row["image"] = img_path.name
        rows.append(row)

    if not rows:
        print("no image scored successfully", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows).set_index("image")
    cols = ["n_true", "n_measured", "true_positives", "false_positives",
            "false_negatives", "precision", "recall", "f1",
            "mean_size_error_frac", "mean_circularity_diff"]
    print(df[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    print()
    print(f"Aggregate over {len(df)} image(s): "
          f"precision={df['precision'].mean():.3f}  "
          f"recall={df['recall'].mean():.3f}  "
          f"f1={df['f1'].mean():.3f}  "
          f"mean size error={df['mean_size_error_frac'].mean():.1%}")

    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.summary)
        print(f"per-image scores written to {args.summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

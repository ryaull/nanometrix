# NanoMetrix

[![Tests](https://github.com/ryaull/nanometrix/actions/workflows/tests.yml/badge.svg)](https://github.com/ryaull/nanometrix/actions/workflows/tests.yml)

**Automated nanoparticle size and shape metrology from electron micrographs.**

Measures the particle size distribution in an SEM or TEM image automatically,
including reading the instrument's own scale bar so results come back in
nanometres rather than pixels.

---

## The problem

Particle size distribution is the single most important characterisation
metric for any nanomaterial. It controls catalytic activity, optical
response, cellular uptake, sintering behaviour and toxicity — the reason a
20 nm particle behaves differently from the same mass of bulk powder is that
surface area per gram scales as 1/d.

In most labs it is still measured by hand. A researcher opens a micrograph in
ImageJ and clicks across particles one at a time. The procedure is slow
(hundreds of particles per image for decent statistics), subjective, and not
reproducible — two people measuring the same image get different numbers,
and so does the same person on a different day.

NanoMetrix automates the whole path from image to reportable statistics.

## What it does

1. **Finds and reads the scale bar** by OCR, converting pixels to nanometres.
   This is the part that makes it a measurement rather than a picture: a
   diameter in pixels is not a length, since the same particle imaged at two
   magnifications would get two different "sizes".
2. **Segments individual particles**, separating ones that touch — which is
   the hard part, not an afterthought (see below).
3. **Measures each particle**: equivalent circular diameter, Feret diameter,
   circularity, aspect ratio, solidity, eccentricity.
4. **Fits the population**: log-normal median and GSD, D10/D50/D90, Sauter
   mean D[3,2], De Brouckere mean D[4,3], polydispersity index, and a
   bootstrap confidence interval on the median.
5. **Estimates specific surface area** from D[3,2] and the bulk density.
6. **Exports** a per-particle CSV, an annotated overlay, and distribution plots.

### Why separating touching particles is the whole game

Thresholding a micrograph is easy, and on a sparse sample that is the entire
job. Real samples are not sparse: particles dry into contact, and every
touching pair becomes one connected blob. A blob of two 40 nm spheres has the
area of a single 57 nm sphere — so naive thresholding does not merely
miscount, it invents a large-particle tail that was never in the sample and
drags the reported mean upward. A distance-transform watershed splits those
contacts, and the validation below quantifies exactly how well.

Particles clipped by the frame edge are discarded, following standard
stereological practice: only part of such a particle is visible, so measuring
it reports a diameter smaller than the truth, and since larger particles are
likelier to touch an edge the bias falls on the whole distribution.

## Install and run

```bash
pip install -r requirements.txt
sudo apt install tesseract-ocr        # needed for scale-bar OCR
```

```bash
python cli.py --demo                              # generate and analyse
python cli.py samples/sem_au_40nm.png --material Au
python cli.py samples/ --outdir outputs --csv all.csv --material Au
python cli.py samples/ --output all.json --output-format json --material Au
python cli.py samples/ --outdir outputs --summary batch_summary.csv  # one row per image
python cli.py image.tif --nm-per-px 0.37          # skip OCR
streamlit run app.py                              # web interface
python validate.py                                # reproduce the results below
```

Alternatively, skip the manual Tesseract install and run from a container
that already bundles it:

```bash
docker build -t nanometrix .
docker run --rm nanometrix                                   # runs --demo
docker run --rm -v "$PWD/samples:/data" nanometrix /data/sem_au_40nm.png --material Au
```

As a library:

```python
from nanometrix import analyze
from PIL import Image
import numpy as np

result = analyze(np.array(Image.open("micrograph.png").convert("L")),
                 material="Au")
print(result.report())
result.particles.to_csv("particles.csv", index=False)
```

## Validation

The tool is graded against a **synthetic ground truth**, because real
micrographs have no true answer — the "ground truth" in published datasets is
itself a human with a mouse, and agreeing with it would only prove the tool
reproduces a human's bias. So the problem is inverted: `synth.py` renders
micrographs from diameters *we chose*, applying the degradations a real
instrument imposes (Poisson shot noise, probe blur, illumination gradient,
vignetting, a burnt-in scale bar), and the pipeline is asked to recover the
numbers it started from.

The generator models physics rather than appearance: a log-normal size
population (nucleation-and-growth is multiplicative, so ln d is what adds up),
SEM rim brightening from secondary-electron yield at tilted surfaces, and TEM
mass-thickness contrast as *exponential* attenuation, I = I₀exp(−t/λ).

**Baseline accuracy** — 20 images, SEM and TEM, ~40% areal coverage:

| Metric | Result |
|---|---|
| Scale bar read correctly | 100% of images, 0.18% mean calibration error |
| Detection recall | 98.7% |
| Detection precision | 99.6% |
| Per-particle size error | 1.47% (mean absolute) |
| Population D50 error | 1.83% (mean absolute) |
| True vs measured D50 | r = 0.9995 |

**Packing density** — the dominant error source, and the reason the watershed
stage exists:

| Coverage | Recall | D50 error |
|---|---|---|
| 7% | 100% | +1.2% |
| 28% | 99.3% | +0.8% |
| 44% | 97.9% | +0.1% |
| 60% | 96.9% | −1.2% |
| 68% | 89.7% | −1.9% |
| 71% | 87.9% | −1.7% |

Accuracy holds to about 60% coverage. Beyond that, watershed still cuts into
some touching particles at their contact necks, and recall falls as more
clusters are left merged rather than split — so dilute the sample rather than
trusting a crowded image. The watershed peak-distance parameter was tuned
against this exact sweep to trade a few points of high-density recall for
better size accuracy and precision; see "Watershed peak-distance tuning"
under Engineering notes.

**Boundary-detection step swap** — "Possible extensions" below claims this
harness doesn't care which segmenter produces the particle labels. Here is
that claim exercised, not just stated: the exact same packing-density images
above, re-scored with the watershed split disabled
(`SegmentationParams(split_touching=False)`, the trivial alternative the
backlog named) instead of its default `True`, so a touching cluster is
reported as one merged blob rather than being separated:

| Coverage | Recall (watershed / no split) | Size error (watershed / no split) | Circularity (watershed / no split) |
|---|---|---|---|
| 7% | 100.0% / 88.9% | 1.55% / 1.75% | 0.960 / 0.936 |
| 15% | 100.0% / 93.5% | 1.36% / 1.50% | 0.950 / 0.948 |
| 28% | 99.3% / 93.1% | 1.01% / 1.04% | 0.961 / 0.947 |
| 44% | 97.9% / 78.5% | 0.56% / 1.50% | 0.950 / 0.915 |
| 60% | 96.9% / 53.0% | 0.79% / 2.46% | 0.940 / 0.859 |
| 68% | 89.7% / 31.5% | 1.79% / 2.86% | 0.896 / 0.833 |
| 71% | 87.9% / 24.5% | 2.06% / 3.19% | 0.881 / 0.821 |

Even at low density the two aren't identical — a pair that merely touches,
left unsplit, occasionally fails the minimum-solidity shape filter and is
rejected rather than mis-measured, which is why "no split" already trails by
a few points of recall at 7% coverage, where almost nothing is actually
touching. The real story is how fast that gap widens with density: recall
for "no split" collapses from 88.9% to 24.5% as coverage rises from 7% to
71%, while watershed alone only falls to 87.9% over the same range. Size
error, by contrast, barely moves for "no split" (1.75% → 3.19%) — not because
fused clusters are sized well, but because most of them are rejected outright
by the solidity/area filters rather than measured as one oversized particle,
so they never reach the size-error column at all. `SegmentationParams` is
the entire seam this needed: swapping in a learned segmenter (U-Net, SAM)
instead of disabling a parameter means producing a `labels` array the same
shape as `segment()`'s and handing it to the rest of the pipeline the same
way — nothing in `evaluate()` or `match_particles()` changes either way. See
`exp_boundary_detector()` in `validate.py`.

Disabling the split is a config change inside `segmentation.py`, though, not
a different segmenter — the next table is that, for real: the same images a
third time, now with `SegmentationParams.split_fn` pointed at
`nanometrix.contact_splitters.erosion_split`, a classical
connected-components-plus-erosion splitter whose code lives entirely outside
`segmentation.py` (it never calls `skimage`'s `watershed()` or
`peak_local_max()`):

| Coverage | Recall (watershed / erosion) | Size error (watershed / erosion) | Circularity (watershed / erosion) |
|---|---|---|---|
| 7% | 100.0% / 100.0% | 1.55% / 1.55% | 0.960 / 0.918 |
| 28% | 99.3% / 97.4% | 1.01% / 0.99% | 0.961 / 0.961 |
| 44% | 97.9% / 91.6% | 0.56% / 0.77% | 0.950 / 0.916 |
| 60% | 96.9% / 88.7% | 0.79% / 0.96% | 0.940 / 0.887 |
| 68% | 89.7% / 62.9% | 1.79% / 1.84% | 0.896 / 0.825 |
| 71% | 87.9% / 65.1% | 2.06% / 1.84% | 0.881 / 0.841 |

Erosion-based splitting actually tracks watershed closely up to moderate
density — at 7% coverage it matches watershed's recall exactly, and size
error stays within a few tenths of a percent through 60% coverage — then
falls off faster once particles are packed tightly enough that the erosion
step can no longer tell two touching cores apart (recall 62.9% vs
watershed's 89.7% at 68% coverage). That crossover is the real content of
"a simpler boundary detector": cheap and genuinely competitive away from
heavy packing, worse than watershed exactly where splitting is hardest. It
is also literally cheaper to run: profiled on a large image, erosion's own
contact-splitting time comes in at 0.55x watershed's (see "Profiling the
alternative splitter (erosion vs. watershed)" under Engineering notes) --
real headroom away from the dense end of this table, not a trade worth
making within it. See "External boundary-detection seam" under Engineering
notes, and `exp_boundary_detector_erosion()` in `validate.py`.

**Spatial resolution** — how few pixels a particle can span:

| Diameter (px) | Size error |
|---|---|
| 13 | 17.0% |
| 20 | 11.0% |
| 30 | 6.5% |
| 45 | 3.5% |
| 70 | 1.0% |
| 100 | 0.6% |

**Image particles at ≥45 px across for better than 5% accuracy**; below about
20 px, blur comparable to the particle itself inflates every diameter.

**Electron dose** — detection stays above 99% down to 15 counts/pixel and
collapses at 8, so low-dose imaging of beam-sensitive samples is viable.

**Boundary criterion** — two methods were implemented and compared rather than
assumed. Re-cutting each particle at its own half-maximum intensity is the
textbook convention for a blurred edge, but measured against ground truth it
*lost* to a global Otsu threshold (1.73% vs 1.21% size error; circularity
0.888 vs 0.946). The reason is specific: the half-max rule assumes a
flat-topped intensity profile, but an SEM particle's brightest pixels are its
rim, not its centre, so the "interior level" the rule needs is systematically
wrong. It remains available via `--refine`, defaulted off.

This comparison was run a second time at a different packing density, to
check the conclusion wasn't an artefact of the ~39% coverage it was first
measured at:

| Coverage | Method | Size error | Bias | D50 error | Circularity |
|---|---|---|---|---|---|
| ~39% | Global Otsu | 1.21% | −0.73% | 0.70% | 0.946 |
| ~39% | Half-maximum | 1.73% | −1.45% | 1.66% | 0.888 |
| ~20% | Global Otsu | 0.99% | +0.22% | 0.94% | 0.934 |
| ~20% | Half-maximum | 1.65% | −1.47% | 1.90% | 0.893 |

Otsu wins on size error and circularity at both densities, by a similar
margin. That's consistent with the stated mechanism: the rim-brightest
profile that breaks the half-max rule doesn't depend on how many particles
are touching, so there was no reason to expect the result to flip at lower
density, and it didn't. See `exp_refinement_density20()` in `validate.py`.

**Occlusion** — a real deposit is not a monolayer; particles settle on top of
each other, and the nearer one hides part of the one behind it. This is
different from a particle the *frame* truncates (already covered above by
`clipped`/border exclusion, and excluded from every table on this page): an
occluded particle sits nowhere near the image edge, so the pipeline has no
positional cue that it is only partly visible, and whatever bias that causes
lands silently in the reported numbers rather than being filtered out. Scored
per particle against how much of its own disc a nearer neighbour actually
hid (`SynthResult.occluded_frac`), not merely whether it touched one:

| Hidden by a neighbour | n (true particles) | Recall | Size error | Bias | Circularity |
|---|---|---|---|---|---|
| None (<1%) | 760 | 90.4% | 1.73% | −0.3% | 0.950 |
| Light (1–15%) | 38 | 76.3% | 7.74% | −3.4% | 0.867 |
| Moderate (15–35%) | 83 | 80.7% | 12.39% | +2.0% | 0.827 |
| Heavy (>35%) | 40 | 82.5% | 12.28% | +5.9% | 0.787 |

Even light occlusion is costly: size error roughly quadruples (1.7% → 7.7%)
and circularity drops from 0.95 to 0.87 the moment a neighbour hides any real
share of a particle, because the watershed cut that separates the pair runs
through the *visible* boundary between them rather than either particle's
true outline. Bias also changes sign as hiding deepens — slightly negative
when only a sliver is hidden (the shared watershed cut shaves a little off
both particles), slightly positive once hiding is heavy (the surviving
detection has pulled in part of the neighbour's silhouette along with its
own). Recall drops by 8–14 points across all three occluded bands and does
not fall further as occlusion deepens, consistent with occlusion mainly
degrading the *shape* of a still-detected blob rather than hiding particles
from detection outright. **Practical takeaway**: if your sample is a thick,
multilayer deposit rather than a sub-monolayer spread, treat per-particle
shape descriptors (circularity, aspect ratio) with real caution, and expect
more size scatter than the baseline and packing-density tables above
promise — dilution before imaging remains the most reliable fix, the same as
for packing density. See `exp_occlusion()` in `validate.py` and
`outputs/occlusion_results.csv` for the per-particle data behind this table.

![validation](outputs/validation.png)

**Per-particle confidence: a negative result, and the bug it exposed** — on a
real micrograph the true size is unknown, so a warning that needs no ground
truth would be useful. The idea tested: measure every particle with both the
Otsu and the half-maximum edge, and distrust the ones where they disagree.
It does not earn its place. On 15,070 held-out simulated particles (455 bad:
no matching real particle, or more than 10% off):

| Score | AUROC | Bad caught when flagging the worst 5% |
|---|---|---|
| Edge disagreement (new) | 0.677 | 34% |
| Circularity (already computed) | 0.894 | 36% |
| Circularity + solidity | 0.885 | 57% |
| Circularity + solidity + disagreement | 0.904 | 60% |

Shape descriptors the tool already reports do far better alone. Adding
disagreement raises AUROC by 0.018 (95% interval 0.005 to 0.034), but the
extra bad particles caught at 5% flagged are within noise. It fails where it
is most needed: when one particle hides part of another, both edge methods
follow the same wrong outline and agree with each other.

The same experiment exposed a real bug. Particles partly covered by the
scale-bar plate were being measured as if whole. They are now discarded, like
particles cut by the frame (`SegmentationParams.exclude_overlay_contact`). On
the same 300 images this cut bad measurements from 341 to 134 in the eight
non-overlapping conditions, and from 353 to 305 in the two overlapping ones.
The tables above include the fix; dated figures under Engineering notes
predate it. Reproduce with `python experiments/edge_disagreement.py` (needs
scikit-learn). All of this is simulated data; none of it has been checked on
real micrographs.

### Real-micrograph scoring harness

The question above -- do any of these simulated results hold on a real
micrograph -- needs a real, human-annotated dataset, and several openly
licensed candidates with per-particle ground truth exist:

| Dataset | Modality | Ground truth | License | Reachable from this sandbox? |
|---|---|---|---|---|
| [PSDI gold-nanoparticle TEM set](https://data-collections.psdi.ac.uk/records/sgvf0-j3g53) | TEM | COCO instance segmentation + binary masks; validation split is real experimental TEM, not synthetic | CC BY 4.0 | No |
| [Zenodo TiO₂ agglomerate set](https://zenodo.org/records/4563942) | EM | Segmentation masks, occlusion-aware | CC BY-NC-ND 4.0 | No |
| [Dryad HRTEM nanoparticle set](https://datadryad.org/dataset/doi:10.7941/D1SP93) | HRTEM | Per-pixel segmentation maps | Dryad terms; requires a login to download | No |

"Not reachable" is a measured fact, not an assumption: this environment's
outbound network only reaches GitHub and the standard package registries
(see CONTRIBUTING.md); a direct request to the PSDI host above was made and
failed with the sandbox's own network-policy rejection. The PSDI dataset is
the recommended target once someone has the access to fetch it -- real
experimental images, permissive license, machine-readable ground truth
(COCO JSON and binary masks both) -- not a synthetic stand-in like the other
two. (The "Possible extensions" section used to point at the NFFA-EUROPE SEM
dataset for this instead; that dataset turned out to be image-level
classification labels only -- "contains particles" vs. not -- with no
per-particle masks or sizes, so it cannot actually answer this question and
is no longer recommended for it.)

`score_external.py` is the harness this leads to: it runs `analyze()` on a
real image, matches the resulting `AnalysisResult.labels` against a
ground-truth instance-label image by mask IoU (greedy, highest-IoU-first,
each side used once -- the same matching discipline `validate.py`'s
`match_particles` already uses, just on mask overlap instead of centroid
distance), and reports detection precision/recall/F1 at a chosen IoU bar
plus, for matched particles, mean size error and circularity difference
against the human-drawn boundary. Its own ground truth is one *instance-
label* image per micrograph (background 0, each particle a distinct
integer), exactly what `AnalysisResult.labels` already uses internally, so
scoring itself needs no new ground-truth code path. The PSDI dataset above
(and the other real candidates found) ships COCO instance-segmentation JSON
instead, so `score_external.py --coco-json annotations.json --labels-dir
DIR` converts that directly via `coco_to_label_image()` -- polygon or
uncompressed-RLE segmentations, `iscrowd` annotations skipped by default --
no one-off adapter script needed for that case. Compressed RLE (`counts` as
a string) is pycocotools' own custom binary codec, which this project does
not reimplement by hand; instead, `pycocotools` is imported lazily, only
inside the one function that needs it, and is an *optional* dependency (not
in `requirements.txt`, since nothing else here needs it) -- when it's
installed, compressed RLE decodes automatically the same way the other two
encodings do; when it isn't, the same clear `NotImplementedError` as before
names the package and the two alternative encodings that need no extra
install. A dataset in some other bespoke format (one binary mask file per
particle, say) still needs a small, dataset-specific adapter script.
`python score_external.py
--self-test` proves the IoU-matching and scoring arithmetic are correct
against this project's own synthetic generator as a stand-in fixture -- this
is an engineering self-check, not a real-accuracy result, and the script
says so in its own output. See `tests/test_score_external.py` for the full
test coverage (hand-built label arrays and COCO fixtures with known, exact
overlaps, plus the synthetic stand-in).

A single IoU-threshold match/no-match treats every unmatched detection and
every unmatched true particle as equally uninformative, but "Boundary-
detection step swap" above already shows this pipeline's recall failure
mode at high packing density *is* mostly merge/split (a watershed cutting a
touching cluster too finely, or leaving two touching particles as one),
not pure misses -- a different failure mode that a plain false-positive/
false-negative count can't distinguish from a genuinely spurious detection
or a genuinely missed particle. `classify_unmatched()` splits that
difference out: among the particles `greedy_iou_match` left unmatched, a
ground-truth particle whose area is mostly covered (by default a majority,
`--merge-split-coverage`, default 0.5) by the *union of two or more*
unmatched predictions is a split, and the symmetric case -- one prediction
mostly covering two or more unmatched true particles -- is a merge; a
single contributing partner on either side stays a plain miss or spurious
detection, since that is just a low-IoU near-match, not a merge or a
split. `score_pair`'s row (and `score_external.py`'s per-image table and
CSV) reports this as `n_split_groups`/`n_split_predictions`,
`n_merge_groups`/`n_merge_truths`, and `n_plain_false_positives`/
`n_plain_false_negatives` alongside the existing `false_positives`/
`false_negatives`, which the former always add up to (see
`classify_unmatched()`'s own docstring for the exact partition). See
`tests/test_score_external.py` for hand-built scenes pinning clean splits,
clean merges, the below-threshold and single-partner edge cases, and the
partition identity, against exact known overlaps.

## Repository layout

```
nanometrix/
  synth.py          physics-based micrograph generator with exact ground truth
  calibration.py    scale-bar detection, OCR with majority voting, nm/px
  segmentation.py   CLAHE, denoise, polarity, Otsu, watershed, border rejection
  metrics.py        per-particle descriptors, log-normal fit, D32/D43, SSA
  viz.py            annotated overlay, size distribution, shape plots
  pipeline.py       end-to-end orchestration
  io.py             shared image-file decoding (cli.py + app.py)
  _native_deps.py   wraps `import cv2` with a clear error if it fails
cli.py              batch command line
app.py              Streamlit web interface
validate.py         the ground-truth experiments above
score_external.py   scores analyze() against a real, externally supplied annotated dataset
experiments/        one-off studies, including the per-particle confidence test
profile_pipeline.py per-stage timing breakdown of analyze() on a large image
samples/            synthetic micrographs + ground_truth.json (see samples/README.md)
.github/workflows/  CI: runs the pytest suite on push/PR (tests.yml)
```

Every file under `samples/` is synthetic — rendered by `synth.py`, not a
real SEM/TEM micrograph. See `samples/README.md` for why, and
`score_external.py` above for the separate (still partly open) question of
scoring this pipeline against real, externally supplied annotated data.

## Engineering notes

Three bugs found by validation that would not have surfaced otherwise, each
of which silently produced plausible-looking wrong answers:

- **Polarity detection by histogram mode** inverted on exactly the images the
  tool targets. Strongly scattering particles saturate, so their interiors
  pile into one tall histogram spike while the background's shot noise
  spreads across many bins — making the particles the mode. The background
  was then segmented as a single enormous particle and every real particle
  discarded. Replaced with a topological test: background is one connected
  sheet, particles are many separate blobs, so the more fragmented phase is
  the particles.
- **Single-pass OCR silently doubled the scale.** "100 nm" read as "200 nm"
  is a clean factor-of-two error in every size reported afterwards, with
  nothing downstream to catch it, because 200 nm is just as plausible a bar
  as 100 nm. Fixed by running several independent preprocessings and taking
  the majority; vote agreement now feeds the reported confidence.
- **Half-max refinement thresholded the raw image**, so shot noise straddling
  the level flipped pixels independently and produced ragged boundaries,
  which both wrecked the shape descriptors and biased diameters low.

Known limits: particles must be roughly convex for watershed to split them
correctly; heavy aggregates are reported as single objects and flagged by low
circularity rather than silently measured; the half-max option underperforms
the default; and OCR needs a scale bar with a legible burnt-in label, falling
back to pixel units with a warning when none is found.

### Input validation

`analyze()` takes an already-decoded array, not a file path, so "corrupt
image" isn't a decode error at that layer -- it's a malformed array reaching
the pipeline. Before validation was added, each of the following failed
several calls deep with an opaque, implementation-specific error instead of
a message naming the problem: `None` or a non-array (`AttributeError:
'NoneType' object has no attribute 'ndim'`), a 1-D array (an OpenCV
"Invalid number of channels" assertion from the internal RGB-to-grayscale
conversion), an empty array (an OpenCV `!_src.empty()` assertion from
`morphologyEx`), and a NaN-filled float array (silently cast to garbage
`uint8` values with only a `RuntimeWarning`, no error at all). `analyze()`
now checks the array's type, dimensionality, shape and dtype up front and
raises a `ValueError` describing exactly what's wrong.

The file-loading helpers (`nanometrix.io.load_grayscale`, used by both
`cli.py` and `app.py`) have the matching fix one layer up: a truncated or
unidentifiable file used to propagate PIL's own exception
(`UnidentifiedImageError`, or a bare `OSError("Truncated File Read")`,
triggered lazily by `Image.load()`/`np.asarray()` rather than by
`Image.open()` itself) as a raw traceback. It's now caught and re-raised as
a `ValueError` naming the file, and the CLI skips a bad file in a batch
rather than aborting the whole run.

`load_grayscale` also used to silently decode only the first frame of a
multi-page/multi-frame file (PIL exposes `n_frames` for formats like TIFF
that support this, but never warns about the frames it didn't decode). Some
instruments save a z-stack or multi-channel acquisition this way, so
pointing NanoMetrix at one gave a normal-looking result for an arbitrary
single frame with no indication a second frame -- let alone which one was
picked -- existed. `load_grayscale` now rejects these up front with a
`ValueError` naming the file and frame count, the same "fail clearly rather
than guess" rule as every other unusable input above.

### Output format

The CLI's combined-table flag was CSV-only; it now also writes JSON.
`--csv`/`--output` take either a `.csv` or `.json` path, and `--output-format
{csv,json}` overrides whatever the extension would otherwise imply (useful
for an extensionless path, or to force JSON onto a `.csv`-named file). `--csv`
is kept as an alias of `--output` rather than removed, so existing scripts
and the README examples above that predate `--output` keep working unchanged.
JSON is written with `DataFrame.to_json(orient="records", indent=2)` -- a
list of per-particle objects, the same shape `pd.read_json` round-trips and
that a web client can `JSON.parse` directly, as opposed to the default
`to_json()` orientation (one object per column) that neither consumer wants.

**Round-trip gotcha:** reading the JSON output back with plain
`pd.read_json(path)` does *not* reproduce the same dtypes as reading the CSV
output with `pd.read_csv(path)`, even though both came from the exact same
analysis run. `area_px` (a pixel count, so every value is a whole number even
though the column is `float64` in memory and is written as e.g. `12861.0`)
comes back as `int64` from `pd.read_json`'s default type inference, but stays
`float64` from `pd.read_csv` -- `pandas.read_json` silently downcasts any
all-integral float column to an integer dtype, a conversion `read_csv` does
not perform. The values themselves are unaffected (`12861 == 12861.0`), but
the dtype mismatch can break code that assumes one consistent schema across
both export formats (e.g. concatenating a JSON-sourced batch with a
CSV-sourced one). Pass `pd.read_json(path, dtype=False)` to get the same
dtypes `pd.read_csv` gives for every column; `tests/test_cli_output_format.py`
cross-checks both the `dtype=False` round-trip (full dtype + value equality)
and the default-inference discrepancy, so a future pandas release that
changes this behavior would fail the test rather than silently drift.

### Batch summary

Pointing the CLI at a folder already analyses every image in it and can
combine the results into one `--output`/`--csv` table -- but that table is
one row per *particle*, so getting per-image numbers out of a 50-image batch
meant loading it and grouping by `image` yourself. `--summary PATH` writes
the per-image numbers directly: one row per image with its particle count,
calibration (nm/px, OCR source and confidence), the full `SizeStats` table
(mean/median/D10/D50/D90/span/log-normal fit/D32/D43/PDI/CV%/SSA/...), mean
circularity/aspect ratio/solidity, and a warning count -- everything
`result.report()` prints for one image, flattened into a row. A corrupt
image already gets skipped (with a message) rather than aborting the whole
batch; `--summary` now also gives it its own row (`n_particles=0` plus the
error text) instead of letting it disappear from the table the way it
already does from `--output`.

### Static typing

`metrics.py` and `viz.py` are fully type-hinted on their public functions and
pass `mypy --ignore-missing-imports --follow-imports=silent` with zero
issues. Getting there found one real latent bug: `measure_particles()`
computed its pixel-to-nanometre scale factor as
`float(nm_per_px) if calibrated else 1.0`, where `calibrated` is a *separate*
boolean that happens to imply `nm_per_px is not None` -- true at runtime, but
invisible to a type checker, which flagged passing an `Optional[float]` to
`float()`. Harmless in practice (the branch is never taken with `None`), but
the kind of thing that stops being harmless the next time someone edits the
surrounding logic. Fixed by making the `is not None` check part of the
condition itself, so the narrowing is explicit rather than implied.

Running `mypy` over the rest of the package (`nanometrix/`) originally
surfaced five pre-existing errors confined to `synth.py`, all now fixed:

- `SynthResult.labels` was declared `np.ndarray` but defaulted to `None`
  (and is checked with `is None` in the `coverage` property) -- retyped as
  `np.ndarray | None`.
- `_place_particles()` reassigned the `list[int]` variable `kept` to the
  `np.ndarray` returned by `np.asarray(kept, dtype=int)` -- given the ndarray
  its own name (`kept_idx`) instead of reusing the list's.
- `generate()` reused the loop variable `k` from
  `for k, v in overrides.items()` (inferred `str`, since `**overrides` keys
  are always strings) for the Gaussian-blur kernel size a hundred lines
  later, which both broke that assignment (`int` into a `str`-typed name)
  and left `cv2.GaussianBlur` receiving a `tuple[str, str]` where it wants a
  kernel-size `Sequence[int]` -- renamed to `ksize`, fixing both at once.
- `field_`'s first assignment (`np.full(..., dtype=np.float64)`) pinned mypy
  to an overly narrow shape+dtype-parametrised `ndarray` alias, which the
  later `cv2.GaussianBlur` reassignment (a differently-parametrised return
  type) then violated -- resolved with an explicit bare `np.ndarray`
  annotation on the first assignment.

`mypy --ignore-missing-imports --follow-imports=silent nanometrix/` now
reports zero issues across all 9 source files (`nanometrix/_native_deps.py`,
added later for the "OpenCV import check" item below, keeps a clean bill
too). None of this changed
`synth.py`'s runtime behaviour (verified with the existing pytest suite plus
a manual `generate()` smoke check); it's purely type-checker bookkeeping in
the synthetic-micrograph generator used for testing and validation, not the
measurement path.

The `--ignore-missing-imports --follow-imports=silent nanometrix/` run above
stays deliberately narrow (one directory, both flags suppressing untyped
third-party imports and errors from modules it only reaches indirectly).
Running plain `mypy nanometrix/ cli.py app.py validate.py score_external.py`
-- no flags, the whole top-level surface -- used to report only "Library
stubs not installed" for `pandas` and `scipy`, which meant every module
importing either one was silently skipped for *real* type errors, not just
flagged on those two import lines. Adding `pandas-stubs` and `scipy-stubs`
(now in `requirements-dev.txt`) cleared those, and underneath them surfaced
9 real pre-existing errors, all now fixed:

- `profile_pipeline.py`'s two reads of `pstats.Stats.stats` (a real,
  documented, public attribute that mypy's bundled `pstats.pyi` simply
  doesn't declare) -- a typeshed stub gap, not a bug; narrowed with a
  `# type: ignore[attr-defined]` on each line.
- `validate.py`'s `evaluate()` used `res.calibration.nm_per_px` inside a
  ternary guarded by `res.calibration.ok` -- the exact same
  boolean-implies-not-`None` pattern as `measure_particles()` above; fixed
  the same way, by spelling `nm_per_px is not None` into the condition
  itself.
- `validate.py`'s `exp_splitter_timing()` built a per-row `dict` that
  included `cfg.seed` (typed `int | None` on `SynthConfig`, though the only
  caller feeding this loop always passes a concrete seed); a plain `dict`
  has one value type for every key, so that lone `None` possibility
  widened the type of unrelated keys too and broke the arithmetic on
  `watershed_seconds`/`erosion_seconds` several lines later. Fixed with an
  `assert cfg.seed is not None` (documenting and checking the real
  invariant, not just silencing the checker) plus an explicit
  `dict[str, int | float]` annotation.

`pytesseract` remains unresolved in the plain run (an `import-untyped`
error) -- confirmed no `types-pytesseract`/`pytesseract-stubs` package
exists to install, unlike `pandas`/`scipy`, which is exactly why the clean
`nanometrix/` run above already works around it with
`--ignore-missing-imports`.

Adding `pycocotools` as an optional dependency (see "Real-micrograph
scoring harness" below) reopened the same question: a `types-pycocotools`
package does exist on PyPI (unlike `pytesseract`'s), so it's pinned in
`requirements-dev.txt` too rather than left as an `import-untyped` gap.
Its stub declares `decode()`'s argument as a private, `@type_check_only`
`_EncodedRLE` `TypedDict` that can't be imported at runtime to annotate a
variable with -- a plain `dict[str, Any]` built in a separate statement and
then passed in is *not* assignable to it even with the identical shape
(TypedDict matching is structural only for a dict literal mypy can check
directly against the expected parameter type). `_compressed_rle_to_mask()`
works around this by passing the dict literal straight into
`mask_utils.decode(...)` at the call site instead of binding it to a
variable first -- no `# type: ignore` needed, since the actual shape was
always correct.

### Doctest examples

`measure_particles()`, `specific_surface_area()` and `summarize_sizes()` in
`metrics.py`, and `parse_label()` in `calibration.py`, now carry runnable
doctest-style examples in their docstrings -- chosen as the module's
most-called public functions (by reference count across `pipeline.py`,
`cli.py` and the test suite), and ones whose examples can be deterministic
without an image, Tesseract or a GPU. `calibrate()` was deliberately left
out: a meaningful example needs a real scale-bar image and Tesseract OCR,
whose read is not guaranteed bit-for-bit reproducible across OCR engine
versions, which would make the doctest itself flaky rather than a reliable
usage example.

Two numeric traps the examples needed to route around: `round()` on a value
pulled from a pandas `DataFrame` column returns a numpy scalar
(`np.float64`), whose `repr()` under numpy >= 2.0 is `np.float64(11.28)`, not
`11.28` -- so the measure_particles examples cast to `float()` before
rounding, matching what `SizeStats`'s fields already do internally. And a
10x10 pixel square's equivalent circular diameter (ECD, from area) is
*larger* than its side length and its circularity is below 1 -- expected,
not a bug: a square has more perimeter than a circle of the same area, which
is exactly what circularity measures.

These examples are wired into the test suite (not just decorative) by
`tests/test_doctests.py`, which runs `doctest.testmod()` against both
modules and fails if an example's output goes stale. It collects only these
two modules rather than enabling pytest's blanket `--doctest-modules`, so a
`>>>` appearing in another module's explanatory (non-runnable) docstring
text -- several modules in this codebase use `>>>`-free prose instead, but
nothing rules out one doing so later -- can never be mistaken for a test.

### Watershed peak-distance tuning

`segmentation.py`'s watershed split finds one marker per particle by taking
local maxima of the distance transform at least `peak_min_distance_frac *
estimated_radius_px` apart; two markers closer than that collapse into one,
so a lower value splits more aggressively. It defaulted to 0.55, chosen
without reference to the packing-density sweep that `validate.py` now
produces. Sweeping it against that exact sweep (`outputs/validation_results.csv`,
`n_particles_cfg` 130/160, the two points where accuracy was already known to
degrade) shows the old default was over-splitting, not under-splitting: a
closer pair of markers cuts the watershed boundary through a particle's own
interior rather than its true neighbour-to-neighbour contact, which undersizes
both resulting fragments and pulls the population median down.

| peak_min_distance_frac | Recall @130 | Precision @130 | D50 err @130 | Recall @160 | Precision @160 | D50 err @160 |
|---|---|---|---|---|---|---|
| 0.55 (old default) | 91.6% | 88.8% | −3.8% | 89.9% | 88.9% | −2.8% |
| 0.60 | 90.2% | 91.4% | −3.1% | 88.2% | 91.8% | −2.0% |
| 0.65 | 90.2% | 92.9% | −2.9% | 87.1% | 94.3% | −1.5% |
| **0.70 (new default)** | **88.8%** | **95.3%** | **−2.2%** | **86.5%** | **96.0%** | **−1.1%** |
| 0.75 | 87.9% | 96.1% | −1.8% | 86.5% | 97.5% | −0.6% |
| 0.80 | 87.6% | 97.5% | −1.1% | 85.1% | 98.0% | +0.0% |

The trade-off is monotonic in both directions: raising the value keeps
recovering size accuracy and precision all the way to 0.80, at a continuing
recall cost. 0.70 was picked as the point past which precision and D50 error
stop improving quickly (mean abs. per-particle size error at 160 particles:
2.10% at 0.55, down to 2.06% at 0.70, 2.03% at 0.80 -- most of the easy gain
is already had by 0.70) while recall is still within a few points of the old
default, rather than pushed to the extreme that buys the least additional
accuracy for the most additional recall.

Checked for regressions elsewhere before adopting: the baseline, electron-dose
and spatial-resolution sweeps (all well below the ~68% coverage where this
matters) are unchanged or very slightly improved -- e.g. the dose=8
(heaviest-noise) point improves from −9.5% to −2.2% D50 error, since noise
also fragments distance-transform peaks the same way crowding does. The
boundary-criterion A/B (global Otsu vs. half-maximum, both at ~39% and ~20%
coverage, well under the regime this change targets) is unaffected to two
decimal places and Otsu still wins by the same margin, so neither of the
README's two existing boundary-criterion tables needed to change.

### Docker image

`Dockerfile` builds a `python:3.11-slim` image with `tesseract-ocr` (the OCR
engine `pytesseract` wraps) and `libgl1`/`libglib2.0-0` (dynamically linked
by `opencv-python`'s `cv2` import even in headless use, and absent from the
slim base) installed alongside `requirements.txt`, so the CLI runs with no
manual Tesseract install -- the one `pip install` doesn't cover, per
`CONTRIBUTING.md` step 3. The default `CMD` runs `--demo`; pass any `cli.py`
arguments to `docker run` to override it, e.g. mounting a directory of real
micrographs read-only and writing figures back out:

```bash
docker run --rm -v "$PWD/samples:/data" -v "$PWD/outputs:/app/outputs" \
    nanometrix /data/sem_au_40nm.png --material Au
```

This sandbox's network policy blocks pulls from Docker Hub
(`registry-1.docker.io`), so `docker build` itself could not be run or
verified here. What was verified directly instead: the exact three system
packages above are already present on this machine (confirming the apt
package names resolve and are sufficient -- `libglib2.0-0`, not Ubuntu's
`libglib2.0-0t64`, matches Debian bookworm, which `python:3.11-slim`
currently uses) and, in a fresh venv with only `requirements.txt` installed,
`python cli.py --demo`, `python cli.py samples/sem_au_40nm.png` and the full
`pytest` suite (86 tests) all pass. Whoever next has Docker Hub access
should do one real `docker build` + `docker run` to close the loop on the
build step itself.

### Confidence threshold

`analyze()` already warns, inside `result.report()`, when a scale bar was
read by OCR at confidence below a fixed 0.45 -- but that warning is only a
line of text, with no way for an automated caller (CI, a batch job) to act
on it, and no way to ask for a stricter (or looser) bar than 0.45. The CLI's
`--confidence-threshold 0-1` flag adds both: for each image whose scale bar
was read by OCR (as opposed to `--nm-per-px`, or a bar that could not be
read at all -- neither carries a meaningful *OCR* confidence to compare),
if its confidence falls below the given value, the CLI prints a message
naming the image, its confidence and the threshold to stderr, and the whole
run's exit code becomes 1 -- the same "report it, keep analysing the rest of
the batch, fail at the end" pattern already used for a corrupt image (see
"Input validation" above). The two bars are independent: `analyze()`'s own
0.45 warning still fires regardless of what `--confidence-threshold` is set
to, or whether it is passed at all.

```bash
python cli.py samples/ --confidence-threshold 0.6   # fail the run below 0.6
```

Verified against a real sample rather than a mocked-up confidence value:
`samples/sem_dense_40nm.png`'s scale bar genuinely reads with split OCR
votes (deterministically, every run) at confidence 0.56, so
`--confidence-threshold 0.6` reports and fails on it while
`--confidence-threshold 0.4` does not, and the cleanly-read samples never
trip a reasonable threshold. See `tests/test_cli_confidence_threshold.py`.

### Segmentation quality threshold

`--confidence-threshold` makes OCR confidence scriptable, but the other
half of `analyze()`'s fixed-bar warnings -- mean particle circularity below
0.80, the main symptom of touching particles that the watershed split did
not fully separate -- was still only a line of text inside `result.report()`
/`result.warnings`, with no exit code a CI run or batch job could key off,
and no way to ask for a stricter (or looser) bar than the hardcoded 0.80.
`--min-circularity 0-1` closes that gap the same way `--confidence-threshold`
did: for each image with at least one measured particle, if its mean
circularity falls below the given value, the CLI prints a message naming
the image, its circularity, the threshold, and the segmentation's own
rejection counts (`N rejected on size/shape, M kept`) to stderr, and the
whole run's exit code becomes 1 -- the same "report it, keep analysing the
rest of the batch, fail at the end" pattern used for a corrupt image and for
`--confidence-threshold`. The two CLI thresholds are independent of each
other and of `analyze()`'s own fixed 0.80 warning, which still fires
regardless of what `--min-circularity` is set to or whether it is passed at
all. An image with zero surviving particles already gets its own
unconditional "No particles survived..." warning from `analyze()`, so
`--min-circularity` has nothing to add there and does not also fire.

```bash
python cli.py samples/ --min-circularity 0.90   # fail the run below 0.90
```

Verified against a real sample rather than a mocked-up circularity value:
`samples/sem_dense_40nm.png` is dense enough that its watershed split
leaves 3 particles merged or irregular, so it segments at mean circularity
~0.889 deterministically, which `--min-circularity 0.90` reports and fails
on while `--min-circularity 0.80` does not; the other four bundled samples
all segment above 0.92 and never trip a reasonable threshold. See
`tests/test_cli_min_circularity.py`.

### Parallel batch processing

Each image's analysis (OCR, segmentation, measurement, figure saving) was
already fully independent of every other image's, but a folder of images ran
through them one at a time, with per-image runtime dominated by Tesseract
OCR and watershed segmentation. `--workers N` spreads a folder/multi-file
run across up to `N` worker processes with `concurrent.futures
.ProcessPoolExecutor`, calling the same unmodified `analyse_one()` in each
worker rather than changing what gets computed. Futures are submitted for
every file up front and then resolved back in the original file order (not
completion order), so the returned particle table and `--summary` rows are
identical to a `--workers 1` run, just produced faster -- the only thing
shared between workers is the output directory, and each image writes its
own uniquely-named `{stem}_*` files there, so concurrent writes never
collide. A corrupt image still gets caught, reported to stderr and given its
own `--summary` row instead of taking the pool down, the same as the
sequential path. `--workers` only changes anything when there is more than
one file to spread across processes; a single image always runs in-process
regardless of the flag.

```bash
python cli.py samples/ --workers 4 --summary batch_summary.csv
```

Verified against the real `samples/` folder (5 images): a `--workers 1` run
and a `--workers 4` run produce byte-identical `--output` and `--summary`
tables once sorted by image (`tests/test_cli_workers.py`), and the parallel
run is measurably faster end-to-end (11.1 s -> 7.9 s locally on 5 images --
the gain grows with folder size, since each process's fixed startup cost is
paid once). `ProcessPoolExecutor` defaults to `fork` on Linux, which is the
standard, lower-overhead choice for this kind of CPU-bound batch job (the
alternative, `spawn`, re-imports the full scientific-Python stack -- numpy,
scipy, OpenCV, pandas, matplotlib -- in every worker, which would eat most
of the gain on a folder this size).

### Scale-bar OCR troubleshooting

The single most common real-world OCR failure is not a misread digit -- it
is a label positioned too close to the bar it describes, which several
instrument vendors' default annotation layouts do. Measured directly against
`calibrate()` with a real Tesseract install (not a mocked-up result),
shrinking the vertical gap between the label text and the bar graphic above
it breaks the read in two distinct ways rather than one:

```
gap      geometry stage          calibrate() result
16 px    bar found                ok, '100 nm' read, confidence 0.67
 8 px    bar found                ok, '100 nm' read, confidence 0.80
 7 px    bar found                FAILS: "scale bar found but label unreadable"
 6 px    bar found                FAILS: "scale bar found but label unreadable"
 5 px    bar NOT found            FAILS: "no scale bar found"
 0 px    bar NOT found            FAILS: "no scale bar found" (label merges into the bar)
```

With the label merely close to the bar, `_bar_candidates()` still finds the
bar as its own connected component, but every preprocessing variant in
`_ocr_votes()` fails to parse a value out of the cropped region, so
`calibrate()` gives up with `note="scale bar found but label unreadable"`.
Push the label closer still and its pixels touch the bar's: OpenCV's
connected-components step now merges bar and text into one blob, which fails
`_bar_candidates()`'s solid-rectangle check (`fill < 0.72`) and is discarded
before OCR ever runs, giving `note="no scale bar found"` instead. Tesseract
itself is only responsible for the first of these; the second is the bar
*geometry* detector giving up first. See
`tests/test_calibration_label_overlap.py`, which pins both failure messages
(and a clean read at a normal gap, as a control) against the project's own
synthetic image generator.

Either way, `calibration.nm_per_px` comes back `None` and nothing in
nanometrix recovers the true scale automatically -- the fix is reading the
number off the label by eye (or from the instrument's own metadata, where
available) and supplying it directly, which also still locates and masks the
bar so a tight label doesn't corrupt particle segmentation either:

```bash
python cli.py micrograph.png --nm-per-px 0.37     # value read off the label by eye
```

```python
calibrate(image, manual_nm_per_px=0.37)           # same thing as a library call
```

### Environment check (`--check`)

Scale-bar OCR fails in two distinct, independent ways that `pip install -r
requirements.txt` alone does not rule out: `pytesseract` not importable at
all, or importable but unable to launch the Tesseract *binary* it wraps
(missing, or not on `PATH` -- see CONTRIBUTING.md step 3). Before this
backlog item, neither failure surfaced on its own: `nanometrix/calibration.py`'s
`_ocr_votes()` deliberately swallows both (`except Exception: return votes`,
so a missing OCR engine degrades to pixel-only output with a warning instead
of crashing), which means a broken OCR environment was only ever visible as
`note="scale bar found but label unreadable"` on *every* image -- identical
to what a genuinely hard-to-read label also produces, with nothing to tell
the two apart.

```bash
python cli.py --check
```

exits 0 and prints `pytesseract is importable and Tesseract <version> runs.`
when OCR is usable, or exits 1 and prints which of the two steps failed plus
a one-line fix pointing at CONTRIBUTING.md (or the bundled Docker image,
which already has Tesseract installed) when it isn't -- without needing an
image or `--demo`, so it's a fast check to run (or script into CI) before a
real batch. The underlying probe is `nanometrix.calibration.check_tesseract()`,
which returns a `TesseractCheck(ok, detail, fix)`; `cli.py --check` is a thin
wrapper that prints it and maps `ok` to an exit code. See
`tests/test_cli_check.py`, which pins both failure modes (missing
`pytesseract` import and a `tesseract_cmd` that can't be launched) alongside
the real working-install case already exercised by every other OCR test in
the suite.

### OpenCV import check

`--check` above is a *pre-flight* probe: it runs before anything depends on
Tesseract, because every OCR call site already degrades gracefully without
it. OpenCV (`cv2`) has no equivalent -- `calibration.py` and
`segmentation.py` both need it unconditionally -- so there's no
reduced-functionality path to probe ahead of, and no point adding a
`--check`-style flag for it: `from nanometrix import ...` has already
either imported `cv2` successfully or failed before `cli.py`'s argparse (or
Streamlit) gets a chance to run anything, `--check` included. On a machine
missing the system packages `opencv-python` needs at import time even for
headless use (`libgl1`, `libglib2.0-0` -- see the Dockerfile), that failure
used to surface as a bare `ImportError: libGL.so.1: cannot open shared
object file: No such file or directory`, as a raw traceback, with nothing
to say it's a missing *system* package rather than a missing pip package or
a nanometrix bug.

`nanometrix/_native_deps.py`'s `require_cv2()` is now the one place both
modules import `cv2` through (`cv2 = require_cv2()`, replacing a bare
`import cv2` in each), so that `ImportError` is caught and re-raised with
the package names and the fix attached, still naming the original
underlying error rather than hiding it:

```
nanometrix needs OpenCV (cv2), but it failed to import: libGL.so.1: cannot
open shared object file: No such file or directory
this is almost always a missing SYSTEM package, not a missing pip package:
opencv-python needs libGL.so.1 and glib at import time, even for headless
use with no display. On Debian/Ubuntu: 'apt-get install -y libgl1
libglib2.0-0' (the exact two packages the bundled Dockerfile installs for
this reason -- or use that image directly). See CONTRIBUTING.md's 'Common
setup problems' section.
```

This sandbox already has both system packages installed, so the missing
case can't be reproduced by actually uninstalling anything without taking
down every other cv2-dependent test in the suite; `tests/test_native_deps.py`
instead uses the same `sys.modules[name] = None` trick `test_cli_check.py`
already uses for a missing `pytesseract` (setting `sys.modules["cv2"] =
None` makes a plain `import cv2` raise `ImportError` the same way a missing
shared library would) to pin the message, that the original exception is
preserved as `__cause__`, and that both `calibration.py` and
`segmentation.py` go through this one wrapped import rather than each
risking a bare one of their own.

### App smoke tests

`cli.py` and the library API (`analyze()`) both had end-to-end coverage via
`tests/test_pipeline_smoke.py`; `app.py`, the Streamlit UI, had none. Added
`tests/test_app_smoke.py`, which drives the real script with
`streamlit.testing.v1.AppTest` (a "bare mode" run -- no `streamlit run`, no
browser) rather than testing `app.py`'s logic indirectly through `analyze()`
alone, since the UI's own wiring (widget defaults, the demo-vs-upload
branch, error rendering) is exactly what a unit test of `analyze()` can't
see.

Two paths are exercised: the default synthetic demo image, which the
sidebar's "use a synthetic demo image" checkbox turns on automatically when
no file is uploaded (`value=uploaded is None`), and every bundled
`samples/*.png` micrograph uploaded through `st.file_uploader` the way a
user would -- `AppTest`'s `FileUploader.set_value()` accepts real
`(filename, bytes, mime_type)` data, so this runs the genuine pipeline
(real scale-bar OCR included) rather than a mocked one, and checks that
calibration actually succeeded (a `D50 (nm)` metric, not a silent fallback
to pixel units) rather than only that nothing raised. A third test uploads
a file that isn't a decodable image and checks it surfaces as the app's own
`st.error(...)` + `st.stop()` (the same `load_grayscale` `ValueError` path
`cli.py` and the library already have regression tests for), not an
uncaught traceback in the UI.

### Direct `viz.py` tests

`overlay_figure`, `distribution_figure` and `shape_figure` previously had no
direct tests -- only indirect coverage via `test_app_smoke.py` (renders the
app, checks nothing raises) and `test_pipeline_smoke.py`'s check on
`result.report()`'s text. Added `tests/test_viz.py`, which calls each
function directly on small synthetic particle data (disks drawn into
labelled arrays, the same approach `tests/test_metrics.py` uses) and
asserts the returned `matplotlib.figure.Figure`'s axis/artist counts: one
contour line per particle in `overlay_figure`, a colorbar axes only when at
least one particle has a finite diameter to colour by, one scatter
collection with the right number of points in `shape_figure`, and the
histogram/fit/percentile line counts in `distribution_figure` with and
without a `SizeStats` argument.

`viz.py` turned out to define three figure-building functions, not four --
there is no separate "report panel" figure. The fourth thing the backlog
item had in mind, "whichever draws the report panel", is
`AnalysisResult.report()` / `metrics.format_report()`, which render a
*text* report, not a `Figure`; that's already covered by
`test_pipeline_smoke.py` and `test_cli_output_format.py`'s checks on
`result.report()`'s string output, so there was nothing further to add
for it here.

Edge cases covered directly: a single particle (`overlay_figure`'s contour
count, `distribution_figure`'s histogram/percentile lines, and
`shape_figure`'s single-point scatter all still need to not raise when
there's exactly one value to work with -- e.g. a one-sample bootstrap CI
or a single-bar histogram), an empty particle table (all three functions
have an explicit "no particles" placeholder path instead of raising on
an empty array or `DataFrame`), a `diameters` array that doesn't line up
1:1 with the segmented regions (`overlay_figure` falls back to pixel-area
sizes rather than mismatching labels to diameters), and an uncalibrated
table (`ecd_nm` all `NaN`, so `shape_figure` falls back to `ecd_px` and
pixel units). 16 new tests, full suite now 155.

### External boundary-detection seam

`exp_boundary_detector()` (see "Boundary-detection step swap" under
Validation) backed the "Possible extensions" claim that `validate.py`'s
harness doesn't care which segmenter produced the particle labels — but it
only ever flipped `SegmentationParams.split_touching` to `False`, disabling
the *existing* watershed splitter. That is a config change inside
`segmentation.py`, not evidence that a genuinely separate implementation can
sit behind the same seam.

`segmentation.py`'s own split step is now pulled out into its own function,
`_split_watershed(binary, radius_px, params)`, and `SegmentationParams`
grows a `split_fn` field: `None` (the default) keeps using
`_split_watershed`, exactly as before, but setting it to any other callable
with the same `(binary, radius_px, params) -> labels` signature swaps in a
different contact-splitting algorithm — through `analyze(image, params=...)`
unchanged, no new top-level argument needed. `split_touching` still decides
*whether* to split at all; `split_fn` decides *how*, once splitting is on.

`nanometrix/contact_splitters.py` is the worked example: `erosion_split`, a
classical connected-components-plus-erosion splitter (one of the two
alternatives the backlog item itself suggested). It erodes the binary mask
by roughly a particle radius (`SegmentationParams.erosion_radius_frac`,
default 0.35, playing the same role `peak_min_distance_frac` plays for
watershed) so that touching particles' narrow necks disappear before their
interiors do, labels the surviving connected components as seeds, then
assigns every foreground pixel of the *original*, un-eroded mask to its
nearest seed with one call to `scipy.ndimage.distance_transform_edt`'s
index-returning mode — a nearest-seed (Voronoi-style) growth, not a flood.
It calls neither `skimage.segmentation.watershed` nor
`skimage.feature.peak_local_max`, and does not import `segmentation.py` at
all (it reads `erosion_radius_frac` off whatever `params` object it is
given via `getattr`, with the same 0.35 fallback, so it has no runtime
dependency on `SegmentationParams` either). When erosion removes a
particle's seed entirely — too large an `erosion_radius_frac` relative to
the particle — it falls back to one seed per surviving un-eroded component
rather than silently dropping the particle.

Verified both in isolation and through the pipeline: `tests/test_contact_splitters.py` (10 new tests, full suite now 174) pins `erosion_split()`'s
own behaviour directly on synthetic binary masks (separates a modestly
touching pair, leaves a deeply-overlapping pair merged — a genuine, expected
limitation relative to watershed, not a bug — never touches pixels outside
the input mask, and falls back correctly under over-erosion), and separately
confirms `segment(image, params=SegmentationParams(split_fn=erosion_split))`
produces sane, contiguous labels end to end while `split_fn=None` remains
bit-for-bit identical to the pre-existing watershed path (confirmed by
re-running the full pre-existing suite after the refactor: all 164
previously-passing tests still pass, unchanged). `exp_boundary_detector_erosion()` in `validate.py` runs this splitter through the same
packing-density sweep `exp_boundary_detector()` uses for the
`split_touching=False` comparison; the measured numbers are in
"Boundary-detection step swap" under Validation.

### Large-image profiling (and why tiling isn't the fix)

`cli.py --workers` (see "Parallel batch processing" above) parallelises
*across* images in a folder, but a single very high-resolution micrograph
still runs end to end on one core, and the obvious next idea is to tile that
one image across workers too. `profile_pipeline.py` exists to check that
idea against real numbers before acting on it, because the intuitive target
-- the watershed contact-splitting stage -- is exactly the one stage tiling
cannot touch safely: a touching pair that straddles a tile boundary would be
cut as two separate blobs by a naive per-tile watershed, silently
reintroducing the touching-particle sizing bias this tool exists to avoid.

It profiles `analyze()` with `cProfile` on a representative large, densely
packed synthetic image, then attributes time to pipeline stage by reading
`pstats`' call-graph data directly (the same information its interactive
`print_callees()` shows) rather than merging same-named leaf calls from
different call sites -- `segmentation.py`'s own shape/border rejection loop
and `metrics.measure_particles()` both call `reg.solidity`, and the two are
kept separate. Measured on a 4096x3072 px (12.6 MP) image with 1,100 placed
particles (mean of 3 seeds, this machine):

| Stage | seconds | % of total |
|---|---:|---:|
| Contact splitting (distance transform + watershed) | 2.566 | 33.2% |
| Per-particle measurement (`measure_particles()`) | 2.897 | 37.5% |
| Shape/border rejection filtering (`segment()`'s own regionprops pass) | 1.291 | 16.7% |
| Scale-bar calibration (OCR) | 0.442 | 5.7% |
| Preprocessing (CLAHE + denoise + threshold + morphology) | 0.313 | 4.1% |
| Polarity detection | 0.115 | 1.5% |
| Population statistics | 0.030 | 0.4% |
| Other / pipeline + cProfile overhead | 0.066 | 0.9% |
| **Total** | **7.719** | |

For comparison, the same breakdown at a typical sample resolution (1024x768
px, 70 particles, the `samples/` default) flips the picture: OCR is a
**fixed** per-image cost (one small scale-bar crop, independent of the full
image's resolution), so at this size it is 51.3% of a much smaller total
(0.710 s), while watershed drops to 13.6% and measurement to 20.8%. Run
`python profile_pipeline.py --width 1024 --height 768 --n-particles 70
--repeats 3` to reproduce.

What this means for tiling, concretely:

- The two stages that actually dominate a large image (watershed splitting
  and per-particle measurement, together ~71% of the total) are the two
  *least* safe to tile naively. Watershed needs the whole connected
  foreground region to place markers and grow them correctly; measurement
  (`regionprops`) already operates per labelled particle, after
  segmentation has produced final, correct labels -- tiling the *image*
  gains it nothing, since its cost is driven by particle count, not by
  being handed one large array instead of several small ones.
- If parallelism is still wanted for a single huge image, the safe seam is
  **not** the image at all: segment once (the only genuinely
  position-dependent stage), then split the final particle labels across
  worker processes for the already-independent per-particle steps (the
  rejection-filter regionprops pass and `measure_particles()`, 54% of the
  total between them) -- each worker measuring a disjoint subset of
  particle labels on the same label image, with no risk of cutting a
  particle in half. That is a real, bounded follow-up; it is not
  implemented here, since this item's job was to find out whether tiling
  the image was even the right idea before building it (it is not).
- Profiling also surfaced a genuine, previously-unknown inefficiency:
  `segment()`'s own rejection-filter loop and `measure_particles()` each
  independently compute `reg.solidity` (and therefore the same expensive
  convex-hull-based point-in-polygon test, `skimage.morphology
  .convex_hull_image` / `grid_points_in_poly`) for every surviving
  particle -- the single most expensive per-particle operation in the
  whole pipeline, done twice. See "Solidity/Feret caching" below, where
  this was fixed.

### Solidity/Feret caching

The duplicate convex-hull computation the profiling above found was real,
but fixing it took one more step than it first looked like.
`SegmentationResult` now carries `solidity_by_label`, a `label -> solidity`
map built from the same `regionprops` pass `segment()`'s shape-rejection
filter already runs (it needs `reg.solidity` to decide what to keep), and
`measure_particles()` accepts it and reuses the cached value instead of
calling `reg.solidity` on a freshly-built `RegionProperties` instance for
the same particle a second time.

That alone turned out not to save any measurable time. `measure_particles()`
also computes `reg.feret_diameter_max` for every particle (the `feret_max_nm`
column), and `feret_diameter_max` depends on exactly the same convex hull as
`solidity` does (`image_convex`, via `skimage.morphology.convex_hull_image`)
-- so even with solidity cached, `measure_particles()` still built the hull
from scratch for Feret regardless, and accessing the (already free) cached
solidity value afterwards saved nothing. A direct timing comparison on a
1,100-particle synthetic image confirmed this: `measure_particles()` with
only solidity cached ran in 2,334 ms, against 2,231 ms with no cache at all
-- no real difference, within noise.

So `SegmentationResult` also carries `feret_max_px_by_label`, computed in
the same loop, right after solidity: by that point `reg.solidity` has
already forced the hull to be built and cached on that `RegionProperties`
instance, so reading `reg.feret_diameter_max` immediately afterwards is a
small marginal cost (contour tracing + a pairwise-distance max over the
hull boundary), not a second hull build. `measure_particles()` only skips
the hull entirely once *both* cached values are supplied for a label; see
its docstring. Both caches describe the pre-refinement shape, so
`pipeline.analyze()` only passes them through when `refine_boundaries` is
`False` (the default) -- `refine_half_max()` re-cuts every particle's
boundary, which would make a reused value silently wrong for a shape that
no longer exists.

With both caches wired in, the same 1,100-particle comparison:
`measure_particles()` dropped from 2,231 ms (no cache) to 467 ms (both
cached) -- a 4.8x speedup on that stage alone. End to end,
`profile_pipeline.py --repeats 5 --seed 10` (same image, same five seeds,
before vs. after) measured:

| | before | after |
|---|---:|---:|
| Mean `analyze()` wall time | 8.062 s | 7.199 s (**-10.7%**) |
| Per-particle measurement (`measure_particles()`) | 2.906 s (36.0%) | 0.803 s (11.2%) |
| Shape/border rejection filtering (`segment()`'s own pass) | 1.329 s (16.5%) | 2.226 s (30.9%) |

(Adding the new `reg.feret_diameter_max` call to `segment()`'s rejection
loop meant also adding it to `profile_pipeline.py`'s own stage-attribution
label set -- the same kind of fix this item's "Large-image profiling"
investigation made necessary elsewhere; leaving it out would have silently
misattributed that cost to "Other" instead of "Shape/border rejection
filtering", which is exactly where it belongs since it is now a direct
callee of `segment()`.)

Per-particle measurement fell by 72%; shape/border rejection filtering grew
by roughly the same amount it fell, since the convex-hull work neither stage
can avoid (Feret needs it, solidity needs it) now happens once, in
`segment()`, instead of twice. The *total* across the two stages barely
moved (4.235 s before vs. 3.029 s after) -- that net reduction, not either
stage's number in isolation, is the actual duplicate work removed. The full
suite's own numbers (`tests/test_solidity_reuse.py`) pin the main finding
directly: caching solidity alone leaves the hull computation untouched;
caching both removes it entirely, with no change to any reported value.

### Profiling the alternative splitter (erosion vs. watershed)

"External boundary-detection seam" above and "Boundary-detection step swap"
under Validation cover `nanometrix.contact_splitters.erosion_split`'s
*accuracy* against the default watershed splitter, with direct unit tests
and a `validate.py` experiment behind both. Its *speed* was never measured,
even though "Large-image profiling" above exists precisely to measure
pipeline-stage cost rather than assume it. `profile_pipeline.py` now takes a
`--splitter {watershed,erosion}` flag, and a `--compare-splitters` flag that
runs both on the same seeded image(s) -- identical `SegmentationParams` apart
from `split_fn`, so the splitter is the only variable -- and prints their
"Contact splitting" stage times side by side.

The "Contact splitting" stage itself no longer hard-codes `_split_watershed`
as the only function it looks for: `profile_once()` reads the active split
function's own `__name__` off the `SegmentationParams` it was given (falling
back to `segmentation.py`'s built-in default when `split_fn` is `None`, the
same resolution `segment()` itself does) and matches the call graph against
*that*, so the same attribution logic now generalizes to any `SplitFn`
wired in through that seam, not just the two profiled here.

`python profile_pipeline.py --repeats 3 --seed 10 --compare-splitters` on
the same representative 4096x3072 px (12.6 MP), 1,100-particle image
"Large-image profiling" above used (mean of 3 seeds):

| Splitter | Contact splitting (s) | `analyze()` total (s) | % of total |
|---|---:|---:|---:|
| watershed (default) | 4.077 | 9.281 | 43.9% |
| erosion | 2.232 | 7.387 | 30.2% |

`erosion_split` is genuinely cheaper, not just simpler: 2.232 s vs.
watershed's 4.077 s, 0.55x the time (45% less) spent splitting contacts on
this image, and total `analyze()` wall time drops with it (7.387 s vs.
9.281 s) since every other stage costs the same either way. That is
consistent with the algorithm itself -- one erode, one connected-components
labelling pass, and one `distance_transform_edt` nearest-seed assignment,
against watershed's smoothed distance transform, `peak_local_max`, and a
full marker-controlled flood -- but it was measured here, not assumed, the
same way "Large-image profiling" measured the tiling question above instead
of guessing.

That single-density measurement left exactly the question BACKLOG.md asked
open: is 45% real across densities, or an artefact of how much splitting
work this one, dense, 1,100-particle image forces? `profile_pipeline.py
--density-sweep N1 N2 ...` answers it by running the identical comparison at
several `--n-particles` values on the same 4096x3072 canvas instead of just
one:

```bash
python profile_pipeline.py --repeats 3 --seed 20 --density-sweep 150 700 1100 1700
```

| `n_particles` | coverage | watershed (s) | erosion (s) | erosion/watershed |
|---:|---:|---:|---:|---:|
| 150 | 6.3% | 0.860 | 1.895 | 2.20x (slower) |
| 700 | 29.2% | 1.859 | 2.160 | 1.16x (slower) |
| 1,100 | 46.0% | 2.780 | 2.317 | 0.83x (faster) |
| 1,700 | 66.0% | 4.017 | 1.996 | 0.50x (faster) |

The 45% figure does not generalize — it reverses. At low density
`erosion_split` is *slower* than watershed, not faster (2.20x the time at
6.3% coverage), and only overtakes it somewhere between ~30% and ~45%
coverage; past that crossover the gap widens in erosion's favour as density
keeps climbing (0.50x, i.e. faster still, at 66%). This tracks where each
algorithm actually spends its time: `_split_watershed`'s `peak_local_max()`
call and marker-controlled flood cost more the more particles (and touching
pairs) there are to find and separate, while `erosion_split`'s cost is
dominated by two whole-image, roughly fixed-cost operations (`cv2.erode`,
one `distance_transform_edt`) that scan the same 12.6 MP canvas regardless
of how many particles sit on it — consistent with its wall time staying
roughly flat (1.9-2.3 s) across a sweep where watershed's climbs from under
a second to over four. Below the crossover, erosion has nothing to offer:
"Boundary-detection step swap" already found its recall merely tracks
watershed's at low density anyway, so there was no accuracy reason to pick
it there either, and now there is no speed reason.

This also corrects where the practical recommendation below should point.
The live option is not the sparse end (assumed in an earlier version of this
section, never actually measured) but the moderate-to-high density band,
roughly 45-65% coverage, where `erosion_split` is both faster (this sweep)
and still close on recall (89.4% vs. 97.6% at 60% coverage,
"Boundary-detection step swap" above) — not the very top of the range
(68-71% coverage), where it is fastest of all but a faster wrong answer
isn't worth having: "Boundary-detection step swap" already found its recall
has fallen well behind watershed's there (63.4% vs. 88.8%). This does not
flip the default anywhere in the sweep. `tests/test_profile_pipeline.py`
pins the new attribution logic directly (the "Contact splitting" stage
reports `erosion_split`'s own name and never silently falls back to
watershed's) and runs `main()` end to end for `--splitter erosion`,
`--compare-splitters`, and `--density-sweep`, in addition to the existing
`--splitter watershed` (default) coverage.

### Locating the splitter crossover precisely, and that it moves with canvas size

The sweep above bracketed the erosion/watershed crossover to somewhere
between ~30% and ~45% coverage, from 4 sample points on one 4096x3072 px
canvas -- a bracket, not a located value, and a one-off number typed into
this README rather than something the regression suite tracks over time.
`validate.py`'s new `exp_splitter_timing()` closes both gaps: it reuses
`exp_density()`'s own 7-point packing-density grid (`_density_sweep_configs()`,
factored out of `exp_density()` so the two can never silently drift apart)
and profiles each rendered image's contact-splitting time under both
splitters with `profile_pipeline.profile_once()` -- the same measurement
`--density-sweep` itself uses, not a separately hand-rolled timer. Since it
is a `validate.py` experiment, it is written to
`outputs/splitter_timing_results.csv` and re-run by `python validate.py`
like every other one here, so a future change to either splitter (or to the
grid) moves this number instead of leaving the old one stale.
`find_crossover_coverage()` locates the crossover by linearly interpolating
between the two grid points whose ratio straddles 1.0; `tests/test_validate.py`
pins that interpolation (and the "no crossover in range" and "exact tie"
edge cases) against small synthetic tables, independent of real profiling
noise.

Run for real (`python validate.py`, 5 seeds, the full default grid):

| `n_particles` | coverage | watershed (s) | erosion (s) | erosion/watershed |
|---:|---:|---:|---:|---:|
| 12 | 7.3% | 0.035 | 0.092 | 2.75x (slower) |
| 25 | 15.0% | 0.057 | 0.103 | 1.81x (slower) |
| 45 | 27.7% | 0.068 | 0.101 | 1.48x (slower) |
| 70 | 43.5% | 0.089 | 0.103 | 1.16x (slower) |
| 100 | 60.4% | 0.113 | 0.105 | 0.93x (faster) |
| 130 | 67.9% | 0.118 | 0.098 | 0.83x (faster) |
| 160 | 71.4% | 0.111 | 0.090 | 0.81x (faster) |

**Crossover: ~55% coverage** in the run tabulated above -- cleanly
monotonic across all 7 points (unlike the 4-point sweep above, no point
sits out of order). Repeating the same 5-seed measurement independently
located it at 55.1%, 56.5% and 67.9% across three separate runs: the
direction and rough location (mid-to-upper 50s to upper 60s percent
coverage, well above the large-canvas sweep's ~30-45%) replicate, but the
exact figure moves run to run. That is expected, not a bug: contact-splitting
itself only takes 30-140 ms on this grid's smaller images, so wall-clock
noise is a much larger fraction of the signal than on `--density-sweep`'s
4096x3072 canvas, where each run takes seconds -- and the interpolated
crossover is most sensitive exactly where the ratio already sits closest to
1.0 (here, between the 100- and 130-particle points), where a few
milliseconds of noise is enough to flip which pair of grid points brackets
it. A `--repeats`-style average, as `profile_pipeline.py` already supports,
would tighten this further.

That the number itself (~55%, not ~30-45%) differs from the sweep above is
the actual finding, not a discrepancy to explain away: this grid's images are
`exp_density()`'s own default canvas (1024x768 px, 0.8 MP), not
`profile_pipeline.py`'s default (4096x3072 px, 12.6 MP) -- roughly 16x fewer
pixels. `erosion_split`'s cost is dominated by two whole-image, fixed-cost
operations (`cv2.erode`, one `distance_transform_edt`) that scale with pixel
count regardless of how many particles sit on the canvas, while
`_split_watershed`'s cost scales with particle/touching-pair count instead
("Profiling the alternative splitter" above). Shrinking the canvas shrinks
erosion's fixed cost, but a fixed cost by definition does not shrink by the
same *proportion* as the smaller number of particles that now also fit on
it -- so on a smaller canvas, erosion's relative overhead stays a larger
share of the (smaller) watershed cost for longer, and the crossover sits at a
higher coverage. In short: **the crossover coverage is not a fixed property
of the algorithm pair -- it depends on absolute image size, not just packing
density.** A caller picking `--splitter erosion` by coverage alone should
re-check this crossover at their own image resolution rather than trust
either number here verbatim.

### `--splitter` CLI flag

The profiling and accuracy comparisons above made `erosion_split` a real,
documented option, but reaching it still meant writing Python
(`SegmentationParams(split_fn=erosion_split)`) or running
`profile_pipeline.py` -- a real analysis run through `cli.py` had no way to
select it at all. `cli.py` now takes `--splitter {watershed,erosion}`
(default `watershed`, matching the pre-existing, unchanged behaviour),
threaded through to `SegmentationParams.split_fn` the same way
`profile_pipeline.py`'s own `SPLITTER_PARAMS` registry resolves it: `None`
for `"watershed"` (`segment()`'s built-in splitter) or
`nanometrix.contact_splitters.erosion_split` for `"erosion"`. It is ignored
when `--no-split` is given, since `segment()` never consults `split_fn`
unless `split_touching` is true.

```bash
python cli.py samples/ --splitter erosion --workers 4   # faster batch run
```

Verified end-to-end against a real bundled sample, not a mocked result:
`samples/sem_dense_40nm.png` is dense enough that the two splitters
genuinely disagree, deterministically, through the full CLI/`analyze()`
pipeline -- `--splitter watershed` measures 74 particles, `--splitter
erosion` measures 73. As "Boundary-detection step swap" and "Profiling the
alternative splitter"'s `--density-sweep` measurement above found,
`erosion_split` is a live option in the moderate-to-high density band
(roughly 45-65% coverage), where it is both faster than watershed and still
close on recall -- not at the sparse end (where, despite tracking watershed
closely on accuracy, it is actually *slower*, not faster) and not at the
very top of the density range (where it is fastest of all but recall has
already fallen well behind). See `tests/test_cli_splitter.py`.

### Web app splitter choice

`--splitter` closed the gap for `cli.py` and `profile_pipeline.py`, but
`app.py`'s "Advanced" sidebar expander -- already home to `min_area_px`,
`peak_min_distance_frac` and `min_solidity` -- still had no way to pick
`erosion_split` at all; a Streamlit user was stuck with the built-in
watershed splitter regardless of packing density. The expander now also
has a "Contact-splitting strategy" dropdown (`watershed`/`erosion`,
defaulting to `watershed`, so nothing changes for anyone who leaves it
alone) and, only once `erosion` is selected, a second slider for its one
knob, `erosion_radius_frac` (defaulting to `SegmentationParams`' own 0.35).
Both feed the same `SegmentationParams(split_fn=..., erosion_radius_frac=...)`
construction the other sliders already feed, and are ignored, like the CLI
flag, whenever "Separate touching particles" is unchecked. Verified against
the same bundled `samples/sem_dense_40nm.png` and the same real counts as
`--splitter`, through the actual Streamlit script (`streamlit.testing.v1
.AppTest`), not a mocked pipeline: the dropdown defaults to `watershed` and
measures 74 particles; switching it to `erosion` measures 70. See
`tests/test_app_smoke.py`.

### `validate.py` smoke test coverage

`validate.py` itself was only 33% line-covered (`pytest --cov=validate
--cov-report=term-missing`), even after `tests/test_validate.py` already
smoke-tested `exp_density()`/`exp_splitter_timing()` and pinned
`match_particles()` directly: every other `exp_*` wrapper --
`exp_baseline`, `exp_resolution`, `exp_noise`,
`exp_refinement`/`exp_refinement_density20`,
`exp_occlusion`/`summarize_occlusion`,
`exp_boundary_detector`/`exp_boundary_detector_erosion` -- ran only when
someone executed `python validate.py` by hand to regenerate this README's
tables and figure, never under pytest. Added one small, fast (`seeds=1`,
and the smallest `n_particles` each wrapper's own signature allows) smoke
test per wrapper to `tests/test_validate.py`, asserting it returns a
DataFrame (or, for the two refinement wrappers, a pair of them) with the
columns the tables above and `make_figure()` actually read, so a rename or
a dropped column fails in a few seconds instead of only surfacing as a
`KeyError` deep inside a multi-minute full run.

Also added `test_evaluate_with_no_scale_bar_returns_early_return_row_shape`,
pinning `evaluate()`'s other untested branch: the `res.stats is None or not
res.calibration.ok` early return. It uses a real miscalibrated run
(`SynthConfig(..., draw_scale_bar=False)`, so `calibrate()` genuinely never
finds a bar candidate) rather than a mocked `Calibration`, and checks that
the early-return row is actually missing `true_d50`/`meas_d50` -- which
`evaluate()` only ever adds on the path past that branch -- not just that
the call doesn't raise.

19 new tests (full suite now 294); `validate.py` line coverage rose from
33% to 51%. The remaining gap is almost entirely `make_figure()` and
`main()` (lines 505-784), plus two minor branch lines inside `evaluate()`/
`exp_occlusion()` -- see the next backlog item for those two functions
specifically, since they need a genuine image-writing/CLI-argument smoke
test rather than another `exp_*`-style DataFrame check.

### `cli.py` coverage: `--demo` and the `--workers` parallel path

`cli.py` was 83% line-covered (`pytest --cov=cli --cov-report=term-missing
tests/test_cli*.py`), with two real gaps: `--demo` had no end-to-end test
at all anywhere in the suite (not just its warning branches -- the entire
`if args.demo:` block), and the `--workers`>1 parallel path's per-file
`low_confidence_warning()`/`low_circularity_warning()` checks inside
`_process_parallel()` were never exercised, since the existing parallel
corrupt-image test (`test_cli_workers.py`) only drives that function's
`except ValueError` branch, and neither `--confidence-threshold` nor
`--min-circularity`'s own test files ever pass `--workers` > 1.

Added `tests/test_cli_coverage_gaps.py`: a plain `--demo` smoke test; a
`--demo --min-circularity` test that genuinely trips the warning against
the demo image's real, deterministic ~0.961 mean circularity; and a
`--workers 2` run over two real bundled samples (`sem_dense_40nm.png` +
`sem_au_40nm.png`) with both `--confidence-threshold` and
`--min-circularity` set to trip on the dense sample only, driving both
warning branches through the parallel path specifically.

One part of the item turned out not to be implementable as asked, and the
reason is itself pinned as a test rather than left as a skipped
assumption: `--demo` always analyses the same hardcoded
`SynthConfig(seed=7, ...)` image, whose scale bar reads at OCR confidence
1.00 every time (checked by actually running `--demo` three times, not
assumed from the config). `--confidence-threshold` is validated to the
closed range `[0.0, 1.0]`, and `low_confidence_warning()` only fires when
`cal.confidence < threshold` -- so at the maximum allowed threshold,
`1.00 >= 1.0` always holds and the warning can never fire via `--demo` as
currently implemented, independent of which threshold value is chosen.
`test_demo_cannot_trip_confidence_warning_at_max_threshold` asserts this
directly (exit code 0 even at `--confidence-threshold 1.0`), so a future
change to `--demo`'s hardcoded config or to `calibrate()`'s confidence
scoring that makes this branch reachable will fail the test -- which is
the point: it means a real trip-it test should be added alongside it at
that time.

6 new tests (full suite now 300); `cli.py` line coverage rose from 83% to
92%. The remaining gap (lines 89-98, 106, 429-430, 434-435, 473) is
figure-saving, the folder/file-not-found branches, and the
`if __name__ == "__main__":` guard -- all outside what this item scoped,
and the now-confirmed-dead confidence-warning line inside `--demo`
discussed above.

## Possible extensions

Swap the classical segmenter for a U-Net or SAM-based one and re-run
`validate.py` unchanged — the harness is model-agnostic, so the comparison is
apples to apples. "Boundary-detection step swap" under Validation has two
worked examples of exactly this through the identical harness code path a
real model would use: the trivial case (disabling the watershed split) and,
now, a genuinely independent classical splitter
(`nanometrix.contact_splitters.erosion_split`, wired in through
`SegmentationParams.split_fn` — see "External boundary-detection seam" under
Engineering notes) that doesn't live inside `segmentation.py` at all. A
learned segmenter would plug into that same `split_fn` seam. Other
directions: 3D size from tilt series, automatic aggregate classification, and
running `score_external.py` (see "Real-micrograph scoring harness" under
Validation) against the PSDI gold-nanoparticle TEM dataset once someone has
network access to fetch it. The public NFFA-EUROPE SEM dataset (~21,000
micrographs) was considered for this too, but its annotations are image-level
category labels only ("Particles" vs. "Nanowires" vs. ...), not per-particle
masks or sizes, so it cannot actually validate sizing or shape accuracy.

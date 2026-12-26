# Sample images

Every image in this directory, and `ground_truth.json`, is **synthetic** —
rendered by [`synth.py`](../synth.py)'s physics-based generator, not a real
SEM/TEM micrograph. `ground_truth.json` records the exact generation
parameters (true nm/px, scale-bar label, particle count, true D50, packing
coverage) for each one, which is only possible because these are synthetic:
a real micrograph has no ground truth file alongside it unless someone
hand-annotated it.

They exist to give `cli.py --demo`, `app.py`'s demo checkbox, and the test
suite a fast, deterministic, no-download fixture to run against. They are
*not* evidence that this pipeline works on real micrographs — see
`score_external.py` and the README's "Real-micrograph scoring harness"
section for that separate, still-open question.

# Experiment 4 run (incomplete)

The 6,200-step matched-warmdown run on the H100 SXM stopped at about step 4,850 because of
an automatic pod stop at 03:30 UTC that was set as a cost guard when the pod was created.
The pod's container disk was wiped, so only the last periodic push survives: validation
through step 4,125, per-block diagnostics (`diagnostics.jsonl`, `svd_diagnostics.jsonl`)
through step 4,250, and spectra through step 3,000.

The warmdown starts at step 4,400, so this run does not measure the warmdown directly.
Before the warmdown both runs use the same schedule. Up to step 4,125 its validation loss
tracks the recorded warmdown-10 run within 0.033 at every checkpoint, and within 0.005
from step 2,000 on. Experiments 2 and 3 use its diagnostics. The run was not repeated.

`analyze_results.py` reads this folder unless a complete run appears in `../gpu/logs/`.

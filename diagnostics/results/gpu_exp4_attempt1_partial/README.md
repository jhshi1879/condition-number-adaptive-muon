# Experiment 4, first attempt (incomplete)

The first 6,200-step run on the H100 SXM stopped at about step 4,850 because of an
automatic pod stop at 03:30 UTC that was set as a cost guard when the pod was created.
The pod's container disk was wiped, so only the last periodic push survives (validation
through step 4,125, diagnostics through about step 4,190). The warmdown starts at step
4,400, so this attempt does not answer Experiment 4. Before the warmdown both runs use the same schedule. Up to step 4,125 its validation
loss tracks the recorded warmdown-10 run within 0.033 at every checkpoint, and within
0.005 from step 2,000 on. It is kept for transparency. The complete rerun is in `../gpu/logs/`.

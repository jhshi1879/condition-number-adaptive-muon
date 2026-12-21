# Muon vs adaptive-alpha Muon: LR-tuned pilot

Baseline is alpha=1 (Muon, step renormalized to RMS 1). The candidate is the original condition-number-adaptive transform (kappa0=10). Both use Muon's momentum, QKV split and sqrt(max(rows, cols)) update scale. 500 steps on an RTX 4090 at commit 75129e4. The alpha=1 grid is reused from `../run1`; Muon's confirmation was re-run on this machine.

## Grid (mean final validation loss over seeds 0-2)

| alpha | matrix lr | mean | per seed |
| --- | --- | ---: | --- |
| 1 | 0.00018 | 4.3591 | 4.3480, 4.3545, 4.3748 |
| 1 | 0.00036 | 4.2424 | 4.2399, 4.2417, 4.2455 |
| 1 | 0.00072 **(best)** | 4.2057 | 4.2035, 4.2065, 4.2072 |
| 1 | 0.00144 | 4.2253 | 4.2237, 4.2284, 4.2238 |
| adaptive | 9e-05 | 4.6528 | 4.6767, 4.5996, 4.6822 |
| adaptive | 0.00018 **(best)** | 4.6022 | 4.5674, 4.6984, 4.5410 |
| adaptive | 0.00036 | 5.0663 | 4.8672, 5.1032, 5.2286 |
| adaptive | 0.00072 | 6.2031 | 6.3612, 5.9619, 6.2864 |

## Held-out confirmation (seeds 3-5)

- Muon @ 7.2e-4: 4.2041, 4.2058, 4.1975 (step_avg 1329 ms). This reproduces run1's 4.2056, 4.2041, 4.1969.
- adaptive @ 1.8e-4: 4.5629, 4.5861, 4.5786 (step_avg 1374 ms, +3.4%)
- paired difference (adaptive - Muon): mean +0.373, 95% CI [+0.342, +0.405], n=3
- mean adaptive alpha: 0.33, 0.33, 0.32

**Decision:** stop. LR-tuned Muon beats adaptive alpha by a wide margin.

Adaptive alpha is not just under-stepped. It becomes unstable as lr grows: 6.2 at 7.2e-4, and seeds spread widely at 3.6e-4. Its best lr is 4x lower than Muon's. A mean alpha of about 0.33 keeps two thirds of the raw momentum spectrum, and the dominant directions get very large steps after renormalization. `val_curves.csv` has every new trial's curve.

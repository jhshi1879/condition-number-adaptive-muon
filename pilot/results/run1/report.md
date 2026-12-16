# Muon vs linear spectral interpolation: LR-tuned pilot

Baseline alpha=1 (Muon, step renormalized to RMS 1), candidate alpha=0.25; 500 steps, newtonschulz5 backend, Muon sqrt(max(rows, cols)) update scale. Run on an RTX 4090 at commit cd73bd2.

## Grid (mean final validation loss over seeds 0-2)

| alpha | matrix lr | mean | per seed |
| --- | --- | ---: | --- |
| 1 | 0.00018 | 4.3591 | 4.3480, 4.3545, 4.3748 |
| 1 | 0.00036 | 4.2424 | 4.2399, 4.2417, 4.2455 |
| 1 | 0.00072 **(best)** | 4.2057 | 4.2035, 4.2065, 4.2072 |
| 1 | 0.00144 | 4.2253 | 4.2237, 4.2284, 4.2238 |
| 0.25 | 0.00018 | 4.3433 | 4.3502, 4.3327, 4.3470 |
| 0.25 | 0.00036 **(best)** | 4.2604 | 4.2604, 4.2631, 4.2576 |
| 0.25 | 0.00072 | 4.2791 | 4.2708, 4.3014, 4.2651 |

## Held-out confirmation (seeds 3-5) at each method's best lr

- alpha=1: 4.2056, 4.2041, 4.1969 (step_avg 1632 ms)
- alpha=0.25: 4.2481, 4.2500, 4.2652 (step_avg 1635 ms)
- paired difference (candidate - baseline): mean +0.0523, 95% CI [+0.0174, +0.0871], n=3

**Decision:** stop. LR-tuned Muon beats the candidate.

The earlier 0.19 advantage of alpha=0.25 came from the missing sqrt(max) update scale. Without it, the old full-spectrum baseline reached only 5.44 at 500 steps; correctly scaled Muon reaches 4.20. At the lowest lr (1.8e-4), alpha=0.25 still edges out Muon (4.343 vs 4.359). This fits the story: partial whitening helps only when the step size is starved. `val_curves.csv` holds every trial's validation curve.

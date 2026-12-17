# Partial whitening when the step size is starved

6-layer pilot model, seeds [0, 1, 2, 3, 4] (paired: same init and data across arms). Differences are arm - muon in final validation loss, with two-sided 95% t intervals; negative favours the arm; 'baseline better' means the subtracted arm (Muon, or rms1 in the low-lr table's last column) wins. `muon` is train_gpt2.py's Muon exactly (raw Newton-Schulz output times sqrt(max(m, n))); `rms1` is alpha=1 renormalized to RMS 1; `a0.25` is alpha=0.25 renormalized to RMS 1.

## 1. Low learning rate (500 steps, 10-step warmdown)

| lr | muon | rms1 | a0.25 | a0.25 - muon | rms1 - muon | a0.25 - rms1 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 4.5e-05 | 5.0287 | 4.9033 | 4.7987 | -0.2299 [-0.2515, -0.2084] (arm better) | -0.1254 [-0.1388, -0.1119] (arm better) | -0.1046 [-0.1137, -0.0955] (arm better) |
| 9e-05 | 4.7628 | 4.6343 | 4.5670 | -0.1958 [-0.2116, -0.1799] (arm better) | -0.1285 [-0.1385, -0.1185] (arm better) | -0.0673 [-0.0885, -0.0461] (arm better) |
| 0.00018 | 4.4698 | 4.3594 | 4.3421 | -0.1277 [-0.1470, -0.1083] (arm better) | -0.1104 [-0.1237, -0.0970] (arm better) | -0.0173 [-0.0315, -0.0031] (arm better) |

Muon's loss by lr (mean over seeds): 4.5e-05: 5.0287, 9e-05: 4.7628, 0.00018: 4.4698, 0.00036: 4.2849, 0.00072: 4.2240

Muon lr that reaches the same loss (log-linear interpolation of the curve above):

- lr 4.5e-05: rms1 is worth Muon at 6.24e-05 (1.39x its lr), a0.25 at 8.20e-05 (1.82x its lr) (from seed means, no interval)
- lr 9e-05: rms1 is worth Muon at 1.22e-04 (1.36x its lr), a0.25 at 1.43e-04 (1.59x its lr) (from seed means, no interval)
- lr 0.00018: rms1 is worth Muon at 2.72e-04 (1.51x its lr), a0.25 at 2.91e-04 (1.61x its lr) (from seed means, no interval)

Best low-lr a0.25 (lr 0.00018) vs Muon at its best lr (0.00072): +0.1181 [+0.1090, +0.1273] (baseline better). Both lrs are picked on the same seeds they are tested on.

## 2. Late training (500 steps, 250-step linear warmdown)

Muon lr tuned on this schedule (tune seeds [0, 1, 2]): 0.00036: 4.3664, 0.00072: 4.2425, 0.00144: 4.2098; chosen 0.00144.

| arm | mean | arm - muon |
| --- | ---: | --- |
| muon | 4.2090 | - |
| switch250-a0.25 | 4.2395 | +0.0305 [+0.0294, +0.0317] (baseline better) |
| switch375-a0.25 | 4.2162 | +0.0073 [+0.0063, +0.0082] (baseline better) |
| switch250-rms1 | 4.2041 | -0.0049 [-0.0069, -0.0028] (arm better) |

## 3. Fine-tuning proxy (200 steps from each seed's Muon checkpoint, unseen shards, 100-step warmdown, fresh optimizer state)

| lr | muon | a0.25 | a0.25 - muon |
| --- | ---: | ---: | --- |
| 9e-05 | 4.1089 | 4.1060 | -0.0030 [-0.0033, -0.0026] (arm better) |
| 0.00018 | 4.0937 | 4.0932 | -0.0005 [-0.0009, -0.0001] (arm better) |
| 0.00036 | 4.0801 | 4.0890 | +0.0089 [+0.0082, +0.0096] (baseline better) |
| 0.00072 | 4.0780 | 4.1078 | +0.0298 [+0.0288, +0.0309] (baseline better) |

Seeds: [0, 1, 2]. Best lr per arm: muon 0.00072, a0.25 0.00036. a0.25 at its best vs Muon at its best: +0.0111 [+0.0084, +0.0138] (baseline better) (best lr chosen on the same seeds, so this slightly favours whichever arm had the noisier grid).

Mean step time (ms, low-lr runs, several trials share a GPU so only ratios matter): muon: 1817, rms1: 1603, a0.25: 1601

- warning: late: Muon's tuned lr 0.00144 is at the edge of the tuning grid
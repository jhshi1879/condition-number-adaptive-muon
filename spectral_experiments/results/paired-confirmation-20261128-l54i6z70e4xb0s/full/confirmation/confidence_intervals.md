# Paired spectral confirmation

Paired final validation loss differences (candidate minus baseline), seeds [2, 3, 4, 5, 6]. Intervals use Student's t with Bonferroni correction across 12 prespecified comparisons, controlling family-wise coverage at least 95% under the paired t assumptions. Negative differences favor the candidate. Five seeds give imprecise intervals; the seeds replicate initialization, not validation-set sampling. Candidates were selected using earlier results; these seeds are held out from that selection. Results compare only the prespecified candidates and do not establish a global optimum.

| Steps | Experiment | Candidate | Baseline | Mean difference | Adjusted 95% family CI |
| ---: | --- | --- | --- | ---: | --- |
| 100 | linear_interpolation | alpha=0.25 | alpha=1 | -0.001848 | [-0.002991, -0.000704] |
| 100 | singular_value_clipping | upper=2×median | exact Muon | -0.010839 | [-0.011628, -0.010049] |
| 100 | selective_transformation | top 25% | all 100% | -0.011891 | [-0.013376, -0.010407] |
| 100 | low_rank_orthogonalization | top 25% | top 100% | -0.011731 | [-0.013206, -0.010255] |
| 100 | alpha_power | alpha=0.9375 | alpha=1 | 0.000565 | [0.000157, 0.000973] |
| 100 | alpha_power | alpha=1.0625 | alpha=1 | -0.000212 | [-0.000636, 0.000211] |
| 500 | linear_interpolation | alpha=0.25 | alpha=1 | -0.192451 | [-0.227475, -0.157428] |
| 500 | singular_value_clipping | upper=2×median | exact Muon | -0.102944 | [-0.129960, -0.075928] |
| 500 | selective_transformation | top 25% | all 100% | -0.171344 | [-0.202663, -0.140026] |
| 500 | low_rank_orthogonalization | top 25% | top 100% | -0.170293 | [-0.202107, -0.138480] |
| 500 | alpha_power | alpha=0.9375 | alpha=1 | -0.040974 | [-0.049239, -0.032708] |
| 500 | alpha_power | alpha=1.0625 | alpha=1 | 0.046851 | [0.036311, 0.057390] |

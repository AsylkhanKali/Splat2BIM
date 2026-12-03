# Registration results for September 29

This public study evaluates one existing 3D Gaussian Splatting reconstruction against its same-date LAS scan. Its contribution is a reproducible alignment and evaluation workflow using established registration algorithms. Reported distances describe agreement between transformed Gaussian centers and laser returns on this capture.

## Baseline and iteration budget

PCA generates four proper orientations. Training-only nearest-LAS P75 ranking chooses a start. Trimmed point-to-point ICP and Huber-weighted point-to-plane ICP estimate a similarity transform containing rotation, translation and uniform scale. Fits use up to 10,000 source voxel means per seed.

| Cap per distance gate | Mean median | Mean P90 | Final tolerance reached |
|---|---:|---:|---:|
| 30 | 135.02 cm | 813.96 cm | 0/3 |
| 200 | 22.05 cm | 88.46 cm | 2/3 |
| 500 | 22.05 cm | 88.46 cm | 2/3 |

The original comparison uses the same 48,081 evaluation centers. Four point-to-point gates and five point-to-plane gates permit at most 1,800 updates at the 200 cap. Actual totals were 1,317, 1,542 and 1,800. Numerical stopping describes the size of the final update. Pose correctness also requires geometric inspection and reference evidence.

[Iteration measurements](../results/ablation/iteration_comparison.csv) · [Original experiment](../results/ablation/inspection.html)

## Sampling and evaluation coverage

The full-set study considers every one of the 2,874,168 source records. Opacity is stored as a logit. The retained logit > 0 rule corresponds to alpha > 0.5 and keeps 2,041,898 centers. The study reserves entire 0.4-native-unit spatial tiles before fitting and evaluates all 482,389 eligible centers in reserved tiles. It additionally measures 200,209 opacity-excluded centers in those tiles.

| Fitting protocol | Complete eligible evaluation median | P90 | Mean ICP time |
|---|---:|---:|---:|
| Original every-tenth sample | 22.09 cm | 87.69 cm | 15.2 s |
| Full-set split, random sample | 22.35 cm | 87.26 cm | 15.9 s |
| Full-set split, spatial ranking and 10,000-point fit | 101.20 cm | 540.50 cm | 16.3 s |
| Full-set split, spatial ranking and 40,000-point fit | 100.56 cm | 654.02 cm | 62.1 s |
| Full-set split, spatial fit and original ranking rule | 22.25 cm | 87.68 cm | 16.2 s |

All values average three fitting seeds. Timings were recorded on Apple M2 Pro for this sampling experiment. Switching the original fit from the 48,081-center evaluation subset to all 482,389 eligible evaluation centers changes its median by about 0.04 cm. Spatially balanced ranking chooses a different PCA candidate, while spatial fitting with the original ranking rule remains near 22 cm. More fitting points alone did not repair the different start in the tested configurations.

The original fit gives a median of 42.64 cm for opacity-excluded evaluation centers. Equal weighting of occupied evaluation cells gives 71.83 cm for eligible centers. These statistics expose sensitivity to which areas and Gaussian attributes contribute to the metric.

Local point-to-plane distances use LAS voxel means at 0.2 m, normals from up to 30 neighbors within 1 m, and a maximum 1 m neighbor distance. The original fit yields a median of 10.89 cm on the surface-supported subset. This metric uses different geometry and support from the nearest-return metric, so it answers an additional surface-distance question.

[Sampling report and figures](../results/sampling_study_0929/inspection.html) · [All 15 runs](../results/sampling_study_0929/runs.csv) · [Exact record counts](../results/sampling_study_0929/accounts.json)

## Published registration algorithms

The comparison contains 60 runs: ten settings times two insertion points times three seeds. The insertion points are after point-to-point ICP and after the complete baseline. Each published algorithm estimates a rigid correction with the inherited scale fixed. Every correction is evaluated directly and after the same robust Sim(3) point-to-plane refinement.

| Settings | Variants |
|---|---|
| Controls | Identity correction and Open3D rigid point-to-plane |
| Symmetric ICP | One setting |
| Normal Distributions Transform | One setting |
| Voxelized GICP | 0.5 m and 1.0 m voxel resolutions |
| Fast Robust ICP | Point-to-point and point-to-plane |
| Sparse ICP | Point-to-point and point-to-plane |

The best observed direct mean median is 22.0138 cm with point-to-plane Fast Robust ICP, versus 22.0495 cm for the baseline. Its P90 increases from 88.4592 to 88.7192 cm. Its exploratory paired spatial interval for median change is [-1.067, +0.420] mm. Common final refinement leaves all mean-median changes below 0.05 mm. The results provide no substantial additional precision on this capture under these settings.

Per-run folders retain full-precision local and global transformation matrices, traces and summary metrics. The original verification recomputed all 120 direct and polished poses against LAS. Historical protocols retain original input hashes and runtime paths. The published runner subsequently gained a configurable dependency path. See the reproduction guide for that provenance detail.

[Algorithm report](../results/published_methods_0929_v2/inspection.html) · [All summaries](../results/published_methods_0929_v2/summary.csv) · [Verification record](../results/published_methods_0929_v2/verification.json)

## Additional geometric hypotheses

A separate exploratory screen considered sampling density, correspondence selection, robust losses, normal reliability, similarity scale, local restarts and color. It verified 72 saved poses. The edge-constraint arm lacked a second independent eligible line direction. The strongest observed mean median reduction was about 0.43 mm with tighter final gates, accompanied by about 2.33 mm higher P90. Its paired spatial interval included zero.

[Hypothesis report](../results/accuracy_hypotheses_0929/inspection.html) · [Spatial uncertainty](../results/accuracy_hypotheses_0929/spatial_uncertainty.json)

## Interpretation

Nearest-return distance includes registration error, Gaussian center placement, scan density and differences in coverage. Evaluation records were excluded from fitting, while their results informed later experiments and method comparisons. This is an exploratory study on one previously explored capture. Three seeds measure fitting-sample sensitivity. Independent survey accuracy and performance on new sites remain unverified.

# Splat2BIM

**Aligning a 3D Gaussian Splatting reconstruction with its same-date LiDAR scan for BIM inspection.** This public study covers **September 29 (0929)**. PCA initialization followed by trimmed point-to-point ICP and robust point-to-plane ICP reduced the mean median nearest-LAS distance from **2.278 m to 22.05 cm** across three fitting seeds.

[Alignment paper (PDF)](docs/research_paper/Splat2BIM_research_paper.pdf) · [Editable paper (Word)](docs/research_paper/Splat2BIM_research_paper.docx) · [Latest results](docs/REGISTRATION_RESULTS.md) · [Reproduction guide](docs/REPRODUCING.md)

![PCA initialization, ICP refinement and evaluation on separate spatial tiles](docs/research_paper/alignment_figures/02_pipeline.png)

## Primary method

1. **Initialize with PCA.** Principal component analysis generates four candidate orientations. Their geometric fit to the same-date LAS cloud determines the starting pose.
2. **Refine with ICP.** Trimmed point-to-point ICP followed by robust point-to-plane ICP estimates rotation, translation and a uniform scale. The output is a 4 × 4 transformation from the native 3DGS scene into the LAS frame.
3. **Evaluate on separate spatial tiles.** The original experiment measures 48,081 source centers excluded from fitting. A follow-up evaluates all **482,389 eligible centers** in the same evaluation tiles. Per-run medians and percentiles are averaged over seeds 17, 29 and 43.

| Original evaluation cohort | Median distance | 90th percentile | RMSE |
|---|---:|---:|---:|
| PCA initialization | 2.278 m | 14.703 m | 15.321 m |
| **PCA + ICP, 200-update cap per gate** | **0.2205 m** | **0.885 m** | **15.511 m** |

ICP uses four point-to-point gates and five point-to-plane gates, with early stopping. A cap of 200 permits up to 1,800 updates per complete fit. The actual totals were **1,317 / 1,542 / 1,800**. Increasing the cap from 30 to 200 reduced the median from 1.350 m to 0.2205 m. Increasing it to 500 changed the mean median by about **0.004 mm**. [Iteration comparison](results/ablation/iteration_comparison.csv) · [Example 4 × 4 matrix](results/ablation/iteration_budget_200/17/T_final_local.txt)

These distances include alignment, Gaussian representation and LAS sampling effects. About 2% of the original evaluation centers had no LAS return within 2 m horizontally and contributed about 99.5% of the sum of squared distances. The analysis uses a previously explored capture, and evaluation results informed subsequent method comparisons. Independent survey accuracy remains unverified. [Controlled report](results/ablation/inspection.html) · [Coverage diagnostic](results/unknown_tail_0929/inspection.html)

## Full-set sampling follow-up

The original sampling selected every tenth PLY record before spatial splitting. The follow-up starts from all **2,874,168 Gaussian records**, identifies all evaluation tiles before fitting, and compares random and spatially balanced fitting samples.

| Protocol | Evaluation centers | Mean median | Mean P90 |
|---|---:|---:|---:|
| Original fit, original evaluation subset | 48,081 | 22.05 cm | 88.46 cm |
| Same original fit, complete eligible evaluation set | 482,389 | 22.09 cm | 87.69 cm |
| Full-set split, random fitting sample | 482,389 | 22.35 cm | 87.26 cm |
| Full-set split, spatial ICP sample and original ranking rule | 482,389 | 22.25 cm | 87.68 cm |

Changing both start ranking and fitting to spatially balanced sampling selected a different PCA candidate and increased the mean median to **101.20 cm**. Increasing that fitting sample to 40,000 still gave **100.56 cm**. The choice of sampling and start ranking therefore needs to be assessed together.

The opacity filter uses **logit > 0**, equivalent to **alpha > 0.5**. It retains **2,041,898** records and excludes **832,270**. All **200,209** opacity-excluded centers in evaluation tiles are reported separately. A local point-to-plane metric provides an additional surface-distance diagnostic for centers with sufficient LAS support.

![Original and full-set sampling protocols evaluated on common spatial tiles](results/sampling_study_0929/medians.png)

[Full sampling report](results/sampling_study_0929/inspection.html) · [Per-run measurements](results/sampling_study_0929/runs.csv) · [Record accounting](results/sampling_study_0929/accounts.json)

## Registration algorithm comparisons

We evaluated **60 runs** on 0929: ten settings, two insertion points and three seeds. Eight settings cover Symmetric ICP, NDT, two Voxelized GICP resolutions, and point-to-point/point-to-plane variants of Fast Robust ICP and Sparse ICP. Two controls measure the effect of ordinary refinement. Every run retains both its direct rigid output and its result after common similarity refinement.

The smallest mean direct median was **22.014 cm** with point-to-plane Fast Robust ICP, a **0.36 mm** reduction from the baseline with a **2.60 mm** P90 increase. After common refinement, mean-median differences were below **0.05 mm**. These settings provided no substantial additional precision on 0929. A separate geometric study evaluated 20 hypotheses, with the edge-constraint arm lacking sufficient paired evidence.

[Published-method report](results/published_methods_0929_v2/inspection.html) · [Comparison CSV](results/published_methods_0929_v2/summary.csv) · [Geometric hypotheses](results/accuracy_hypotheses_0929/inspection.html)

## SegFormer ablation on 0929

SegFormer predicts classes such as built surface, bare ground and vegetation in rendered views. We transferred confident labels to 3D observations and tested whether they helped rank PCA starts or weight correspondences in the final ICP stages. In the original 500-update ablation, geometric and semantic ranking selected identical transforms in all three runs, with a mean median of **22.05 cm**. In a visual review of 12 flagged building–ground conflicts, five source patches appeared to be mislabeled and seven pairs remained unresolved. None supplied a verified example of an incorrect correspondence accepted by ICP. [Reviewed pairs](results/semantic_label_audit_0929/review_comparison.csv)

| Timing experiment on Apple M2 Pro | PCA + ICP | With SegFormer labels |
|---|---:|---:|
| Complete run, labels generated per run | 19.73 s | 113.75 s |
| ICP alone, labels already available | 16.11 s | 15.97 s |
| Complete registration, labels already available | 18.75 s | 19.54 s |

Fresh segmentation and label preparation took **94.94 s** on average across three seeds. The cached experiment used eight seeds and two repeats per method per seed (32 runs). The paired difference in ICP time was **−0.14 s** (95% bootstrap interval **−1.12 to +0.61 s**). The median LAS distance rounded to **22.05 cm** for both methods, and every paired difference in median and 90th-percentile distance was below 0.5 mm. [Fresh-label timing](results/timing_0929/summary.json) · [Cached-label timing](results/cached_timing_0929/summary.json) · [Paired measurements](results/cached_timing_0929/pairs.csv)

![Fresh-label wall time and cached-label paired timing intervals](docs/research_paper/figures/04_timing.png)

## BIM inspection and camera localization

The viewer displays a historical RTK/COLMAP-assisted scene export alongside LAS and three supplied IFC revisions in the shared coordinate frame. The controlled PCA + ICP experiment estimates its own transforms using LAS. In the separate photo experiment, RootSIFT matches and LAS depths supplied 2D–3D correspondences for camera pose estimation. All 12 calibrated queries passed the internal check, with a median camera-center difference of 0.167 m relative to COLMAP. [BIM inspection](results/0929_bim/BIM_CHECK.md) · [Camera experiment](results/camera_localization/REPORT.md)

## Run locally

Read the paper and inspect the published tables and figures directly on GitHub. To browse the HTML reports locally, run the following from the project root:

```sh
python3 scripts/serve_viewer.py
```

Open the [full-set sampling report](http://127.0.0.1:8765/results/sampling_study_0929/inspection.html), [registration algorithm report](http://127.0.0.1:8765/results/published_methods_0929_v2/inspection.html), or [original registration report](http://127.0.0.1:8765/results/ablation/inspection.html). The [3D viewer](http://127.0.0.1:8765/viewer/) also requires local scene exports and browser dependencies.

Only capture **0929** is represented in this public study. Full numerical reruns require authorized inputs. Raw PLY, LAS, IFC files, photographs, label arrays, model weights and full scene exports stay outside the public repository. [Setup and commands](docs/REPRODUCING.md) · [Supervisor review and 200-step results](docs/SUPERVISOR_REVIEW.md)

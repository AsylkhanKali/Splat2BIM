# Splat2BIM

**PCA + ICP aligns a 3D Gaussian Splatting reconstruction to a LiDAR scan for BIM inspection.** On construction-site capture **0929**, ICP reduced the median distance from Gaussian centers to the nearest LAS point from **2.278 m to 22.05 cm**. We tested SegFormer separately. Its labels selected the same final transforms and gave no reliable ICP speedup on this capture.

[Research paper (PDF)](docs/research_paper/Splat2BIM_research_paper.pdf) · [Editable paper (Word)](docs/research_paper/Splat2BIM_research_paper.docx) · [Registration results](results/ablation/REPORT.md) · [Reproduction guide](docs/REPRODUCING.md)

![Primary PCA and ICP pipeline with the SegFormer ablation and camera localization branches](docs/research_paper/figures/01_workflow.png)

## Primary method

1. **Initialize with PCA.** Principal component analysis generates four candidate orientations. Their geometric fit to the same-date LAS cloud determines the starting pose.
2. **Refine with ICP.** Trimmed point-to-point ICP followed by robust point-to-plane ICP estimates rotation, translation and a uniform scale. The output is a 4 × 4 transformation from the native 3DGS scene into the LAS frame.
3. **Evaluate on held-out geometry.** We measure the distance from each of 48,081 Gaussian centers in withheld spatial tiles to its nearest LAS return. The table averages per-run statistics over three sampling seeds.

| Registration stage or ablation | Median distance | 90th percentile | RMSE |
|---|---:|---:|---:|
| PCA initialization | 2.278 m | 14.703 m | 15.321 m |
| **PCA + ICP (primary method)** | **0.2205 m** | **0.885 m** | **15.511 m** |
| PCA + SegFormer ranking + ICP | 0.2205 m | 0.885 m | 15.511 m |

The two full methods use the same cap of 500 updates per distance gate and select identical transforms in all three runs. For geometry alone, increasing the cap from 30 to 200 reduced the median from 1.350 m to 0.2205 m. Increasing it to 500 changed the median by less than 0.01 mm. Two of three runs reached the final stopping tolerance at each larger cap. [Iteration comparison](results/ablation/iteration_comparison.csv) · [Example 4 × 4 matrix](results/ablation/pca_icp/17/T_final_local.txt)

The high RMSE reflects areas with poor LAS coverage. About 2% of held-out centers had no LAS return within 2 m horizontally and contributed about 99.5% of the sum of squared distances. The median measures agreement with the reference on this single, previously explored capture. Independent survey control was unavailable. [Controlled report](results/ablation/inspection.html)

## SegFormer ablation on 0929

SegFormer predicts classes such as built surface, bare ground and vegetation in rendered views. We transferred confident labels to 3D observations and tested whether they helped rank PCA starts or weight correspondences in the final ICP stages. Ranking reproduced the geometric result above. In a visual review of 12 flagged building–ground conflicts, five source patches appeared to be mislabeled and seven pairs remained unresolved. None supplied a verified example of an incorrect correspondence accepted by ICP. [Reviewed pairs](results/semantic_label_audit_0929/review_comparison.csv)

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

Open the [registration report](http://127.0.0.1:8765/results/ablation/inspection.html), [fresh-label timing report](http://127.0.0.1:8765/results/timing_0929/inspection.html) or [cached-label timing report](http://127.0.0.1:8765/results/cached_timing_0929/inspection.html). The [3D viewer](http://127.0.0.1:8765/viewer/) also requires local scene exports and browser dependencies.

Only capture **0929** is represented in this public study. Full numerical reruns require authorized inputs. Raw PLY, LAS, IFC files, photographs, label arrays, model weights and full scene exports stay outside the public repository. [Setup and commands](docs/REPRODUCING.md) · [Supervisor review and 200-step results](docs/SUPERVISOR_REVIEW.md)

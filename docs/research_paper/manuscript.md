# Splat2BIM
## Aligning a 3D scene with a laser scan

**A visual research report on capture 0929**

We aligned a 3D Gaussian Splatting reconstruction of a construction site with its same-date laser scan. Principal component analysis (PCA) estimated a starting pose. Iterative closest point (ICP) then refined the scene's rotation, scale and position. The median distance from withheld Gaussian centers to LAS fell from **2.278 m to 22.05 cm**, averaged across three runs.

![Two views of the same site](alignment_figures/01_inputs.png)
*Figure 1. Two existing top-down RGB views of capture 0929. The 3DGS image represents the scene being moved. The colored LAS view represents the reference. The views use their own orientations and crops.*

**What the inputs mean.** 3DGS represents the site with millions of small, colored 3D Gaussians. LAS stores measured laser returns as points with coordinates. Alignment puts both representations in a common metric frame so the same structures can be compared.

[[PAGE]]
### How the alignment works

PCA supplies a starting orientation by finding the main directions in which each cloud is spread. ICP repeatedly matches nearby points and adjusts the transform. The pipeline changes the position, orientation and uniform scale of the 3DGS scene.

![PCA and ICP workflow](alignment_figures/02_pipeline.png)
*Figure 2. Read from left to right. PCA proposes four orientations. Training distances select a start. ICP refines it, and the output matrix maps the scene into the LAS coordinate frame.*

**Two ICP stages.** Point-to-point ICP brings paired points closer together. Point-to-plane ICP then reduces the distance to local LAS surface planes. Smaller matching distances and reduced weights for large residuals limit the influence of poor pairs.

![How distance is measured](alignment_figures/03_distance.png)
*Figure 3. Schematic illustration of one distance measurement. The orange dot is a Gaussian center, the dark dots are laser returns, and the green arrow is the distance to the nearest return. The diagram is illustrative.*

**Fit first, evaluate separately.** We reserved whole spatial tiles for evaluation. The fitting pool contained 152,324 source records. The 48,081 withheld centers were excluded from pose fitting and candidate selection. Their distances were measured only after the transform had been estimated. The entire LAS cloud remained available as the reference.

[[PAGE]]
### See the same roof before and after ICP

Read each row from left to right. The cyan guide stays fixed in LAS coordinates. Look for the rectangular roof and the road above it. After ICP, both features sit closer to their reference locations.

![Roof in LAS and actual Gaussian renders at two estimated poses](alignment_figures/04_before_after.png)
*Figure 4. The LAS reference is repeated on the left. On the right, the same Gaussian subset is rendered at the saved PCA pose (top) and PCA + ICP pose (bottom). Both use seed 29 and the same crop. ICP uses the 200-update cap per stage.*

**A local visual check.** The renders include Gaussian size, orientation, opacity and directional color, using a training-only subset. Gray areas have limited reconstruction support. This roof crop illustrates horizontal placement. The next page measures 3D distances over the entire held-out cohort.

[[PAGE]]
### What the measured improvement looks like

Read each bar from zero to its right edge. Shorter bars mean smaller distances to the LAS reference. The intermediate stage shows how much of the final improvement came after point-to-plane refinement.

![Median distance after each stage](alignment_figures/05_stages.png)
*Figure 5. Mean of the three per-run medians. The two ICP stages use a cap of 200 updates per distance gate. All rows use the same 48,081 withheld centers. Axes use a linear scale.*

**Median means the halfway point.** Half of the distances are below the median and half are above it. The final mean median is 0.2205 m, or 22.05 cm. The 90th percentile (P90) is 0.8846 m, or 88.46 cm.

![Approximate distribution out of one hundred evaluated centers](alignment_figures/06_coverage.png)
*Figure 6. Each square represents approximately 1% of the evaluation cohort. Green squares show about 91% within one metre. Dark squares show about 9% farther away. The percentages on the right are cumulative and include the closer centers.*

**Read the thresholds cumulatively.** The 81.53% within half a metre includes the roughly 50% within 22 cm. The 91.29% within one metre includes both groups. This shows how agreement changes as the allowed distance grows.

[[PAGE]]
### Why 200 updates were sufficient here

We repeated the same geometric alignment with different iteration caps. The fitting samples, evaluation points, matching distances and stopping tolerances stayed fixed. An update is one cycle of matching points and refining the transform.

![Accuracy under three iteration caps](alignment_figures/07_budgets.png)
*Figure 7. The cap applies separately to each distance gate. There are four point-to-point gates and five point-to-plane gates, with early stopping. The vertical axis starts at zero.*

| Cap per stage | Mean median | Mean P90 | Final gate reached tolerance |
|---|---|---|---|
| 30 updates | 1.3502 m | 8.140 m | 0 of 3 runs |
| 200 updates | 0.2205 m | 0.885 m | 2 of 3 runs |
| 500 updates | 0.2205 m | 0.885 m | 2 of 3 runs |

**30 to 200.** The extra iterations allowed substantially more refinement. The median fell from about 135 cm to 22 cm.

**200 to 500.** The mean median changed by about 0.004 mm. Both caps gave almost the same evaluated result on 0929. The paper's primary geometric comparison uses 500, while the stage breakdown and illustrations use the 200-update control.

**Stopping and accuracy answer different questions.** Two runs reached the final numerical tolerance at both larger caps. Seed 43 reached the cap. We retained all three runs. Numerical stopping describes the size of the last update. The withheld distances describe agreement with LAS.

[[PAGE]]
### Why some distances remain large

The final result has a small median and a much larger root mean square distance (RMSE). Both statistics use the same evaluation cohort, but RMSE squares every distance before averaging. A small number of large distances can dominate it.

| Final metric at the 200 cap | Value | How to read it |
|---|---|---|
| Median | 0.2205 m | Halfway through the sorted distances |
| P90 | 0.8846 m | About 90% of centers are closer than this |
| RMSE | 15.511 m | Sensitive to the largest distances |

![How limited LAS coverage affects squared distances](alignment_figures/08_tail.png)
*Figure 8. Orange identifies withheld centers with no LAS return within a 2 m horizontal radius. They form about 2% of the cohort but contribute about 99.5% of the sum of squared distances. Shares average three runs.*

**Read the top bar first.** The small orange segment shows how few centers belong to this coverage category. In the bottom bar, almost the entire squared-distance total comes from those same centers. All these centers remain in the reported metrics.

**What can cause this pattern.** The reconstruction and the laser scan cover different visible surfaces and extents. A reconstructed center outside LAS coverage may be far from every recorded return. Reconstruction artifacts can also contribute. The coverage diagnostic locates the large residuals but does not establish the physical cause of every one.

**Scope of the claim.** This experiment measures nearest-surface agreement on one previously explored capture. Dense points weight some areas more heavily than others. An equal-weight spatial-block analysis gave a PCA-to-ICP change of +0.31 m with a wide 95% bootstrap interval from -7.56 to +7.85 m. Independent survey targets were unavailable. The results support improved typical point agreement on this capture, with substantial regional and coverage limitations.

[[PAGE]]
### The saved result and how to check it

The transform makes the alignment reusable. Multiply a point written as the column vector [x, y, z, 1] by the matrix to obtain coordinates in the local LAS frame. The matrix below is the 200-update geometric result for seed 17, rounded for display.

![Annotated transformation matrix](alignment_figures/09_matrix.png)
*Figure 9. The green 3 × 3 block contains rotation multiplied by uniform scale. The orange column supplies translation. The bottom row supports homogeneous-coordinate multiplication. Full-precision matrices are saved with every run.*

| Method setting | Value used in this experiment |
|---|---|
| Capture and reference | 0929; 2,499,670 LAS returns |
| Original reconstruction | 2,874,168 Gaussians |
| Fit and evaluation | 152,324 training records; 48,081 withheld centers |
| Spatial split | 0.4 native-unit tiles; withhold index-sum modulo 4 = 0 |
| Fitting sample | Up to 10,000 source voxels per seed |
| Seeds | 17, 29, 43 |
| Point-to-point gates | 40, 20, 10, 5 m; keep the closest 75% subject to the gate |
| Point-to-plane gates | 18, 9, 4, 2, 1 m; robust scale 0.25 m |
| Fine LAS sampling | 0.6 m voxels; normals within 3 m, up to 40 neighbors |

**Evidence files.** The saved geometric runs, per-stage transforms and stopping records are in results/ablation/. The iteration comparison is iteration_comparison.csv in that folder. The coverage diagnostic is results/unknown_tail_0929/coverage.csv. The full matrix shown above is iteration_budget_200/17/T_final_local.txt under results/ablation/. Reproduction instructions are in docs/REPRODUCING.md. Authorized local inputs are required for numerical reruns.

**Method references.** [1] Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering, ACM Transactions on Graphics, 2023. [2] Umeyama, Least-squares estimation of transformation parameters between two point patterns, IEEE TPAMI, 1991. [3] Besl and McKay, A method for registration of 3-D shapes, IEEE TPAMI, 1992.

# Splat2BIM
## Aligning a construction site reconstruction to LiDAR with PCA and ICP for BIM inspection

### Abstract
We aligned an aerial 3D Gaussian Splatting (3DGS) reconstruction to a LiDAR point cloud (LAS) for inspection alongside a building information model (BIM). Our primary method uses principal component analysis (PCA) to initialize a similarity transform and iterative closest point (ICP) to refine it. On outdoor capture 0929, the median nearest-LAS distance, averaged over three seeds on 48,081 spatially withheld Gaussian centers, fell from 2.278 m after PCA to 22.05 cm after ICP. In a controlled ablation, adding SegFormer class labels to pose ranking selected the same transforms for all three seeds. Generating labels per run raised mean end-to-end time from 19.73 s to 113.75 s. With cached labels, the mean paired change in ICP time was −0.14 s (95% bootstrap interval −1.12 to +0.61 s), with no reliable speedup at comparable accuracy. We also inspected three IFC revisions and estimated camera poses for 12 calibrated photographs.

### 1  Introduction
A photorealistic reconstruction, a measured point cloud and a design model represent the same site in different ways. Gaussian centers describe a rendering model [1], LAS records sample visible surfaces, and IFC elements describe designed components, including underground ones. A plausible visual overlay can therefore coexist with large reference distances. Splat2BIM makes those differences inspectable while measuring how much alignment improves at each step.

We first measured how much ICP improved the PCA alignment on held-out geometry. We then tested the incremental value of SegFormer in an ablation, holding the geometric inputs and evaluation points fixed. We asked whether predicted classes improved pose selection, tightened the final fit or reduced ICP time. The viewer and camera experiments illustrate how the shared frame supports inspection.

![Alignment](../../results/ablation/alignment_views.png)
*Figure 1. Top view of the controlled registration. Gray points show LAS context and orange points show withheld Gaussian centers. The geometric and semantic final poses coincide in the primary comparison.*

[[PAGE]]
### 2  Data and registration method
The case study uses one outdoor capture, September 29 (0929), containing a 3DGS reconstruction with 2,874,168 Gaussians and a LAS reference with 2,499,670 returns. Three supplied IFC revisions provide design context. Calibrated photographs and reference camera poses support a separate localization experiment. The same-date LAS supplies the geometric target for registration.

![Workflow](figures/01_workflow.png)
*Figure 2. The top row is the primary PCA + ICP method. The middle row shows where the SegFormer ablation introduces class labels. The bottom row shows camera localization and BIM inspection.*

**Spatial split.** We selected every tenth Gaussian record, kept finite centers with positive opacity logits and partitioned native source space into tiles of width 0.4 source units. A tile was withheld when the sum of its integer indices was divisible by four. We cropped only training points to the coordinate-wise 0.5th–99.5th percentiles. This left 152,324 training records and 48,081 withheld centers, with zero shared record IDs. The LAS was available as a reference throughout.

**Primary method.** We fitted a similarity transform, x′ = sRx + t, with positive uniform scale s and a proper rotation R. Principal axes and four proper sign combinations supplied initial pose candidates. We ranked them by the 75th percentile of training distances on up to 4,096 points and passed the lowest-scoring pose to ICP. Both steps use geometry alone.

**Refinement.** Each seed selected up to 10,000 source voxels. Four trimmed point-to-point gates (40, 20, 10 and 5 m) estimated robust similarity updates by singular value decomposition [2,3]. Five point-to-plane gates (18, 9, 4, 2 and 1 m) used LAS normals and a 0.25 m robust scale. The default trim was 0.75 and the fine LAS voxel size was 0.6 m. Normals used a 3 m radius with up to 40 neighbors. The primary iteration cap was 500 per gate; 30 and 200 were controlled alternatives. The full-scene exporter also transforms Gaussian orientations, log-scales and directional color coefficients and preserves opacity.

[[PAGE]]
### 3  Registration accuracy and convergence
For each withheld center x, the error is d(x) = min ||sRx + t − y||₂ over LAS returns y in the same local frame. We retained all finite, positive-opacity withheld centers, including those beyond LAS coverage. Medians and P90 values below are the arithmetic means of per-run statistics for seeds 17, 29 and 43. The principal comparison used a single selected start.

[[ABLATION]]
*Table 1. Held-out distances in meters. The final two rows compare PCA + ICP with and without SegFormer ranking at the same cap of 500 per gate. The 200-step point-to-point row precedes point-to-plane refinement.*

![Distance distributions](figures/02_registration.png)
*Figure 3. Empirical cumulative distribution of nearest-LAS distance, averaged across seeds. A point at 90% marks the distance containing 90% of the evaluation centers. The horizontal scale is logarithmic; all centers enter the denominator.*

Increasing the cap from 30 to 200 reduced the mean median from 1.350 m to 0.2205 m without changing the holdout or the stopping tolerances. Increasing the cap to 500 changed the median by less than 0.01 mm. Two of three runs reached the terminal update tolerance at each larger cap. At 200 steps, 81.53% of centers lay within 0.5 m and 91.29% within 1 m of LAS. In the 16-setting ablation, retaining only 60% of correspondences raised the median to 1.546 m; raising retention to 90% gave 0.222 m. All 48 configuration–seed results were retained and numerically verified.

The improvement is largest for the typical center. Full-cohort RMSE was 15.32 m for PCA and 15.51 m for final ICP. Across seeds, 949–951 withheld centers had no LAS return within 2 m horizontally; these roughly 2% of centers accounted for about 99.5% of the sum of squared distances. The historical viewer export gave a median of 0.219 m on its overlap-filtered sample and 0.223 m when evaluated on the controlled cohort.

[[PAGE]]
### 4  SegFormer ablation on 0929
SegFormer assigns classes to image pixels [4]. We applied frozen B0 drone and B2 LoveDA checkpoints to top-down views of the training clouds, fused predictions and transferred confident labels to visible 3D observations. The labels distinguish built surfaces, pavement, bare ground and vegetation. In the ranking ablation, we added half the class-balanced 60th percentile of same-class distances, capped at 20 m, to the geometric score. We required two shared classes with at least 128 reliable observations per cloud per class. All three seeds selected the same transforms as PCA + ICP (Table 1). Broad pixel classes group multiple physical objects together, whereas segment descriptors such as SegMap [5] represent individual 3D segments.

![Semantic selection and landmarks](figures/03_semantics.png)
*Figure 4. A. Top-choice recovery on fresh triples of perturbed starts. B. Initial and final median distances using automatic landmarks from orthophotos. All four final medians round to approximately 22.05 cm.*

**Initial pose selection.** An exploratory score recovered 14/15 starts on overlapping shortlists. On 12 disjoint triples, same-class ranking recovered 10/12, geometry 11/12 and the pooled-target control 11/12. Recovery required median pose displacement ≤0.5 m and P90 ≤1 m relative to the same-seed unperturbed fit. Running ICP from all 36 candidates and then choosing one fit per triple recovered 12/12 with either score.

**Automatic correspondences.** Mutual RootSIFT matches [6] between 3DGS and LAS orthophotos supplied 89 inliers after robust 3D transform fitting. Strict same-class matching retained nine. Selecting confident feature positions improved the initial median from 27.07 to 26.27 cm on the full view. It helped in five of eight area-removal trials, but one initial median rose from 0.27 to 3.09 m. All four methods reached approximately 22.05 cm after ICP (Figure 4).

**Final alignment.** Preferring compatible late-stage neighbors changed zero correspondences. Upweighting built/paved pairs, removing corroborated conflicts and adjusting height using flat ground increased median distance by 0.045, 0.035 and 1.49 mm, respectively. None of the ten exploratory rules outperformed both controls.

**Label audit.** We visually reviewed 12 sampled building–ground conflicts. In four, both patches appeared built. A fifth had a visibly built source and an unclear target. Seven remained inconclusive. None of the 12 provided a verified example of a wrong physical correspondence accepted by ICP.

[[PAGE]]
### 5  ICP runtime with and without SegFormer
We timed complete registrations on an Apple M2 Pro. The fresh-label experiment paired geometric and semantic runs at three seeds. Each semantic run prepared orthographic imagery, ran both SegFormer models on CPU, wrote and reread fused labels, ranked PCA candidates and downweighted confident class conflicts in the last two ICP gates. Installed weights were local. The wall clock included process startup, data reads and saving the pose. Accuracy verification ran after timing.

![Timing results](figures/04_timing.png)
*Figure 5. A. Mean wall time over three seeds with fresh processes and ordinary operating-system caches. B. Semantic minus geometric time with ready labels. Bars in B are paired 95% percentile bootstrap intervals from 20,000 resamples of eight seed means. Panels use different scales and separate timing experiments.*

[[TIMING]]
*Table 2. Arithmetic means in seconds. The cached experiment includes eight seeds and two timing repeats per arm per seed. Differences are calculated before rounding.*

When labels were generated for each run, the semantic pipeline took 5.77 times as long as PCA + ICP. Preparing the labels accounted for 94.94 s per run. In the cached experiment, we ran each pair consecutively and reversed its order for the second repetition. All pairs used the same PCA start and identical geometric updates through the first seven gates. ICP alone averaged 16.11 s with geometry and 15.97 s with semantic weighting. The paired mean difference was −0.14 s (95% bootstrap interval −1.12 to +0.61 s). Differences varied from −3.10 s to +1.59 s across seeds, and only three of eight seed means favored the semantic arm. Whole registration, including label reads and transfer, averaged 0.79 s longer with semantics (95% interval −0.12 to +1.50 s).

We predefined comparable accuracy as paired absolute differences of at most 2 mm in both median and P90. Every pair met this criterion. The largest absolute difference in either statistic was below 0.5 mm. The mean median was 22.05 cm in both arms. The interval for ICP time spans zero, so these runs provide no reliable evidence of acceleration on 0929.

[[PAGE]]
### 6  BIM inspection and camera localization
The viewer places 3DGS, LAS and IFC meshes in a local metric frame. Its display uses the historical RTK/COLMAP-assisted scene export. The controlled PCA experiments estimate their transforms independently. IFC meshes receive the common origin shift [825800, 842100, 0] m. Each revision remains individually selectable; v3 retains the geometry of all 5,579 represented v2 elements and adds seven. The issued design status of v3 is unconfirmed.

[[BIM]]
*Table 3. Illustrative v3 groups. Each element contributed 500 area-weighted surface samples. The last two columns summarize the distribution of per-element median distances to LAS, in meters.*

**Calibrated photo to camera pose.** We tested 12 query photographs and excluded each query and its ten neighboring frames on either side from the reference set. RootSIFT retrieval selected five references. LAS depth and calibrated reference cameras in the shared frame supplied 2D–3D correspondences. EPnP inside RANSAC estimated the pose, followed by Levenberg–Marquardt refinement [6–8]. Query camera coordinates were reserved for comparison. About a quarter of the 150 × 150 pixel image blocks were withheld from pose fitting.

![Camera check](figures/05_camera.png)
*Figure 6. Camera-center differences for all queries relative to the historical COLMAP reconstruction [9]. Query 8 shows the largest difference.*

All 12 queries passed the internal gate, which required ≥25 fitting inliers, ≥20% inlier fraction, ≥10 control matches, ≥35% of controls within 3 pixels at 1200 × 900 resolution, ≥5% inlier hull coverage and positive depth. Median camera-center and rotation differences from COLMAP were 0.167 m and 0.055°. The largest were 0.486 m and 0.212°. The median fraction of control matches within 3 pixels was 89.2%.

[[PAGE]]
### 7  Interpretation and limitations
![Photo to model example](../../results/camera_localization/figures/query_07.png)
*Figure 7. Query 8, the largest camera-center discrepancy. Left to right: original photograph, projected LAS points in cyan and v3 BIM edges in yellow. The design wireframe includes hidden edges and the LAS overlay uses approximate visibility.*

**What the three comparisons measure.** Center-to-LAS distances quantify agreement of a rendering representation with sampled surfaces. BIM-to-LAS distances also depend on which portions of a designed element were visible. Buried piles in Table 3 illustrate that dependency. Camera-to-COLMAP distances measure consistency with a reconstruction that also supplied the reference poses. Each comparison has a different denominator and reference.

**Local accuracy can disagree with a global update.** Manually identified ramp correspondences in the final geometric gate favored raising the scene by 2.8–4.9 cm across the three seeds. Applying that shift increased the median on 24 withheld ramp centers from 19.66 to 19.95 cm, and the whole-scene median from 22.05 to 22.40 cm. Those 24 centers occupy one held-out source tile. Solar-roof and ramp estimates could also call for opposite vertical shifts. Excluding confidently classified vegetation improved the whole-scene median by only about 0.1 mm. These checks explain why a locally plausible correction may fail elsewhere.

**Statistical scope.** The 48,081 held-out centers provide dense sampling of one scene. Nearby centers and Gaussian footprints can span split boundaries. Spatial settings and semantic rendering were explored on this capture before the follow-up experiments. For equal-weight occupied spatial blocks, the estimated change from PCA to ICP was +0.31 m with a wide paired 95% interval [−7.56, +7.85] m; the pooled point median weights the dense regions more heavily. Timing repeats and overlapping area-removal trials likewise do not provide independent sites. Independent survey targets and camera ground truth were unavailable. Some withheld photographs may have contributed to the original reconstruction.

**Conclusion.** PCA + ICP is the primary registration method for 0929. It reduced the mean median distance from withheld 3DGS centers to LAS from 2.278 m to 22.05 cm. SegFormer ranking reproduced the geometric fits, and the timing ablation found no reliable ICP speedup with cached labels. Generating fresh labels increased total runtime nearly sixfold on the test machine. These results concern one capture and one LAS reference. Testing accuracy across sites would require additional captures and independent survey control.

[[PAGE]]
### Appendix   Transformation and reproducibility
For the 200-step geometric run at seed 17, the matrix below maps a homogeneous column vector in native 3DGS coordinates into the local LAS frame. Its upper-left block contains scale and rotation together. To express a local result globally, add the shared origin once to the translation column. Entries shown here are rounded; the archived matrix retains full precision.

[[MATRIX]]

The repository records input hashes, the fixed evaluation indices, per-stage transforms and stopping reasons. The controlled ablation verifier checked 48 configuration–seed results, recomputed PCA candidates and training rankings, and recomputed pointwise distances. Raw PLY, LAS, photographs, model weights and full scene exports are outside the public repository. The included tables and figures can be inspected without those raw inputs. Full numerical reruns require authorized local assets and the recorded environment. The manuscript reports only capture 0929.

[[EVIDENCE]]

### References
[[REFERENCES]]

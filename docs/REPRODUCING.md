# Reproducing the 0929 study

Use Python 3.11, the pinned requirements, and Node/npm for the viewer. Gaussian
rendering requires a C++17 compiler (`clang++` on the recorded macOS environment).
The public tests run without original assets or model weights.

## Input layout

```
assets/0929/0929.ply
assets/0929/0929.las
assets/0929/photos/
assets/0929/colmap/{cameras,images,points3D}.txt
assets/BIM/The Loop Federated Model v1.ifc
assets/BIM/The Loop Federated Model v2.ifc
assets/BIM/The Loop Federated Model v3.ifc
```

The PLY must contain the original Gaussian attributes, including rotations,
log-scales, opacity and spherical harmonics. No raw dataset download is provided.
All coordinates use metres relative to `[825800, 842100, 0]` after alignment.
A global transform already includes this origin; do not add it twice.

## Controlled registration ablation

Restore the two exact frozen semantic inputs privately:

```
results/segmentation/source_labels.npz
results/segmentation/target_labels.npz
```

Their hashes and those of the PLY/LAS are in
[the frozen protocol](../results/ablation/protocol.json). The inputs contain visible
training-point coordinates, fused class labels and confidence. They do not contain
fitted alignment matrices. The experiment reuses these labels rather than silently
changing segmentation while varying registration settings.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/run_registration_ablation.py --out results/ablation_new
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/verify_registration_ablation.py --out results/ablation_new
python scripts/report_registration_ablation.py --out results/ablation_new
```

The runner freezes its protocol before fitting and refuses to reuse an existing
protocol directory. Evaluation always uses the same fixed source indices. The
verifier recomputes PCA hypotheses, training candidate scores, all checkpoint
metrics, input hashes, inverse transforms and local/global conventions. It also
checks stop reasons and iteration counts, independently probes two additional
terminal updates for stationarity and two-step oscillation, and compares the
historical transform on the same held-out cohort. It does not repeat the full
optimization. Run it before the report
generator, which reads these additional checks.

The primary limit is 500 iterations per gate; 30- and 200-step controls isolate
the budget effect. The previous stopping tolerances and distance gates are
unchanged. Terminal convergence means the final numerical update reached its
tolerance, not that every earlier coarse stage converged or that the pose is
physically correct. Runs that still hit the limit remain in the tables.
Exact ties at the trimming quantile are included so zero-error matches are not
discarded. The new 30-step controls must reproduce the archived matrices and
metrics; verification fails if they do not.

Identical geometric fits are reused within each seed across variants that change
only semantic ranking. Reuse is explicit in each candidate's JSON. Runtime excludes
cached work and historical neural inference and includes first-use normal-cache
work; do not use it as an end-to-end speed comparison.

The [30-step archive](../results/ablation_30_iterations/ARCHIVE.md) preserves the
previous results and identifies their original code revision. It remains a required
comparison input, together with the historical baseline JSON. Neither its poses nor
the historical baseline pose is supplied to fitting; only their hashes enter the
frozen protocol, and the verifier uses them afterward. This follow-up was motivated
by a previously observed 200-step diagnostic, not by an independent new dataset.

## Rebuilding semantic inputs

Pinned upstream model names, revisions, files and hashes are recorded under
`models/`. Obtain their weights separately under the upstream terms; weights are
not redistributed. The renderer and segmentation adapters are included.

```sh
python scripts/prepare_single_date_semantics.py --out results/segmentation_rebuilt
```

This reconstructs the 0929 preprocessing: drone SegFormer predictions, a
Gaussian-rendered source image for the LoveDA building expert, LAS context
projection, and protected-class fusion. The stored projection normals are frozen
0929 preprocessing parameters, not fitted cross-cloud alignments. The original
cropping bounds were estimated before the current ablation; this historical
choice is disclosed rather than described as new blind preprocessing.

Keep rebuilt outputs separate. Check their arrays and hashes against the frozen
inputs before substituting them for reproduction. Different hardware/library
versions may change neural floating-point outputs. A changed cache defines a new
experiment and requires a newly frozen protocol.

## Viewer baseline and BIM

With source data restored, the existing single-date baseline can be rebuilt:

```sh
python scripts/align_0929.py
python scripts/export_3dgs.py
python scripts/prepare_bim.py
python scripts/report_bim.py
```

These commands overwrite their historical output paths. Preserve existing outputs
first if byte-for-byte reproduction matters. The committed scene manifest and
fixed-region diagnostic manifest describe the historical export. The new ablation
stores transforms separately and does not export replacements for the viewer.
Updating the baseline requires updating these viewer manifests as well; do not
present old metrics beside a newly changed export.

## Photo to camera pose

```sh
python scripts/run_camera_localization.py
python scripts/report_camera_localization.py
python scripts/localize_photo.py --image path/to/query.jpg \
  --calibration path/to/calibration.json --output results/camera_localization/new_pose.json
```

The first command creates reference features and reruns the 12-query experiment.
It requires original photographs, COLMAP calibration/reference poses, LAS, and the
historical baseline's COLMAP-to-LAS transform. The overlay report also needs the
BIM mesh. The single-photo command requires the resulting reference cache and a
new output path. The provided example calibration is specific to one camera/image;
do not apply it blindly to another lens or image geometry.

The query pose is not supplied to estimation. Reference poses are supplied.
The underlying LAS/COLMAP reconstruction may contain query photographs, so the
camera study remains an internal-consistency test.

## Full-set sampling study

The [sampling report](../results/sampling_study_0929/inspection.html) compares the
original record stride with complete-record spatial splitting, random fitting
samples, spatial fitting samples and a 40,000-point budget. All protocols use the
same evaluation-tile rule. Opacity logit > 0 corresponds to alpha > 0.5. Eligible
and opacity-excluded evaluation centers are reported separately.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=scripts python - <<'PY'
import run_sampling_study as study
study.OUT = study.ROOT / 'results/sampling_study_0929_new'
study.run()
study.report()
PY
```

The existing sampling runner uses a module-level output path. This invocation
sets a fresh destination in memory before running it.

This requires the original 0929 PLY/LAS and the original ablation evaluation and
200-cap outputs. Run the original ablation first or restore its authorized local
artifacts. The original 48,081-center subset is checked against the complete
evaluation cohort. The output includes per-stage timing, local/global matrices,
center-to-return metrics, a cell-balanced diagnostic and surface-supported
point-to-plane distances. The complete protocol and record accounting are
included with the published results.

## Native registration methods (Fast Robust ICP, Sparse ICP, small_gicp)

The published-method comparisons load a small C++ adapter from `.deps/` (override with `SPLAT2BIM_DEPS`). Build it once on macOS with Homebrew `eigen` and `libomp`:

```bash
mkdir -p .deps/inc
git clone https://github.com/yaoyx689/Fast-Robust-ICP.git .deps/Fast-Robust-ICP
git -C .deps/Fast-Robust-ICP checkout d6fdc925606749e4f4fa0290e92df2b6cb9e3f6a
ln -sfn /opt/homebrew/include/eigen3 .deps/inc/eigen
(
cd .deps
clang++ -std=c++17 -O3 -shared -fPIC -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -Iinc -I/opt/homebrew/include/eigen3 \
  -IFast-Robust-ICP -IFast-Robust-ICP/include ../scripts/published_icp_bridge.cpp \
  -L/opt/homebrew/opt/libomp/lib -lomp -Wl,-rpath,/opt/homebrew/opt/libomp/lib -o libpublished_icp.dylib
)
pip install small_gicp==1.0.1
```

The native source is obtained from the pinned upstream authors' repository.
Compiled libraries and downloaded dependencies stay in the ignored `.deps/`
directory. These instructions use Homebrew paths on Apple Silicon. Other systems
require their own compiler, Eigen and OpenMP paths.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/published_registration_methods.py --out results/published_methods_0929_new
```

This runner requires the original ablation evaluation set, frozen semantic caches
used by its shared loader, and the archived 200-cap matrices for all three seeds.
It evaluates ten settings at two insertion points. Native FRICP/Sparse ICP and
small_gicp run in separate worker processes because their OpenMP runtimes can
conflict in one process. Every worker has a 180-second timeout. Failed runs are
retained in the result records.

The checked-in `published_methods_0929_v2` artifacts preserve the original run's
hashes, matrices and verification record. Its runner originally resolved native
dependencies under a temporary directory. The current runner supports `.deps/`
and `SPLAT2BIM_DEPS`; this path-only edit changes the runner's file hash. The
historical reporter checks exact original script bytes and dependency paths, so
it will stop on that provenance mismatch. Generate new runs in a new output
directory to record the current code and dependency hashes, then verify/report
that new directory:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/report_published_methods.py --out results/published_methods_0929_new
```

The shared `registration_ablation.py` also contains explanatory English comments.
Its parsed Python syntax tree matches the pre-comment version. Historical byte
hashes remain recorded with their experiments.

## Geometric hypothesis screen

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/accuracy_hypotheses.py --out results/accuracy_hypotheses_0929_new
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python scripts/verify_accuracy_hypotheses.py --out results/accuracy_hypotheses_0929_new
```

This uses the same original evaluation cohort and baseline matrices. The two
small edge-eligibility records included under `structural_sampling_0929` document
why the existing edge evidence was insufficient for that arm. Detailed point
arrays, raw scan data, photographs and reconstruction exports require authorized
local inputs.

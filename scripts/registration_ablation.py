"""Controlled Sim(3) registration components; evaluation never selects a pose."""
# source = moving 3DGS centers; target = fixed LAS reference points.
# T maps source coordinates to the LAS frame using rotation, scale and translation.
# Training points select the pose; held-out points only measure its quality.
import itertools
import numpy as np
import open3d as o3d
# KD-tree: fast nearest-neighbor lookup in a reference cloud.
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# Apply x_new = sR @ x + t to an (N, 3) array of row vectors.
def apply(points,T):
    # T[:3,:3] contains scale times rotation; T[:3,3] is translation.
    return points@T[:3,:3].T+T[:3,3]


# Estimate a similarity transform from paired points: a[i] matches b[i].
def similarity(a,b):
    # Center both sets to solve for rotation and scale first.
    x=a-a.mean(0);y=b-b.mean(0)
    # SVD of the cross-covariance gives the best-fit rotation.
    u,s,vt=np.linalg.svd(y.T@x/len(x))
    # Correct the sign so the result rotates rather than mirrors the scene.
    sign=np.ones(3);sign[-1]=np.linalg.det(u@vt)
    # One positive scale is shared by all three spatial directions.
    scale=(s@sign)/np.mean(np.sum(x*x,axis=1));T=np.eye(4)
    T[:3,:3]=scale*(u*sign)@vt
    # Choose translation so the transformed source center meets the target center.
    T[:3,3]=b.mean(0)-T[:3,:3]@a.mean(0)
    return T


# PCA supplies rough starting poses; the caller ranks these candidates.
def pca_hypotheses(source,target):
    # Eigenvectors u/v give principal axes; eigenvalues a/b give axis variances.
    a,u=np.linalg.eigh(np.cov(source.T));b,v=np.linalg.eigh(np.cov(target.T))
    # Estimate the initial scale from the total spatial variance of each cloud.
    scale=np.sqrt(b.sum()/a.sum());out=[]
    # A PCA axis can point either way, so test all eight sign combinations.
    for signs in itertools.product([-1,1],repeat=3):
        R=v@np.diag(signs)@u.T
        # Reject reflections, leaving four proper rotation candidates.
        if np.linalg.det(R)<0:continue
        T=np.eye(4);T[:3,:3]=scale*R
        # Align the cloud centers after applying this rotation and scale.
        T[:3,3]=target.mean(0)-T[:3,:3]@source.mean(0);out.append(T)
    return out


# Replace points within each occupied voxel with one averaged point.
# size uses the coordinate units of the input cloud.
def voxel(points,size):
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return np.asarray(cloud.voxel_down_sample(size).points)


# Select at most limit points without replacement; seed makes this repeatable.
def sample(points,limit,seed):
    if len(points)<=limit:return points
    return points[np.sort(np.random.default_rng(seed).choice(len(points),limit,replace=False))]


# Assign whole spatial tiles to evaluation to separate fit and test centers.
def held_tiles(points):
    # Tile width is 0.4 in native source units, before alignment to metric LAS.
    tiles=np.floor(points/.4).astype(np.int64)
    # The caller excludes tiles selected by this mask from fitting.
    return tiles,tiles.sum(1)%4==0


# Optional ablation: prepare reliable same-class observations for pose scoring.
# Here source/target are dictionaries containing points, labels and confidence.
def semantic_classes(source,target,confidence,seed,shuffle=False):
    labels=source['labels'].copy()
    # Shuffling preserves class counts but breaks the point-to-label association.
    if shuffle:labels=np.random.default_rng(seed).permutation(labels)
    classes=[]
    for group in (1,2,3,4):
        # Keep observations above the confidence threshold on both sides.
        a=source['points'][(labels==group)&(source['confidence']>=confidence)]
        b=target['points'][(target['labels']==group)&(target['confidence']>=confidence)]
        # Require enough support, sample up to 512 source observations and
        # build a target KD-tree restricted to this class.
        if min(len(a),len(b))>=128:classes.append((group,sample(a,512,seed+group),cKDTree(b)))
    return classes


# Score a candidate on training observations; lower scores are better.
def scores(T,points,tree,classes,weight):
    # Geometric score: 75th percentile of nearest-target distances.
    geometry=float(np.quantile(tree.query(apply(points,T),workers=2)[0],.75))
    # Semantic score per class: P60 of same-class distances capped at 20 m.
    values=[float(np.quantile(np.minimum(t.query(apply(p,T),workers=2)[0],20.),.6)) for _,p,t in classes]
    # Give supported classes equal influence; require at least two classes.
    semantic=float(np.mean(values)) if len(values)>=2 else None
    # weight=0 uses geometry alone. With a positive weight, missing class
    # support makes the combined score unavailable (None).
    return {'geometry':geometry,'semantic':semantic,'combined':geometry+weight*semantic if weight and semantic is not None else (geometry if not weight else None)}


# Refine one starting pose using geometry. Semantic ranking happens upstream.
# iterations is a cap PER distance gate, with early stopping at each gate.
def refine(source,target,initial,trim=.75,iterations=500,fine_target=None):
    T=initial.copy();tree=cKDTree(target);trace=[]
    # Point-to-point ICP: progressively tighten the allowed pair distance in metres.
    for gate in (40.,20.,10.,5.):
        for iteration in range(iterations):
            # Transform the source, then find its nearest target neighbors.
            moved=apply(source,T);distance,index=tree.query(moved,workers=2)
            # Keep pairs inside the gate and the closest trim fraction.
            # Ties at the quantile can retain more than exactly 75% of points.
            keep=(distance<gate)&(distance<=np.quantile(distance,trim))
            if keep.sum()<30:raise ValueError('Insufficient point-to-point correspondences')
            # Fit an update to current pairs, then compose it with the old pose.
            delta=similarity(moved[keep],target[index[keep]]);T=delta@T
            # Stop when the RMS displacement caused by this update is small.
            movement=float(np.sqrt(np.mean(np.sum((apply(moved[keep],delta)-moved[keep])**2,axis=1))))
            if movement<gate*1e-5:break
        # Record whether this gate stopped by tolerance or exhausted its budget.
        trace.append({'stage':'point_to_point','gate_m':gate,'iterations':iteration+1,'pairs':int(keep.sum()),
                      'last_update':movement,'tolerance':gate*1e-5,'update_measure':'RMS correspondence displacement, metres',
                      'stop_reason':'tolerance' if movement<gate*1e-5 else 'iteration_limit'})
    # Preserve the intermediate point-to-point pose for stage comparisons.
    coarse=T.copy()
    # Point-to-plane ICP additionally uses local surface normals of the LAS cloud.
    if fine_target is not None:
        points,normals=fine_target;tree=cKDTree(points)
        for gate in (18.,9.,4.,2.,1.):
            for iteration in range(iterations):
                moved=apply(source,T);distance,index=tree.query(moved,workers=2,distance_upper_bound=gate)
                # Out-of-range queries have infinite distance. Capping at gate
                # keeps the trimming threshold finite; the strict gate rejects them.
                keep=(distance<gate)&(distance<=np.quantile(np.minimum(distance,gate),trim))
                if keep.sum()<100:raise ValueError('Insufficient point-to-plane correspondences')
                # p = transformed source; q = matched target; n = target normal.
                p=moved[keep];q=points[index[keep]];n=normals[index[keep]]
                # Signed distance from p to the tangent plane through q.
                residual=np.sum((p-q)*n,axis=1)
                # Huber-style weights reduce the influence of residuals over 0.25 m.
                # Use square-root weights because least squares squares residuals.
                w=np.sqrt(np.minimum(1,.25/np.maximum(abs(residual),1e-9)))
                # Jacobian columns describe small changes in 7 parameters:
                # rotation (3), translation (3), and log-scale (1).
                J=np.c_[np.cross(p,n),n,np.sum(p*n,axis=1)]
                # Solve the weighted linear system J * step = -residual.
                step=np.linalg.lstsq(J*w[:,None],-residual*w,rcond=None)[0]
                # Bound rotation to 0.08 rad, translation to 5 m and log-scale
                # to 0.05 per update by scaling the entire step if needed.
                step/=max(1,np.linalg.norm(step[:3])/.08,abs(step[6])/.05,np.linalg.norm(step[3:6])/5)
                # Exponentiating log-scale keeps the scale update positive.
                delta=np.eye(4);delta[:3,:3]=np.exp(step[6])*Rotation.from_rotvec(step[:3]).as_matrix()
                delta[:3,3]=step[3:6];T=delta@T
                # This norm mixes rotation, translation and log-scale units.
                # It is an optimization stop criterion, not a metre accuracy bound.
                if np.linalg.norm(step)<1e-6:break
            trace.append({'stage':'point_to_plane','gate_m':gate,'iterations':iteration+1,'pairs':int(keep.sum()),
                          'last_update':float(np.linalg.norm(step)),'tolerance':1e-6,'update_measure':'Norm of bounded rotation/translation/log-scale increment',
                          'stop_reason':'tolerance' if np.linalg.norm(step)<1e-6 else 'iteration_limit'})
    # Final pose, intermediate pose, and per-gate convergence diagnostics.
    return T,coarse,trace


# Summarize numerical stopping behavior; terminal_converged checks the last gate.
def convergence_summary(trace):
    return {'terminal_converged':trace[-1]['stop_reason']=='tolerance' if trace else None,
            'stages_at_limit':sum(t['stop_reason']=='iteration_limit' for t in trace),
            'total_iterations':sum(t['iterations'] for t in trace)}


# Prepare metric LAS points and local normals for point-to-plane ICP.
def fine_cloud(points,size):
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(voxel(points,size)))
    # Estimate each normal from at most 40 neighbors within a 3 m radius.
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3.,max_nn=40))
    return np.asarray(cloud.points),np.asarray(cloud.normals)


# Summarize supplied nearest-LAS distances. The caller chooses the cohort.
# Median/P90 describe typical and upper-tail distances; RMSE emphasizes large ones.
# within_* values are fractions in [0, 1], which reports can convert to percentages.
def measures(distances):
    return {'n':len(distances),'median_m':float(np.median(distances)),'p90_m':float(np.quantile(distances,.9)),
            'rmse_m':float(np.sqrt(np.mean(distances**2))),
            'within_025m':float(np.mean(distances<=.25)),'within_05m':float(np.mean(distances<=.5)),'within_1m':float(np.mean(distances<=1.))}


# Extract readable scale, rotation and translation from the saved 4x4 matrix.
def matrix_parts(T):
    # For a proper rotation, det(scale * R) = scale**3.
    scale=float(np.cbrt(np.linalg.det(T[:3,:3])))
    if not np.isfinite(T).all() or not scale>0:raise ValueError('Invalid similarity')
    # Remove scale and check that the remaining rotation is orthogonal.
    R=T[:3,:3]/scale
    np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-6)
    return {'scale':scale,'rotation':R.tolist(),'translation_local_m':T[:3,3].tolist()}

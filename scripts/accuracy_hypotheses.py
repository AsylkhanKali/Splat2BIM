"""Exploratory geometric refinements of the frozen 0929 PCA + ICP result.

Never changes the production registration, input data, or previous experiments.
Each arm starts from the archived 200-update pose, unless explicitly stated.
Training observations alone select restarts; the original test cohort is fixed.
"""
import argparse
import hashlib
import html
import json
import time
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d
from plyfile import PlyData
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, matrix_parts, measures, sample, voxel
from run_registration_ablation import load_data

SEEDS = [17, 29, 43]
BASE = ROOT / 'results/ablation'
OUT = ROOT / 'results/accuracy_hypotheses_0929'


def configurations():
    # Freeze this list before running. A negative result applies to these settings,
    # not to every possible implementation of the corresponding hypothesis.
    return [
        dict(id='baseline', title='Archived PCA + ICP', kind='archive'),
        dict(id='control', title='Extra ordinary plane-ICP gate', kind='plane'),
        dict(id='H01', title='Full LAS correspondences', target='full'),
        dict(id='H02', title='Real LAS representatives per voxel', target='representatives'),
        dict(id='H03a', title='30,000 fitting voxels', count=30000),
        dict(id='H03b', title='100,000 original fitting centers', source='raw', count=100000),
        dict(id='H04', title='Spatially balanced fitting sample', source='balanced'),
        dict(id='H05', title='Multiscale surface normals', normal='multiscale'),
        dict(id='H06', title='Weight by normal reliability', weighting='planarity'),
        dict(id='H07', title='Balance surface directions', weighting='directions'),
        dict(id='H08', title='Tight final distance gates', gates=[1., .5, .25]),
        dict(id='H09a', title='Adaptive Huber kernel', robust='adaptive'),
        dict(id='H09b', title='Adaptive Cauchy kernel', robust='cauchy'),
        dict(id='H10', title='Trim changes between gates', gates=[1., .5, .25], trims=[.9, .8, .7]),
        dict(id='H11', title='Generalized ICP, fixed scale', kind='gicp'),
        dict(id='H12', title='Reject incompatible normals', correspondence='normals'),
        dict(id='H13', title='Downweight nonreciprocal pairs', correspondence='reciprocal'),
        dict(id='H14', title='Plane + 0.1 point residual', point_weight=.1),
        dict(id='H15', title='Minimize training median directly', kind='median'),
        dict(id='H16', title='Fix scale during final ICP', rigid=True),
        dict(id='H17', title='Small restarts, training-selected', kind='restarts'),
        dict(id='H18', title='Verified edge constraints', kind='eligibility'),
        dict(id='H19', title='Colored ICP, fixed scale', kind='colored'),
        dict(id='o3d_control', title='Open3D rigid plane control', kind='o3d'),
        dict(id='H20', title='Filter Gaussian fitting quality', source='quality'),
    ]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def cloud(points, normals=None, colors=None):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if normals is not None:
        result.normals = o3d.utility.Vector3dVector(normals)
    if colors is not None:
        result.colors = o3d.utility.Vector3dVector(colors)
    return result


def representatives(points, size):
    """One actual observation closest to its OWN voxel's mean; no synthetic point."""
    keys = np.floor((points - points.min(0) + size / 2) / size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    centers = np.column_stack([np.bincount(inverse, weights=points[:, i]) / counts for i in range(3)])
    distance = np.sum((points - centers[inverse]) ** 2, axis=1)
    order = np.lexsort((np.arange(len(points)), distance, inverse))
    first = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
    return points[order[first]]


def local_geometry(points, radii=(3.,), k=40):
    """PCA normals and planarity from finite neighborhoods; never from test data."""
    tree = cKDTree(points)
    normals = np.empty_like(points)
    quality = np.zeros(len(points))
    k = min(k, len(points))
    for start in range(0, len(points), 20000):
        end = min(start + 20000, len(points))
        distance, index = tree.query(points[start:end], k=k, workers=2)
        local = points[index]
        best = np.full(end - start, -1.)
        best_n = np.tile([0., 0., 1.], (end-start, 1))
        for radius in radii:
            valid = distance <= radius
            count = valid.sum(1)
            mean = np.sum(local * valid[:, :, None], axis=1) / np.maximum(count[:, None], 1)
            delta = (local - mean[:, None]) * valid[:, :, None]
            covariance = np.einsum('nki,nkj->nij', delta, delta) / np.maximum(count[:, None, None], 1)
            eigenvalues, axes = np.linalg.eigh(covariance)
            score = np.maximum(0, eigenvalues[:, 1]-eigenvalues[:, 0]) / np.maximum(eigenvalues[:, 2], 1e-12)
            score[count < 6] = 0.
            choose = score > best
            best[choose] = score[choose]
            best_n[choose] = axes[choose, :, 0]
        normals[start:end] = best_n
        quality[start:end] = best
    return normals, quality


def balanced_sample(points, limit, seed, size=.1):
    """Round-robin sampling over occupied spatial cells, without duplicates."""
    rng = np.random.default_rng(seed)
    _, groups = np.unique(np.floor(points/size).astype(int), axis=0, return_inverse=True)
    order = np.lexsort((rng.random(len(points)), groups))
    first = np.r_[True, groups[order][1:] != groups[order][:-1]]
    beginnings = np.maximum.accumulate(np.where(first, np.arange(len(points)), 0))
    ranks = np.arange(len(points)) - beginnings
    chosen = order[np.lexsort((rng.random(len(points)), ranks))[:limit]]
    return points[np.sort(chosen)]


def point_jacobian(points, rigid=False):
    # d(Rp+t)/d(rotvec) = -[p]_x; each row corresponds to x, y, or z residual.
    n = len(points)
    result = np.concatenate([np.cross(points[:, None, :], np.eye(3)[None, :, :]),
                             np.broadcast_to(np.eye(3), (n, 3, 3)), points[:, :, None]], axis=2)
    return result[:, :, :6] if rigid else result


def plane_refine(fit, target, initial, cfg, source_normals=None, source_quality=None):
    """A bounded late Sim(3) update, with exactly one declared change per arm."""
    points, normals, quality, tree = target
    T = initial.copy()
    trace = []
    gates = cfg.get('gates', [1.])
    trims = cfg.get('trims', [.75] * len(gates))
    rigid = cfg.get('rigid', False)
    for gate, trim in zip(gates, trims):
        for iteration in range(cfg.get('iterations', 200)):
            moved = apply(fit, T)
            distance, index = tree.query(moved, workers=2, distance_upper_bound=gate)
            mask = (distance < gate) & (distance <= np.quantile(np.minimum(distance, gate), trim))
            kept = np.flatnonzero(mask)
            selected = index[kept]
            if cfg.get('correspondence') == 'normals':
                R = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
                compatible = abs(np.sum((source_normals[kept] @ R.T) * normals[selected], axis=1)) >= np.cos(np.pi/4)
                reliable = (source_quality[kept] >= .2) & (quality[selected] >= .2)
                keep = ~reliable | compatible
                kept, selected = kept[keep], selected[keep]
            if len(kept) < 100:
                raise ValueError('Fewer than 100 eligible fitting correspondences')
            p, q, n = moved[kept], points[selected], normals[selected]
            residual = np.sum((p-q)*n, axis=1)
            scale = .25
            if cfg.get('robust') in ('adaptive', 'cauchy'):
                scale = float(np.clip(1.4826*np.median(abs(residual-np.median(residual))), .03, .25))
            weights = np.minimum(1., scale/np.maximum(abs(residual), 1e-9))
            if cfg.get('robust') == 'cauchy':
                weights = 1/(1+(residual/scale)**2)
            if cfg.get('weighting') == 'planarity':
                weights *= np.clip(quality[selected], .05, 1.)
            if cfg.get('weighting') == 'directions':
                canonical = n * np.where(n[np.arange(len(n)), abs(n).argmax(1)] < 0, -1., 1.)[:, None]
                _, bins, counts = np.unique(np.round(canonical*2).astype(int), axis=0, return_inverse=True, return_counts=True)
                balance = 1/np.sqrt(counts[bins])
                weights *= np.clip(balance/np.mean(balance), .25, 4.)
            if cfg.get('correspondence') == 'reciprocal':
                back = cKDTree(moved).query(q, workers=2)[1]
                weights *= np.where(back == kept, 1., .25)
            jacobian = np.c_[np.cross(p, n), n, np.sum(p*n, axis=1)]
            if rigid:
                jacobian = jacobian[:, :6]
            w = np.sqrt(weights)
            J, rhs = jacobian*w[:, None], -residual*w
            if cfg.get('point_weight', 0):
                wp = np.sqrt(cfg['point_weight'])*w
                J = np.vstack([J, (point_jacobian(p, rigid)*wp[:, None, None]).reshape(-1, J.shape[1])])
                rhs = np.r_[rhs, (-(p-q)*wp[:, None]).ravel()]
            step = np.linalg.lstsq(J, rhs, rcond=None)[0]
            if rigid:
                step = np.r_[step, 0.]
            step /= max(1., np.linalg.norm(step[:3])/.08, abs(step[6])/.05, np.linalg.norm(step[3:6])/5.)
            delta = np.eye(4)
            delta[:3, :3] = np.exp(step[6])*Rotation.from_rotvec(step[:3]).as_matrix()
            delta[:3, 3] = step[3:6]
            T = delta @ T
            update = float(np.linalg.norm(step))
            if update < 1e-6:
                break
        trace.append(dict(gate_m=gate, trim=trim, iterations=iteration+1, pairs=len(kept),
                          last_update=update, robust_scale_m=scale,
                          stop_reason='tolerance' if update < 1e-6 else 'iteration_limit'))
    matrix_parts(T)
    return T, trace


def centered_delta(parameters, center):
    """Rotate and scale around the training scene center, not the world origin."""
    T = np.eye(4)
    T[:3, :3] = np.exp(parameters[6])*Rotation.from_rotvec(parameters[:3]).as_matrix()
    T[:3, 3] = center - T[:3, :3]@center + parameters[3:6]
    return T


def median_refine(fit, tree, initial):
    moved = apply(fit, initial)
    center = moved.mean(0)
    def objective(x):
        return float(np.median(tree.query(apply(moved, centered_delta(x, center)), workers=2)[0]))
    zero = np.zeros(7)
    result = minimize(objective, zero, method='Powell',
                      bounds=[(-.002, .002)]*3+[(-.25, .25)]*3+[(-.001, .001)],
                      options=dict(maxiter=200, maxfev=1500, xtol=1e-5, ftol=1e-7))
    # Selection is exclusively by training median, including the unchanged pose.
    keep = result.fun < objective(zero)
    T = centered_delta(result.x, center)@initial if keep else initial.copy()
    return T, [dict(function_evaluations=int(result.nfev), success=bool(result.success),
                    message=str(result.message), retained_update=bool(keep))]


def o3d_refine(fit, colors, target, target_colors, initial, kind):
    points, normals, _, _ = target
    source = cloud(apply(fit, initial), colors=colors)
    source.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3., max_nn=40))
    fixed = cloud(points, normals, target_colors)
    reg = o3d.pipelines.registration
    delta = np.eye(4)
    trace = []
    for gate in [1., .5, .25]:
        criteria = reg.ICPConvergenceCriteria(relative_fitness=1e-7, relative_rmse=1e-7, max_iteration=200)
        if kind == 'gicp':
            result = reg.registration_generalized_icp(source, fixed, gate, delta,
                       reg.TransformationEstimationForGeneralizedICP(epsilon=.001), criteria)
        elif kind == 'colored':
            result = reg.registration_colored_icp(source, fixed, gate, delta,
                       reg.TransformationEstimationForColoredICP(lambda_geometric=.968), criteria)
        else:
            result = reg.registration_icp(source, fixed, gate, delta,
                       reg.TransformationEstimationPointToPlane(), criteria)
        delta = result.transformation
        if len(result.correspondence_set) < 100:
            raise ValueError('Fewer than 100 Open3D correspondences')
        trace.append(dict(gate_m=gate, fitness=float(result.fitness), inlier_rmse=float(result.inlier_rmse),
                          iteration_cap=200, actual_iterations='not exposed by this Open3D API'))
    return delta @ initial, trace


def run(out):
    if out.exists():
        raise FileExistsError('Use a new directory; never overwrite frozen experiments.')
    out.mkdir(parents=True)
    inputs = [ROOT/'assets/0929/0929.ply', ROOT/'assets/0929/0929.las',
              ROOT/'scripts/registration_ablation.py', Path(__file__).resolve(),
              BASE/'evaluation.npz']
    inputs += [BASE/f'iteration_budget_200/{s}/result.json' for s in SEEDS]
    protocol = dict(date='0929', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        seeds=SEEDS, configurations=configurations(),
        inputs={str(p.relative_to(ROOT)): file_hash(p) for p in inputs},
        task='Explore late geometric refinements; not an independent site-level validation',
        start='Each seed uses its archived 200-update PCA + ICP transform; no new test-driven pose selection',
        fitting='Original training-only data and fit-only bounds. Ordinary sample: 10000 of 63498 source voxel means.',
        evaluation='Original 48081 withheld source centers to all 2499670 original LAS returns; no new cropping',
        selection='Restart candidates ranked on 20000 original training centers by full-LAS median; no test observations',
        H01='Full LAS centers; normals transferred from the same 0.6 m target to isolate reference sampling',
        H02='Actual closest-to-mean point in each 0.6 m voxel; normals estimated with radius 3 m / 40 neighbors',
        H03='30k voxel means and, separately, 100k original training centers; the latter also changes spatial density',
        H05='Choose highest-planarity normal among radius 1, 3, 6 m; up to 40 neighbors, minimum 6',
        H12='Reject normal angle >45 degrees only where both normal planarities are >=0.2',
        H13='Weight nonreciprocal nearest pairs by 0.25; keep reciprocal pairs at weight 1',
        H15='Bounded Powell optimization of TRAINING median only: rotation +/-0.002 rad, translation +/-0.25 m, log-scale +/-0.001; 1500 evaluations maximum',
        H17='Unchanged pose plus 6 translations of +/-0.2 m and 4 rotations of 0.05 degrees; ordinary final ICP, select training median',
        H18='Use existing sparse and dense edge eligibility audits; do not invent unsupported correspondences',
        H19='Gaussian DC color versus 16-bit LAS RGB, without photometric calibration; Open3D rigid plane comparator included',
        H20='Training-only filters: opacity >0.8, max Gaussian axis and axis ratio <= respective training P95; then ordinary source voxel size and sample cap',
        success='Descriptive: mean median improves >=2 mm, every seed improves, mean P90 worsens <=2 mm. Target: every seed median <0.20 m.',
        timing='Incremental refinement wall time only, excluding shared preparation and original PCA + ICP; not end-to-end benchmark',
        limitations=['One repeatedly explored capture. This is an exploratory screen of prespecified settings.',
                    'Seeds share the same scene and evaluation points; they are not independent datasets.',
                    'GICP and Colored ICP keep the previously estimated scale fixed; native Open3D control is included.',
                    'No thresholds, evaluation sampling, reconstruction centers, or production poses are changed.'])
    write_json(out/'protocol.json', protocol)
    print('Frozen protocol', out, flush=True)
    started = time.perf_counter()
    train, test, fit_ids, test_ids, tiles, las, _, _ = load_data()
    with np.load(BASE/'evaluation.npz') as frozen:
        np.testing.assert_array_equal(test_ids, frozen['source_indices'])
        np.testing.assert_array_equal(test, frozen['source'])
        np.testing.assert_array_equal(fit_ids, frozen['fit_indices'])
    assert len(test) == 48081 and not np.intersect1d(fit_ids, test_ids).size
    pool = voxel(train, .025)
    source_normals, source_quality = local_geometry(pool, radii=(.06,), k=30)
    pooltree = cKDTree(pool)
    fulltree = cKDTree(las)
    fine, normals = fine_cloud(las, .6)
    _, quality = local_geometry(fine)
    fine_tree = cKDTree(fine)
    targets = {'fine': (fine, normals, quality, fine_tree)}
    raw = PlyData.read(ROOT/'assets/0929/0929.ply', mmap='r')['vertex'].data[fit_ids]
    source_colors = np.clip(.5 + .28209479177387814*np.c_[raw['f_dc_0'], raw['f_dc_1'], raw['f_dc_2']], 0, 1)
    train_tree = cKDTree(train)
    laser = laspy.read(ROOT/'assets/0929/0929.las')
    las_colors = np.c_[laser.red, laser.green, laser.blue].astype(float)/65535.
    target_colors = las_colors[fulltree.query(fine, workers=2)[1]]
    axis = np.exp(np.c_[raw['scale_0'], raw['scale_1'], raw['scale_2']].astype(float))
    ratio = axis.max(1)/np.maximum(axis.min(1), 1e-12)
    good = (raw['opacity'] > np.log(4)) & (axis.max(1) <= np.quantile(axis.max(1), .95)) & (ratio <= np.quantile(ratio, .95))
    quality_pool = voxel(train[good], .025)
    rank = sample(train, 20000, 20929)
    counts = dict(train=len(train), test=len(test), LAS=len(las), source_voxels=len(pool),
                  quality_train=int(good.sum()), quality_voxels=len(quality_pool), fine_target=len(fine))
    write_json(out/'counts.json', counts)
    print('Prepared', counts, flush=True)
    results = []
    for cfg in configurations():
        name, kind = cfg['id'], cfg.get('kind', 'plane')
        if kind == 'eligibility':
            evidence = {}
            for mode in ['edges', 'dense_edges']:
                path = ROOT/f'results/structural_sampling_0929/{mode}/eligibility.json'
                evidence[mode] = dict(sha256=file_hash(path), **json.loads(path.read_text()))
            assert all(not e['eligible'] for e in evidence.values())
            results.append(dict(id=name, seed=None, title=cfg['title'], status='ineligible_existing_evidence', evidence=evidence))
            write_json(out/'results.json', results)
            continue
        # Shared preparation is recorded separately from each solver's wall time.
        prep = time.perf_counter()
        target_name = cfg.get('target', 'fine')
        if cfg.get('normal') == 'multiscale':
            target_name = 'multiscale'
        if target_name not in targets:
            if target_name == 'full':
                lookup = fine_tree.query(las, workers=2)[1]
                targets[target_name] = (las, normals[lookup], quality[lookup], fulltree)
            elif target_name == 'representatives':
                pts = representatives(las, .6)
                c = cloud(pts)
                c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3., max_nn=40))
                targets[target_name] = (pts, np.asarray(c.normals), np.ones(len(pts)), cKDTree(pts))
            elif target_name == 'multiscale':
                multi_n, multi_q = local_geometry(fine, (1., 3., 6.))
                targets[target_name] = (fine, multi_n, multi_q, fine_tree)
        prepare_seconds = time.perf_counter()-prep
        for seed in SEEDS:
            ref = json.loads((BASE/f'iteration_budget_200/{seed}/result.json').read_text())
            initial = np.array(ref['matrix'])
            count = cfg.get('count', 10000)
            source = cfg.get('source', 'ordinary')
            fit = sample(train if source == 'raw' else quality_pool if source == 'quality' else pool, count, seed)
            if source == 'balanced':
                fit = balanced_sample(pool, count, seed)
            begin = time.perf_counter()
            try:
                if kind == 'archive':
                    T, trace = initial.copy(), []
                elif kind == 'median':
                    T, trace = median_refine(fit, fulltree, initial)
                elif kind in ('gicp', 'colored', 'o3d'):
                    colors = source_colors[train_tree.query(fit, workers=2)[1]]
                    T, trace = o3d_refine(fit, colors, targets['fine'], target_colors, initial, kind)
                elif kind == 'restarts':
                    center = apply(fit, initial).mean(0)
                    perturbations = [np.zeros(7)]
                    for ax in range(3):
                        for sign in (-1, 1):
                            p = np.zeros(7); p[3+ax] = sign*.2; perturbations.append(p)
                    rng = np.random.default_rng(seed+17000)
                    for _ in range(4):
                        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
                        perturbations.append(np.r_[axis*np.deg2rad(.05), np.zeros(4)])
                    candidates = [(float(np.median(fulltree.query(apply(rank, initial), workers=2)[0])), initial, [], -1)]
                    for j, p in enumerate(perturbations):
                        candidate, steps = plane_refine(fit, targets['fine'], centered_delta(p, center)@initial, {})
                        score = float(np.median(fulltree.query(apply(rank, candidate), workers=2)[0]))
                        candidates.append((score, candidate, steps, j))
                    selected = min(candidates, key=lambda x: (x[0], x[3]))
                    _, T, trace, chosen = selected
                    trace = trace + [dict(selected_restart=chosen, training_candidates=[dict(index=x[3], median_m=x[0]) for x in candidates])]
                else:
                    indices = pooltree.query(fit, workers=2)[1]
                    T, trace = plane_refine(fit, targets[target_name], initial, cfg, source_normals[indices], source_quality[indices])
                seconds = time.perf_counter()-begin
                parts = matrix_parts(T)
                errors = fulltree.query(apply(test, T), workers=2)[0]
                if kind == 'archive':
                    with np.load(BASE/f'iteration_budget_200/{seed}/errors.npz') as f:
                        np.testing.assert_allclose(errors, f['distance_m'], rtol=0, atol=1e-8)
                folder = out/name/str(seed)
                folder.mkdir(parents=True)
                np.savez_compressed(folder/'errors.npz', distance_m=errors)
                np.savetxt(folder/'T_local.txt', T, fmt='%.17g')
                world = T.copy(); world[:3, 3] += ORIGIN
                np.savetxt(folder/'T_global.txt', world, fmt='%.17g')
                record = dict(id=name, title=cfg['title'], seed=seed, status='evaluated',
                    config=cfg, fit_count=len(fit), metrics=measures(errors), parts=parts,
                    training_median_m=float(np.median(fulltree.query(apply(rank, T), workers=2)[0])),
                    incremental_seconds=seconds, shared_target_prepare_seconds=prepare_seconds, trace=trace)
                write_json(folder/'result.json', record)
                print(name, seed, 'median_cm', round(record['metrics']['median_m']*100, 5),
                      'P90_cm', round(record['metrics']['p90_m']*100, 4), 'seconds', round(seconds, 2), flush=True)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                record = dict(id=name, title=cfg['title'], seed=seed, status='failed', reason=str(error))
                print(name, seed, 'FAILED', str(error), flush=True)
            results.append(record)
            write_json(out/'results.json', results)
    for path, digest in protocol['inputs'].items():
        assert file_hash(ROOT/path) == digest, path
    write_json(out/'completed.json', dict(total_seconds=time.perf_counter()-started,
                evaluated=sum(x['status']=='evaluated' for x in results),
                failed=sum(x['status']=='failed' for x in results), immutable_inputs_unchanged=True))
    report(out)


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results = json.loads((out/'results.json').read_text())
    base = {r['seed']:r for r in results if r['id']=='baseline' and r['status']=='evaluated'}
    rows = []
    for cfg in configurations():
        chosen = [r for r in results if r['id']==cfg['id'] and r['status']=='evaluated']
        if len(chosen) != 3:
            continue
        delta = [(r['metrics']['median_m']-base[r['seed']]['metrics']['median_m'])*1000 for r in chosen]
        p90_delta = np.mean([(r['metrics']['p90_m']-base[r['seed']]['metrics']['p90_m'])*1000 for r in chosen])
        rows.append(dict(id=cfg['id'], title=cfg['title'],
            median_cm=float(np.mean([r['metrics']['median_m'] for r in chosen])*100),
            p90_cm=float(np.mean([r['metrics']['p90_m'] for r in chosen])*100),
            delta_median_mm=float(np.mean(delta)), delta_p90_mm=float(p90_delta),
            improved_seeds=int(sum(d<0 for d in delta)),
            material_screen_pass=bool(np.mean(delta)<=-2 and max(delta)<0 and p90_delta<=2),
            all_seeds_below_20cm=bool(all(r['metrics']['median_m']<.2 for r in chosen)),
            incremental_seconds=float(np.mean([r['incremental_seconds'] for r in chosen]))))
    write_csv(out/'summary.csv', rows)
    write_json(out/'summary.json', rows)
    shown = [r for r in rows if r['id'] not in ('baseline', 'control', 'o3d_control')]
    shown.sort(key=lambda r:r['delta_median_mm'])
    fig, axes = plt.subplots(1,2,figsize=(12,9),gridspec_kw={'width_ratios':[1.8,1]})
    yy = np.arange(len(shown))
    colors = ['#007b78' if r['delta_median_mm']<0 else '#bb5b32' for r in shown]
    axes[0].barh(yy,[r['delta_median_mm'] for r in shown],color=colors)
    axes[0].set_yticks(yy,[f"{r['id']}  {r['title']}" for r in shown],fontsize=9)
    axes[0].invert_yaxis();axes[0].axvline(0,color='#333333',lw=1)
    axes[0].set_xlabel('Change in median (mm); left is better')
    axes[1].barh(yy,[r['delta_p90_mm'] for r in shown],color='#728395')
    axes[1].set_yticks(yy,[]);axes[1].invert_yaxis();axes[1].axvline(0,color='#333333',lw=1)
    axes[1].set_xlabel('Change in P90 (mm); left is better')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('0929 · Late geometric refinements\nSame 48,081 centers and full LAS reference; mean of 3 seeds',fontsize=14)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    table = ''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in
        [r['id'],r['title'],f"{r['median_cm']:.4f}",f"{r['delta_median_mm']:+.3f}",f"{r['p90_cm']:.3f}",f"{r['delta_p90_mm']:+.3f}",f"{r['improved_seeds']}/3",'yes' if r['material_screen_pass'] else 'no'])+'</tr>' for r in rows)
    failures = [r for r in results if r['status']=='failed']
    text = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>0929 · Geometric accuracy hypotheses</title><style>body{{font:17px/1.6 system-ui,sans-serif;max-width:1160px;margin:40px auto;padding:0 24px;color:#18303e}}h1{{font-size:36px;line-height:1.2}}h2{{margin-top:40px}}img{{width:100%;height:auto}}table{{border-collapse:collapse;font-size:14px;width:100%}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #dce4e6}}th{{background:#edf3f4}}.scroll{{overflow:auto}}a{{color:#007b78}}</style>
<h1>Can late refinement beat 22.05 cm?</h1><p>0929 · PCA + ICP geometric follow-up · 20 hypotheses · three seeds.</p>
<p>Every fitted variant starts from the archived 200-update PCA + ICP result. We measure distances from the same <strong>48,081 withheld Gaussian centers</strong> to the complete original LAS. This screen changes the pose, never the evaluation cohort.</p>
<p><strong>Reading the figure:</strong> negative changes are improvements. Check the median and P90 together: reducing typical error can still worsen the upper tail. These are millimetres of change, not centimetres.</p>
<img src="comparison.png" alt="Paired bars showing changes in median and P90 for each geometric refinement">
<h2>Measured results</h2><p>The descriptive screen requires at least a 2 mm mean median improvement, improvement for all three seeds, and at most 2 mm mean P90 deterioration. It is not a statistical significance test.</p>
<div class="scroll"><table><thead><tr><th>ID</th><th>Setting</th><th>Median cm</th><th>Change mm</th><th>P90 cm</th><th>P90 change mm</th><th>Seeds improved</th><th>Screen pass</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>How to interpret the controls</h2><p>Baseline is the untouched archived result. Control adds another ordinary point-to-plane gate. H11 (GICP) and H19 (Colored ICP) keep scale fixed; compare them also with the Open3D rigid plane control. H15 optimizes the training median directly. H17 selects small restarts on training points alone.</p>
<h2>H18: edge constraints are not evaluable yet</h2><p>The existing sparse and dense geometry audits both found only one eligible paired fit line, with no second independent direction. We retained the eligibility rules. This is insufficient support, not evidence that edge-based registration cannot work.</p>
<h2>Limits</h2><p>This is one previously explored capture. Three seeds are sampling checks, not three independent scenes. Settings were frozen before this run; comparison across many variants is still exploratory. An improvement against LAS does not establish surveyed absolute accuracy. Only late refinements were tested; this does not exhaust each hypothesis.</p>
<p>Incremental timing in the CSV excludes shared preparation and the original PCA + ICP. Open3D does not expose actual iteration counts through the API used here. Failed numerical runs: {len(failures)}.</p>
<p><a href="protocol.json">Frozen protocol</a> · <a href="summary.csv">Summary CSV</a> · <a href="results.json">Full results and traces</a> · <a href="completed.json">Integrity check</a></p></html>'''
    (out/'inspection.html').write_text(text)
    print('Report',out/'inspection.html',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    report(args.out) if args.report_only else run(args.out)

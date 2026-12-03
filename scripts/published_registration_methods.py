"""Compare published registration implementations on the frozen 0929 cohort.

Run algorithms at two archived stages and evaluate both their direct result and
the result after identical production-style Sim(3) polishing. Never selects a
pose on test errors. Third-party algorithms run in isolated, bounded workers.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from accuracy_hypotheses import cloud, local_geometry, plane_refine, write_json
from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, matrix_parts, measures, sample, voxel
from run_registration_ablation import load_data

OUT = ROOT/'results/published_methods_0929_v2'
DEPS = Path(os.environ.get('SPLAT2BIM_DEPS', ROOT/'.deps'))
SEEDS = [17,29,43]
REFERENCES = {
    'symmetric': 'https://gfx.cs.princeton.edu/pubs/Rusinkiewicz_2019_ASO/index.php',
    'symmetric_implementation': 'https://www.open3d.org/docs/latest/tutorial/pipelines/icp_registration.html',
    'ndt': 'https://www.open3d.org/docs/latest/tutorial/pipelines/ndt_registration.html',
    'vgicp': 'https://github.com/koide3/small_gicp',
    'fricp': 'https://arxiv.org/abs/2007.07627',
    'fricp_implementation': 'https://github.com/yaoyx689/Fast-Robust-ICP',
    'sparse': 'https://github.com/OpenGP/sparseicp',
}


def methods():
    return [
        dict(id='production_control',label='Common Sim(3) refinement only',kind='identity'),
        dict(id='plane_control',label='Open3D rigid point-to-plane',kind='plane'),
        dict(id='symmetric',label='Symmetric ICP',kind='symmetric'),
        dict(id='ndt',label='Normal Distributions Transform',kind='ndt'),
        dict(id='vgicp_100',label='Voxelized GICP · 1.0 m',kind='vgicp',resolution=1.),
        dict(id='vgicp_050',label='Voxelized GICP · 0.5 m',kind='vgicp',resolution=.5),
        dict(id='fricp_point',label='Fast Robust ICP · point-to-point',kind='native',mode=3),
        dict(id='fricp_plane',label='Fast Robust ICP · point-to-plane',kind='native',mode=5),
        dict(id='sparse_point',label='Sparse ICP · point-to-point',kind='native',mode=6),
        dict(id='sparse_plane',label='Sparse ICP · point-to-plane',kind='native',mode=7),
    ]


def native_registration(source,target,normals,mode):
    library=ctypes.CDLL(str(DEPS/'libpublished_icp.dylib'))
    pointer=ctypes.POINTER(ctypes.c_double)
    function=library.published_icp
    function.argtypes=[pointer,ctypes.c_int,pointer,pointer,ctypes.c_int,ctypes.c_int,pointer,pointer]
    function.restype=ctypes.c_int
    source,target,normals=[np.ascontiguousarray(x,dtype=np.float64) for x in (source,target,normals)]
    T=np.empty((4,4));info=np.zeros(3)
    ptr=lambda x:x.ctypes.data_as(pointer)
    status=function(ptr(source),len(source),ptr(target),ptr(normals),len(target),mode,ptr(T),ptr(info))
    if status:
        raise ValueError(f'Native registration returned error {status}')
    matrix_parts(T)
    return T,[dict(upstream_iteration_counter=float(info[0]),native_seconds=float(info[1]),normalization_scale_m=float(info[2]))]


def solve(mapped,source_normals,fine,normals,las,cfg,start):
    """All published solvers return a rigid correction of already metric points."""
    kind=cfg['kind'];delta=np.eye(4);trace=[]
    gates=[1.,.5,.25] if start=='final' else [5.,2.,1.,.5]
    if kind=='identity':
        return delta,trace
    if kind=='native':
        return native_registration(mapped,fine,normals,cfg['mode'])
    if kind=='vgicp':
        sys.path.insert(0,str(DEPS/'python'))
        import small_gicp
        target,_=small_gicp.preprocess_points(fine,downsampling_resolution=.01,num_neighbors=20,num_threads=2)
        source,_=small_gicp.preprocess_points(mapped,downsampling_resolution=.01,num_neighbors=20,num_threads=2)
        voxelmap=small_gicp.GaussianVoxelMap(cfg['resolution']);voxelmap.insert(target)
        for gate in gates:
            r=small_gicp.align(voxelmap,source,init_T_target_source=delta,
                max_correspondence_distance=gate,num_threads=2,max_iterations=200,
                rotation_epsilon=1e-7,translation_epsilon=1e-5)
            if r.num_inliers<100:
                raise ValueError('Fewer than 100 VGICP inliers')
            delta=r.T_target_source
            trace.append(dict(gate_m=gate,iterations=int(r.iterations),converged=bool(r.converged),inliers=int(r.num_inliers)))
        return delta,trace
    source=cloud(mapped,source_normals)
    reg=o3d.pipelines.registration
    if kind=='ndt':
        target=cloud(np.array(las,copy=True))
        for resolution in ([2.,1.] if start=='final' else [4.,2.,1.]):
            option=reg.NormalDistributionsTransformOption()
            option.voxel_size=resolution;option.min_points_per_voxel=6
            option.covariance_regularization=.001;option.max_iteration=200
            option.transformation_epsilon=1e-7;option.relative_objective=1e-7
            option.outlier_threshold=9.;option.neighbor_search_type=1
            r=reg.registration_ndt(source,target,option,delta)
            delta=r.transformation
            trace.append(dict(voxel_m=resolution,fitness=float(r.fitness),inlier_rmse=float(r.inlier_rmse),
                              actual_iterations='not exposed by Open3D API'))
        return delta,trace
    target=cloud(np.array(fine,copy=True),np.array(normals,copy=True))
    for gate in gates:
        criteria=reg.ICPConvergenceCriteria(relative_fitness=1e-7,relative_rmse=1e-7,max_iteration=200)
        if kind=='symmetric':
            r=reg.registration_symmetric_icp(source,target,gate,delta,reg.TransformationEstimationSymmetric(),criteria)
        else:
            r=reg.registration_icp(source,target,gate,delta,reg.TransformationEstimationPointToPlane(),criteria)
        if len(r.correspondence_set)<100:
            raise ValueError('Fewer than 100 Open3D correspondences')
        delta=r.transformation
        trace.append(dict(gate_m=gate,fitness=float(r.fitness),inlier_rmse=float(r.inlier_rmse),
                          actual_iterations='not exposed by Open3D API'))
    return delta,trace


def worker(request_path):
    req=json.loads(request_path.read_text());cache=Path(req['cache'])
    saved=np.load(cache/f"source_{req['seed']}.npz")
    initial=np.asarray(req['initial'])
    R=initial[:3,:3]/np.cbrt(np.linalg.det(initial[:3,:3]))
    started=time.perf_counter()
    delta,trace=solve(apply(saved['fit'],initial),saved['normals']@R.T,
        np.load(cache/'fine.npy',mmap_mode='r'),np.load(cache/'normals.npy',mmap_mode='r'),
        np.load(cache/'las.npy',mmap_mode='r'),req['config'],req['start'])
    matrix_parts(delta)
    np.testing.assert_allclose(np.linalg.det(delta[:3,:3]),1.,rtol=0,atol=1e-6)
    write_json(Path(req['result_path']),dict(matrix=(delta@initial).tolist(),trace=trace,
                                          method_seconds=time.perf_counter()-started))


def run(out):
    if out.exists():
        raise FileExistsError('Frozen run directories are never overwritten')
    out.mkdir(parents=True);cache=out/'cache';cache.mkdir()
    old=ROOT/'results/ablation'
    inputs=[ROOT/'assets/0929/0929.ply',ROOT/'assets/0929/0929.las',old/'evaluation.npz',
        Path(__file__).resolve(),ROOT/'scripts/published_icp_bridge.cpp',ROOT/'scripts/accuracy_hypotheses.py',
        ROOT/'scripts/registration_ablation.py']
    inputs += [old/f'iteration_budget_200/{s}/{n}' for s in SEEDS for n in ['T_final_local.txt','T_point_to_point_icp_local.txt']]
    upstream=subprocess.check_output(['git','rev-parse','HEAD'],cwd=DEPS/'Fast-Robust-ICP',text=True).strip()
    protocol=dict(date='0929',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        methods=methods(),seeds=SEEDS,starts=['final','coarse'],references=REFERENCES,
        input_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in inputs},
        versions=dict(numpy=np.__version__,open3d=o3d.__version__,small_gicp='1.0.1',fricp_commit=upstream),
        external_sha256={str(p):file_hash(p) for p in [DEPS/'libpublished_icp.dylib',
            DEPS/'Fast-Robust-ICP/FRICP.h',DEPS/'Fast-Robust-ICP/ICP.h',DEPS/'Fast-Robust-ICP/AndersonAcceleration.h']},
        evaluation='All original 48081 held centers to all original LAS returns. No filtering or metric changes.',
        source='Same 10000 fitting voxel means per seed as archived baseline; normals from full training pool.',
        target='0.6 m LAS means for correspondence methods. NDT uses raw LAS to estimate cell distributions.',
        starts_description='Archived final Sim(3), or archived point-to-point ICP Sim(3), before point-to-plane.',
        normalization='Native authors code: shared center and common bounding-box-diagonal scale, inverted exactly; no independent recentering.',
        native='Unchanged algorithms from pinned authors FRICP repository, including its Sparse ICP implementation; p=.4, stop=1e-8 in normalized units, max_icp=200. Sparse max_outer=100, max_inner=1. Robust plane code internally uses its own 6-to-10 iteration continuation stages.',
        scale='Published methods estimate 6-DoF corrections; inherited similarity scale is fixed. Direct and common Sim(3) polished outputs are both reported.',
        polish='Same robust Sim(3) point-to-plane gates [18,9,4,2,1] m, trim .75, Huber .25 m, cap 200 per gate.',
        selection='No test-based pose selection. Every prespecified result is retained, including failures and worsening.',
        timeout_per_method_seconds=180,
        success='Descriptive >=2mm mean median reduction, improvement in all 3 seeds, mean P90 increase <=2mm; target median <20cm for every seed.',
        limitations=['One previously explored capture; exploratory comparisons, not an independent validation set.',
                    'The two initializations share a geometric point-to-point prefix; these are not complete global registration tests.',
                    'Method-specific preprocessing and objectives differ. This is not a claim of exhaustive parameter tuning.',
                    'No nonrigid deformation, reconstruction retraining, evaluation-point removal, or ground truth pose is used.'])
    write_json(out/'protocol.json',protocol)
    print('Frozen published-method experiment',flush=True)
    train,test,fit_ids,test_ids,_,las,*_=load_data()
    with np.load(old/'evaluation.npz') as e:
        np.testing.assert_array_equal(test,e['source']);np.testing.assert_array_equal(test_ids,e['source_indices'])
        np.testing.assert_array_equal(fit_ids,e['fit_indices'])
    assert len(test)==48081 and not np.intersect1d(fit_ids,test_ids).size
    fulltree=cKDTree(las)
    pool=voxel(train,.025);pool_tree=cKDTree(pool)
    sn,_=local_geometry(pool,(.06,),30)
    fine,normals=fine_cloud(las,.6);fine_tree=cKDTree(fine)
    for name,array in [('fine',fine),('normals',normals),('las',las)]:
        np.save(cache/f'{name}.npy',array)
    for seed in SEEDS:
        fit=sample(pool,10000,seed)
        np.savez(cache/f'source_{seed}.npz',fit=fit,normals=sn[pool_tree.query(fit)[1]])
    records=[]
    for start in ['final','coarse']:
        for cfg in methods():
            for seed in SEEDS:
                folder=out/start/cfg['id']/str(seed);folder.mkdir(parents=True)
                suffix='final' if start=='final' else 'point_to_point_icp'
                initial=np.loadtxt(old/f'iteration_budget_200/{seed}/T_{suffix}_local.txt')
                req=dict(cache=str(cache),seed=seed,initial=initial.tolist(),config=cfg,start=start,result_path=str(folder/'worker_result.json'))
                write_json(folder/'request.json',req)
                begin=time.perf_counter()
                try:
                    with (folder/'worker.log').open('w') as log:
                        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(folder/'request.json')],
                            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180,
                            env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
                    result=json.loads((folder/'worker_result.json').read_text())
                    T=np.asarray(result['matrix']);matrix_parts(T)
                    fit=np.load(cache/f'source_{seed}.npz')['fit']
                    polish_start=time.perf_counter()
                    polished,trace=plane_refine(fit,(fine,normals,np.ones(len(fine)),fine_tree),T,dict(gates=[18.,9.,4.,2.,1.]))
                    polish_seconds=time.perf_counter()-polish_start
                    metrics={}
                    for stage,pose in [('direct',T),('polished',polished)]:
                        d=fulltree.query(apply(test,pose),workers=2)[0]
                        metrics[stage]=measures(d)
                        np.savez_compressed(folder/f'{stage}_errors.npz',distance_m=d)
                        np.savetxt(folder/f'T_{stage}_local.txt',pose,fmt='%.17g')
                        global_pose=pose.copy();global_pose[:3,3]+=ORIGIN
                        np.savetxt(folder/f'T_{stage}_global.txt',global_pose,fmt='%.17g')
                    record=dict(start=start,id=cfg['id'],label=cfg['label'],seed=seed,status='evaluated',metrics=metrics,
                        method_seconds=result['method_seconds'],polish_seconds=polish_seconds,
                        trace=result['trace'],polish_trace=trace,worker_and_evaluation_seconds=time.perf_counter()-begin)
                    if cfg['id']=='production_control' and start=='coarse':
                        expected=np.loadtxt(old/f'iteration_budget_200/{seed}/T_final_local.txt')
                        np.testing.assert_allclose(polished,expected,rtol=0,atol=1e-7)
                    print(start,cfg['id'],seed,'direct_cm',round(metrics['direct']['median_m']*100,5),
                          'polished_cm',round(metrics['polished']['median_m']*100,5),flush=True)
                except (subprocess.TimeoutExpired,subprocess.CalledProcessError,ValueError,np.linalg.LinAlgError) as error:
                    record=dict(start=start,id=cfg['id'],label=cfg['label'],seed=seed,status='failed',reason=str(error))
                    print('FAILED',start,cfg['id'],seed,str(error),flush=True)
                write_json(folder/'result.json',record);records.append(record)
                write_json(out/'results.json',records)
    for name,digest in protocol['input_sha256'].items():
        assert file_hash(ROOT/name)==digest,name
    write_json(out/'completed.json',dict(records=len(records),evaluated=sum(r['status']=='evaluated' for r in records),
                                       failed=sum(r['status']=='failed' for r in records),input_hashes_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--worker',type=Path)
    args=parser.parse_args()
    worker(args.worker) if args.worker else run(args.out)

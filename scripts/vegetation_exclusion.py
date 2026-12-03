"""Frozen, count-matched vegetation exclusion ablation for capture 0929."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from project_data import ROOT, file_hash, write_csv
from registration_ablation import apply, fine_cloud, matrix_parts, measures, refine, voxel
from run_registration_ablation import load_data
from run_semantic_icp import BASE, SEEDS, archive, write_json
from semantic_icp import plane_gates, transfer_labels
from structural_sampling import SEG, native_uv, save_run

OUT = ROOT/'results/semantic_exclusion_0929'
PILOT = ROOT/'results/semantic_icp_0929'


def surface_normals(points):
    _, neighbors = cKDTree(points).query(points,k=16)
    local = points[neighbors]
    local -= local.mean(axis=1,keepdims=True)
    _, vectors = np.linalg.eigh(local.transpose(0,2,1) @ local)
    return vectors[:,:,0]


def mask_fields(points, predictions, uv, radius, tile_width, up, normals):
    labels, observation = transfer_labels(points,predictions,radius)
    xy = np.floor(uv[observation]/tile_width).astype(int)
    tilt = np.degrees(np.arccos(np.clip(abs(normals @ up),0,1)))
    groups = np.c_[xy,np.digitize(tilt,[15,35,65])]
    _, codes = np.unique(groups,axis=0,return_inverse=True)
    return labels,codes


def masks(labels,codes,seed):
    semantic = np.isin(labels,[4,5,6])
    known = np.flatnonzero(labels!=0)
    ordered = known[np.argsort(codes[known],kind='stable')]
    rng = np.random.default_rng(seed)
    placebo = np.zeros(len(labels),dtype=bool)
    for idx in np.split(ordered,np.flatnonzero(np.diff(codes[ordered]))+1):
        count = int(semantic[idx].sum())
        if count:
            placebo[rng.choice(idx,count,replace=False)] = True
    np.testing.assert_array_equal(np.sort(codes[semantic]),np.sort(codes[placebo]))
    assert not np.any(placebo & (labels==0))
    return {'none':np.zeros(len(labels),bool),'semantic':semantic,'placebo':placebo}


def summarize_mask(seed,cloud,labels,selection):
    a,b=selection['semantic'],selection['placebo']
    return dict(seed=seed,cloud=cloud,total=len(labels),known=int((labels!=0).sum()),
                vegetation=int((labels==4).sum()),water=int((labels==5).sum()),movable=int((labels==6).sum()),
                removed=int(a.sum()),placebo_removed=int(b.sum()),overlap=int((a&b).sum()),
                semantic_only=int((a&~b).sum()))


def coverage_diagnostic(fit,source_labels,fine,las_labels,ref):
    moved=apply(fit,ref)
    d,idx=cKDTree(fine).query(moved,workers=2)
    kept=(d<1.) & (d<=np.quantile(np.minimum(d,1.),.75))
    a,b=np.isin(source_labels,[4,5,6]),np.isin(las_labels[idx],[4,5,6])
    return dict(terminal_training_pairs=int(kept.sum()),source_mask_hits=int((kept&a).sum()),
                target_mask_hits=int((kept&b).sum()),union_hits=int((kept&(a|b)).sum()),
                median_residual_masked_m=float(np.median(d[kept&(a|b)])) if np.any(kept&(a|b)) else None,
                median_residual_other_m=float(np.median(d[kept&~(a|b)])))


def run(out):
    cfg=json.loads((out/'protocol.json').read_text())
    dest=out/'runs'
    dest.mkdir(exist_ok=False)
    inputs=json.loads((BASE/'protocol.json').read_text())['input_sha256']
    for path,expected in inputs.items():
        assert file_hash(ROOT/path)==expected,path
    refs=[out/'protocol.json',BASE/'evaluation.npz',BASE/'pca_candidates.npz',Path(__file__).resolve(),
          ROOT/'scripts/registration_ablation.py',ROOT/'scripts/semantic_icp.py',SEG/'target_semantic.png',SEG/'projection.json',
          *[archive(seed) for seed in SEEDS],*[PILOT/'baseline'/str(seed)/'result.json' for seed in SEEDS]]
    write_json(dest/'inputs.json',{**inputs,**{str(f.relative_to(ROOT)):file_hash(f) for f in refs}})
    train,test,fit_ids,test_ids,_,las,src,tgt=load_data()
    with np.load(BASE/'evaluation.npz') as f:
        np.testing.assert_array_equal(test_ids,f['source_indices'])
        np.testing.assert_array_equal(fit_ids,f['fit_indices'])
        np.testing.assert_array_equal(test,f['source'])
    assert len(test_ids)==48081 and not np.intersect1d(test_ids,fit_ids).size
    pool=voxel(train,.025);coarse=voxel(las,2.)
    fine,normals=fine_cloud(las,.6)
    full=cKDTree(las);suv,tuv=native_uv(src,tgt)
    up=json.loads((SEG/'projection.json').read_text())
    source_fields=mask_fields(pool,src,suv,.0125,128,np.array(up['source']['up']),surface_normals(pool))
    coarse_fields=mask_fields(coarse,tgt,tuv,1.,64,np.array(up['target']['up']),surface_normals(coarse))
    fine_fields=mask_fields(fine,tgt,tuv,.3,64,np.array(up['target']['up']),normals)
    with np.load(BASE/'pca_candidates.npz') as f:pca=f['matrices']
    rows=[];coverage=[];diagnostics=[]
    for seed in SEEDS:
        ids=np.sort(np.random.default_rng(seed).choice(len(pool),10000,replace=False))
        fit=pool[ids]
        source_labels,source_bins=(field[ids] for field in source_fields)
        sm=masks(source_labels,source_bins,seed+1000)
        cm=masks(*coarse_fields,seed+2000)
        fm=masks(*fine_fields,seed+3000)
        for cloud,labels,mask in [('source',source_labels,sm),('las_coarse',coarse_fields[0],cm),('las_fine',fine_fields[0],fm)]:
            coverage.append(summarize_mask(seed,cloud,labels,mask))
        np.savez_compressed(dest/f'indices_{seed}.npz',source_pool_ids=ids,
                            **{f'{side}_{k}':np.flatnonzero(mask[k]) for side,mask in [('source',sm),('coarse',cm),('fine',fm)] for k in ('semantic','placebo')})
        ref=json.loads(archive(seed).read_text())
        diagnostics.append(dict(seed=seed,**coverage_diagnostic(fit,source_labels,fine,fine_fields[0],np.array(ref['matrix']))))
        late=np.array(json.loads((PILOT/'baseline'/str(seed)/'result.json').read_text())['common_start'])
        arms={**cfg['arms'],'late_uniform':['none','none'],'late_placebo':['placebo','placebo'],'late_semantic':['semantic','semantic']}

        def fit_arm(item):
            method,(source_mode,target_mode)=item
            source=fit[~sm[source_mode]]
            target=fine[~fm[target_mode]];normal=normals[~fm[target_mode]]
            if method.startswith('late_'):
                T,trace=plane_gates(source,target,normal,cKDTree(target),late,[2.,1.],np.zeros(len(source),int),np.zeros(len(target),int),'nearest')
                converged=trace[-1]['converged']
                # The coarse transformation is shared by all late arms.
                coarse_T=np.array(ref['candidates'][0]['coarse_matrix'])
            else:
                T,coarse_T,trace=refine(source,coarse[~cm[target_mode]],pca[ref['selected_index']],.75,200,(target,normal))
                converged=trace[-1]['stop_reason']=='tolerance'
            matrix_parts(T)
            d=full.query(apply(test,T),workers=2)[0]
            if method in ('uniform','late_uniform'):
                np.testing.assert_allclose(T,ref['matrix'],rtol=0,atol=1e-7)
                with np.load(archive(seed).parent/'errors.npz') as f:
                    np.testing.assert_allclose(d,f['distance_m'],rtol=0,atol=1e-6)
            save_run(dest,method,seed,T,d,trace)
            np.savetxt(dest/method/str(seed)/'T_coarse_local.txt',coarse_T,fmt='%.17g')
            row=dict(method=method,seed=seed,**measures(d),converged=converged,
                     fit_points=len(source),fine_las_points=len(target),coarse_las_points=len(coarse) if method.startswith('late_') else int((~cm[target_mode]).sum()))
            print(seed,method,row['median_m'],row['p90_m'],converged,flush=True)
            return row
        with ThreadPoolExecutor(max_workers=2) as workers:
            rows.extend(workers.map(fit_arm,arms.items()))
        write_csv(dest/'metrics.csv',rows)
        write_csv(dest/'coverage.csv',coverage)
        write_csv(dest/'baseline_pair_diagnostic.csv',diagnostics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out)

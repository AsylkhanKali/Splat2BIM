"""Characterize LAS support and local surfaces around the frozen 0929 residual tail."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull, cKDTree

from project_data import ROOT, file_hash, write_csv
from registration_ablation import apply, voxel
from run_registration_ablation import load_data
from run_semantic_icp import BASE, SEEDS, archive, write_json
from semantic_icp import transfer_labels
from structural_sampling import SEG, native_uv

OUT = ROOT/'results/unknown_tail_0929'
OLD = ROOT/'results/semantic_exclusion_0929'
EMPTY = 'empty LAS column'
OFFSET = 'coherent offset candidate'
LAYER = 'different sampled height'
UNRESOLVED = 'unresolved local geometry'


def projection(points, pixels):
    design = np.c_[points, np.ones(len(points))]
    mapper = np.linalg.lstsq(design, pixels, rcond=None)[0]
    assert abs(design@mapper-pixels).max() < .6
    return mapper


def pixel(points, mapper):
    return np.asarray(points)@mapper[:3]+mapper[3]


def patch(points):
    if len(points) < 12:
        return None
    center = points.mean(axis=0)
    local = points-center
    eig, axes = np.linalg.eigh(local.T@local/len(points))
    if eig[1] < .18**2 or eig[1] < .12*eig[2] or eig[0] > .035*eig.sum():
        return None
    normal = axes[:,0]
    if np.quantile(abs(local@normal),.9) > .25:
        return None
    if normal[np.argmax(abs(normal))]<0:
        normal = -normal
    return center, normal, axes[:,1:]


def compare_patches(p, distance, a, b):
    source, target = patch(a), patch(b)
    info = dict(source_planar=source is not None, las_planar=target is not None,
                normal_angle_deg=None, gap_to_las_plane_m=None, bracketed=False, compatible=False)
    if source is None or target is None:
        return info
    ac, an, _ = source
    bc, bn, tangent = target
    signed = float((p-bc)@bn)
    angle = float(np.degrees(np.arccos(np.clip(abs(an@bn),0,1))))
    uv = (b-p)@tangent
    uv = uv[np.linalg.norm(uv,axis=1)>1e-8]
    angles = np.sort(np.arctan2(uv[:,1],uv[:,0]))
    bracketed = len(angles)>=3 and np.max(np.diff(angles,append=angles[0]+2*np.pi)) < np.pi
    coherent = np.mean(((a-bc)@bn)*np.sign(signed)>0)>=.85
    supported = (angle<=15 and abs((p-ac)@an)<=.30 and bracketed and
                 .4<=abs(signed)<=3 and abs(signed)>=.8*distance and coherent)
    info.update(normal_angle_deg=angle, gap_to_las_plane_m=abs(signed), bracketed=bool(bracketed),compatible=bool(supported))
    return info


def local_class(horizontal, height_bin, compatible):
    if horizontal>2.:
        return EMPTY
    if compatible:
        return OFFSET
    if height_bin in ('above','below'):
        return LAYER
    return UNRESOLVED


def lookup():
    train,test,fit_ids,eval_ids,_,las,src,tgt = load_data()
    with np.load(BASE/'evaluation.npz') as f:
        np.testing.assert_array_equal(eval_ids,f['source_indices'])
        np.testing.assert_array_equal(test,f['source'])
        np.testing.assert_array_equal(fit_ids,f['fit_indices'])
    assert len(test)==48081 and not np.intersect1d(fit_ids,eval_ids).size
    pool=voxel(train,.025)
    suv,tuv=native_uv(src,tgt)
    return train,test,las,src,tgt,pool,suv,tuv


def choose_cases(rows):
    chosen=[]
    def separated(r):
        return all(np.hypot(r['x']-s['x'],r['y']-s['y'])>=8 for s in chosen)
    for group in (EMPTY,OFFSET,LAYER,UNRESOLVED):
        part=[r for r in rows if r['seed']==17 and r['category']==group]
        if not part:
            continue
        part.sort(key=lambda r:r['distance_m'])
        priorities=[]
        if group==OFFSET:
            priorities.extend(r for r in part if r['paired_review_region'])
        if group==EMPTY:
            priorities.append(part[-1])
            priorities.extend(r for r in part if not r['outside_hull'])
        for fraction in (.5,.9,.15):
            priorities.append(part[round(fraction*(len(part)-1))])
        rng=np.random.default_rng(929)
        priorities.extend(part[i] for i in rng.permutation(len(part)))
        selected=0
        for r in priorities:
            if separated(r):
                chosen.append(r)
                selected+=1
                if selected==4:
                    break
    return chosen


def audit(out):
    if (out/'unknown_points.csv').exists():
        raise FileExistsError('Use a fresh output folder containing the protocol')
    original=json.loads((BASE/'protocol.json').read_text())['input_sha256']
    for name,digest in original.items():
        assert file_hash(ROOT/name)==digest,name
    regions_path=ROOT/'results/structural_sampling_0929/protocol.json'
    refs=[out/'protocol.json',BASE/'evaluation.npz',OLD/'training_tail.csv',regions_path,Path(__file__).resolve(),
          *[archive(s) for s in SEEDS],*[OLD/f'runs/indices_{s}.npz' for s in SEEDS]]
    write_json(out/'inputs.json',{**original,**{str(p.relative_to(ROOT)):file_hash(p) for p in refs}})
    train,test,las,src,tgt,pool,suv,tuv=lookup()
    sproj,tproj=projection(src['points'],suv),projection(tgt['points'],tuv)
    labels,obs=transfer_labels(pool,src,.0125)
    obs_distance=np.linalg.norm(pool-src['points'][obs],axis=1)
    tree=cKDTree(las);xy=cKDTree(las[:,:2])
    hull=Polygon(las[ConvexHull(las[:,:2]).vertices,:2])
    regions=json.loads(regions_path.read_text())['objects']
    old=list(csv.DictReader((OLD/'training_tail.csv').open()))
    rows=[];summary=[];coverage=[]
    for seed in SEEDS:
        with np.load(OLD/f'runs/indices_{seed}.npz') as f:
            ids=f['source_pool_ids']
        np.testing.assert_array_equal(ids,np.sort(np.random.default_rng(seed).choice(len(pool),10000,replace=False)))
        T=np.array(json.loads(archive(seed).read_text())['matrix'])
        moved=apply(pool[ids],T)
        d,near=tree.query(moved,workers=2)
        threshold=float(np.quantile(d,.9))
        tail=d>=threshold
        selected=np.flatnonzero(tail & (labels[ids]==0))
        expected=next(r for r in old if int(r['seed'])==seed and r['group']=='unknown')
        assert len(selected)==int(expected['upper_decile_count'])
        assert int((obs_distance[ids[selected]]>.0125).sum())==int(next(r for r in old if int(r['seed'])==seed and 'no visible observation' in r['group'])['upper_decile_count'])
        source_local=voxel(apply(train,T),.2)
        stree=cKDTree(source_local)
        p=moved[selected];q=las[near[selected]]
        horizontal=xy.query(p[:,:2],workers=2)[0]
        columns=xy.query_ball_point(p[:,:2],2.,workers=2)
        _,ai=stree.query(p,k=64,distance_upper_bound=2.5,workers=2)
        _,bi=tree.query(q,k=64,distance_upper_bound=2.5,workers=2)
        ins=hull.contains_points(p[:,:2],radius=1e-7)
        source_uv=pixel(pool[ids[selected]],sproj)
        las_uv=pixel(q,tproj)
        both={name:Polygon(r['source']).contains_points(source_uv)&Polygon(r['target']).contains_points(las_uv)
              for name,r in regions.items()}
        for j,i in enumerate(selected):
            column=columns[j];dz=None
            relation='too few returns'
            if len(column)>=6:
                lo,hi=np.quantile(las[column,2],[.05,.95])
                dz=float(p[j,2]-np.clip(p[j,2],lo,hi))
                relation='above' if dz>.75 else ('below' if dz<-.75 else 'within height band')
            pa=source_local[ai[j][ai[j]<len(source_local)]]
            pb=las[bi[j][bi[j]<len(las)]]
            info=compare_patches(p[j],d[i],pa,pb)
            cls=local_class(horizontal[j],relation,info['compatible'])
            rows.append(dict(seed=seed,pool_id=int(ids[i]),sample_row=int(i),las_id=int(near[i]),
                label_reason='no visible observation in range' if obs_distance[ids[i]]>.0125 else 'nearby observation unclassified',
                x=float(p[j,0]),y=float(p[j,1]),z=float(p[j,2]),distance_m=float(d[i]),xy_nearest_m=float(horizontal[j]),
                outside_hull=bool(not ins[j]),column_returns=len(column),height_relation=relation,height_beyond_band_m=dz,
                source_patch_n=len(pa),las_patch_n=len(pb),**info,paired_review_region=' '.join(k for k,m in both.items() if m[j]),category=cls))
        current=[r for r in rows if r['seed']==seed]
        summary.append(dict(seed=seed,fit_points=len(ids),tail_threshold_m=threshold,tail_points=int(tail.sum()),unknown=len(selected),
            unknown_tail_unique_pool=len(np.unique(ids[selected])),
            by_category={k:sum(r['category']==k for r in current) for k in (EMPTY,OFFSET,LAYER,UNRESOLVED)},
            empty_beyond_hull=sum(r['category']==EMPTY and r['outside_hull'] for r in current),
            offset_in_review_regions=sum(r['category']==OFFSET and bool(r['paired_review_region']) for r in current),
            height_counts={k:sum(r['height_relation']==k and r['xy_nearest_m']<=2 for r in current) for k in ('above','below','within height band','too few returns')}))
        held=apply(test,T)
        ed=tree.query(held,workers=2)[0]
        with np.load(archive(seed).parent/'errors.npz') as f:
            np.testing.assert_allclose(ed,f['distance_m'],rtol=0,atol=1e-7)
        exy=xy.query(held[:,:2],workers=2)[0]
        for cohort,dist,h in [('unknown fitting tail',d[selected],horizontal),('whole held-out',ed,exy)]:
            for radius in (1,2,4):
                missing=h>radius
                coverage.append(dict(seed=seed,cohort=cohort,radius_m=radius,n=len(dist),empty=int(missing.sum()),
                    empty_fraction=float(missing.mean()),fraction_sum_squared_distance=float(np.sum(dist[missing]**2)/np.sum(dist**2)),
                    full_median_m=float(np.median(dist)),full_rmse_m=float(np.sqrt(np.mean(dist**2))),
                    xy_supported_rmse_m=float(np.sqrt(np.mean(dist[~missing]**2)))))
    write_csv(out/'unknown_points.csv',rows);write_csv(out/'coverage.csv',coverage)
    cases=choose_cases(rows)
    write_json(out/'examples.json',[dict(case=f'C{i:02d}',**r) for i,r in enumerate(cases,1)])
    write_json(out/'summary.json',dict(per_seed=summary,distinct_tail_voxels=len(set(r['pool_id'] for r in rows)),records=len(rows),examples=len(cases)))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    pr=argparse.ArgumentParser(description=__doc__);pr.add_argument('--out',type=Path,default=OUT)
    audit(pr.parse_args().out)

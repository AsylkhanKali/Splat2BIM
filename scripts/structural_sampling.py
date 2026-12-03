"""Review-guided versus spatially and geometrically matched sampling on 0929."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as Polygon
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, matrix_parts, measures, refine, voxel
from report_semantic_icp import bootstrap_medians
from run_registration_ablation import load_data
from run_semantic_icp import BASE, SEEDS, archive, write_json

OUT=ROOT/'results/structural_sampling_0929'
SEG=ROOT/'results/segmentation'


def native_uv(source,target):
    observed=np.any(np.asarray(Image.open(SEG/'target_semantic.png').convert('RGB'))!=245,axis=2)
    y,x=np.nonzero(observed)
    assert len(x)==len(target['points'])
    return source['render_uv'],np.c_[x,y]


def structure_masks(points,source,uv,cfg):
    design=np.c_[source['points'],np.ones(len(uv))]
    projection=np.linalg.lstsq(design,uv,rcond=None)[0]
    assert np.abs(design@projection-uv).max()<.55
    pixels=np.c_[points,np.ones(len(points))]@projection
    dist,obs=cKDTree(source['points']).query(points)
    labels=np.zeros(len(points),int)
    for i,region in enumerate(cfg['objects'].values(),1):
        polygon=Polygon(region['source'])
        inside=polygon.contains_points(pixels) & polygon.contains_points(uv[obs])
        labels[inside & (dist<=cfg['review_transfer_radius_source'])]=i
    return labels,pixels


def strata(points,pixels,up):
    _,idx=cKDTree(points).query(points,k=16)
    local=points[idx]
    local-=local.mean(axis=1,keepdims=True)
    _,vectors=np.linalg.eigh(local.transpose(0,2,1)@local)
    normals=vectors[:,:,0].copy()
    normals[(normals@up)<0]*=-1
    angle=np.degrees(np.arccos(np.clip(normals@up,-1,1)))
    x=np.cross(up,[1.,0.,0.]);x/=np.linalg.norm(x)
    y=np.cross(up,x)
    bearing=np.arctan2(normals@y,normals@x) % (2*np.pi)
    direction=np.where(angle>=35,np.floor(bearing/(np.pi/2)).astype(int)+1,0)
    groups=np.c_[np.floor(pixels/128).astype(int),np.digitize(angle,[15,35,65]),direction]
    _,codes=np.unique(groups,axis=0,return_inverse=True)
    return codes,angle


def samples(labels,bins,seed,cap):
    rng=np.random.default_rng(seed+20929)
    reserved=np.concatenate([rng.choice(ids,size=min(len(ids),cap),replace=False)
                             for i in (1,2,3) if len(ids:=np.flatnonzero(labels==i))])
    which,counts=np.unique(bins[reserved],return_counts=True)
    geom=np.concatenate([rng.choice(np.flatnonzero(bins==g),c,replace=False) for g,c in zip(which,counts)])
    common=rng.choice(np.setdiff1d(np.arange(len(labels)),np.union1d(geom,reserved)),10000-len(reserved),replace=False)
    np.testing.assert_array_equal(np.sort(bins[geom]),np.sort(bins[reserved]))
    sets={'uniform':np.sort(np.random.default_rng(seed).choice(len(labels),10000,replace=False)),
          'geometry_matched':np.sort(np.r_[common,geom]),'reviewed':np.sort(np.r_[common,reserved])}
    assert all(len(np.unique(ids))==10000 for ids in sets.values())
    return sets,dict(reserved=len(reserved),common_background=len(common),reserved_overlap=len(np.intersect1d(geom,reserved)),
                     differing_seats=len(np.setdiff1d(reserved,geom)),matched_strata=len(which))


def review_image(out,cfg):
    fig,axes=plt.subplots(3,2,figsize=(9,7))
    for i,(name,region) in enumerate(cfg['objects'].items()):
        for ax,side in zip(axes[i],('source','target')):
            poly=np.array(region[side]+region[side][:1])
            ax.imshow(Image.open(SEG/f'{side}_rgb.png'))
            ax.plot(*poly.T,color='#ff357d',lw=1.4)
            margin=20 if side=='source' else 12
            ax.set(xlim=(poly[:,0].min()-margin,poly[:,0].max()+margin),ylim=(poly[:,1].max()+margin,poly[:,1].min()-margin))
            ax.set_title(f'{name.replace("_"," ")} · {"3DGS" if side=="source" else "LAS"}',fontsize=9);ax.axis('off')
    fig.tight_layout();fig.savefig(out/'review.jpg',dpi=140,bbox_inches='tight');plt.close(fig)


def run(out):
    cfg=json.loads((out/'protocol.json').read_text());dest=out/'sampling';dest.mkdir(exist_ok=False)
    inputs=json.loads((BASE/'protocol.json').read_text())['input_sha256']
    for path,expected in inputs.items():assert file_hash(ROOT/path)==expected,path
    refs=[out/'protocol.json',BASE/'evaluation.npz',BASE/'pca_candidates.npz',Path(__file__).resolve(),ROOT/'scripts/registration_ablation.py',*[archive(s) for s in SEEDS]]
    write_json(dest/'inputs.json',{**inputs,**{str(f.relative_to(ROOT)):file_hash(f) for f in refs}})
    train,test,fit_ids,test_ids,_,las,src,tgt=load_data()
    with np.load(BASE/'evaluation.npz') as f:
        np.testing.assert_array_equal(test_ids,f['source_indices'])
        np.testing.assert_array_equal(test,f['source'])
        np.testing.assert_array_equal(fit_ids,f['fit_indices'])
    assert len(test)==48081 and not np.intersect1d(fit_ids,test_ids).size
    pool=voxel(train,.025); coarse=voxel(las,2.); fine=fine_cloud(las,.6);full=cKDTree(las)
    suv,tuv=native_uv(src,tgt)
    labels,pixels=structure_masks(pool,src,suv,cfg)
    up=np.array(json.loads((SEG/'projection.json').read_text())['source']['up'])
    bins,angles=strata(pool,pixels,up/np.linalg.norm(up))
    support=[]
    for i,(name,region) in enumerate(cfg['objects'].items(),1):
        sel=labels==i
        support.append(dict(object=name,source_voxels=int(sel.sum()),las_visible_points=int(Polygon(region['target']).contains_points(tuv).sum()),
                            median_tilt_deg=float(np.median(angles[sel])),above35deg=int((angles[sel]>35).sum())))
    assert all(min(s['source_voxels'],s['las_visible_points'])>=10 for s in support),support
    write_csv(dest/'object_support.csv',support)
    review_image(out,cfg)
    with np.load(BASE/'pca_candidates.npz') as f:pca=f['matrices']
    rows=[]
    for seed in SEEDS:
        ref=json.loads(archive(seed).read_text());T0=pca[ref['selected_index']]
        selection,receipt=samples(labels,bins,seed,cfg['quota_cap_each'])
        write_json(dest/f'selection_{seed}.json',receipt)
        np.savez_compressed(dest/f'selection_{seed}.npz',**selection)
        for method,ids in selection.items():
            T,_,trace=refine(pool[ids],coarse,T0,.75,200,fine)
            matrix_parts(T)
            d=full.query(apply(test,T),workers=2)[0]
            if method=='uniform':
                np.testing.assert_allclose(T,ref['matrix'],rtol=0,atol=1e-7)
                with np.load(archive(seed).parent/'errors.npz') as f:np.testing.assert_allclose(d,f['distance_m'],rtol=0,atol=1e-6)
            save_run(dest,method,seed,T,d,trace)
            row=dict(method=method,seed=seed,**measures(d),converged=trace[-1]['stop_reason']=='tolerance',
                     **{name:int((labels[ids]==i).sum()) for i,name in enumerate(cfg['objects'],1)})
            rows.append(row);print(method,seed,row['median_m'],flush=True)
    write_csv(dest/'metrics.csv',rows)
    stats=paired_summary(dest,rows,test,['uniform','geometry_matched'])
    r=stats['reviewed'];r['advance']=all(
        np.all(np.array([x['median_m'] for x in rows if x['method']=='reviewed'])<
               [x['median_m'] for x in rows if x['method']==c]) and
        r['median_m']<=stats[c]['median_m']-.002 and r['interval_mm'][c][1]<0 for c in ['uniform','geometry_matched']
    ) and r['converged']>=stats['uniform']['converged'] and r['p90_m']<=stats['uniform']['p90_m']+.002
    write_json(dest/'summary.json',stats)


def save_run(dest,method,seed,T,distances,trace):
    folder=dest/method/str(seed);folder.mkdir(parents=True)
    np.savetxt(folder/'T_local.txt',T,fmt='%.17g');world=T.copy();world[:3,3]+=ORIGIN
    np.savetxt(folder/'T_global.txt',world,fmt='%.17g')
    np.savez_compressed(folder/'errors.npz',distance_m=distances)
    write_json(folder/'trace.json',trace)


def paired_summary(dest,rows,test,controls):
    _,blocks=np.unique(np.floor(test/1.6).astype(int),axis=0,return_inverse=True)
    n=int(blocks.max()+1);rng=np.random.default_rng(2026)
    draws=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)])
    boots={};stats={}
    for arm in dict.fromkeys(r['method'] for r in rows):
        selected=[r for r in rows if r['method']==arm];reps=[]
        for r in selected:
            with np.load(dest/arm/str(r['seed'])/'errors.npz') as f:reps.append(bootstrap_medians(f['distance_m'],blocks,draws))
        boots[arm]=np.mean(reps,axis=0)
        stats[arm]={k:float(np.mean([r[k] for r in selected])) for k in ('median_m','p90_m','rmse_m','within_1m')}
        stats[arm]['converged']=sum(r['converged'] for r in selected)
    for arm in stats:
        stats[arm]['interval_mm']={c:(1000*np.quantile(boots[arm]-boots[c],[.025,.975])).tolist() for c in controls}
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args().out)

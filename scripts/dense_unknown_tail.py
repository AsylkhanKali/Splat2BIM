"""Check the source-density limitation and measure companion surfaces in the same column."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from audit_unknown_tail import OUT, compare_patches, lookup
from project_data import ROOT, file_hash, write_csv
from registration_ablation import apply, held_tiles, voxel
from report_vegetation_exclusion import read_csv
from run_semantic_icp import SEEDS, archive, write_json


def companion_pairs(p,relation,near_source,distances,laser_ids,source,las):
    if relation not in ('above','below'):
        return 0
    indices=np.asarray(near_source,int)
    q=source[indices]
    paired=las[laser_ids[indices]]
    sign=1 if relation=='below' else -1
    valid=((distances[indices]<=.35) & ((q[:,2]-p[2])*sign>.75) &
           ((paired[:,2]-p[2])*sign>.75) & (np.linalg.norm(paired[:,:2]-p[:2],axis=1)<=2.))
    if len(np.unique(laser_ids[indices[valid]]))<3 or len(np.unique(np.floor(q[valid,:2]/.5),axis=0))<2:
        return 0
    return int(valid.sum())


def dense_audit(out):
    if (out/'dense_checks.csv').exists():raise FileExistsError('Use a fresh audit folder')
    write_json(out/'dense_protocol.json',dict(
        reason='Only two in-footprint tail records had a supported source plane on the original stride-10 training cloud.',
        source='All original positive-opacity finite Gaussian centers inside the same training bounds, excluding all held tiles. Revoxelize at the original 0.2 m for each frozen pose.',
        screen='Same 64 neighbors, radius, plane tests and LAS as the primary screen.',
        companion='For a query above/below the local LAS height band, require >=3 source voxels and 3 distinct closest LAS points on the other layer, spanning >=2 half-metre XY cells. Both members must be inside the 2 m cylinder and >0.75 m away vertically in the same direction. Their 3D separation is at most 0.35 m.',
        positives='Seed 17 only. Use up to eight separated examples per previously reviewed structure, with original distance <=0.35 m. Apply a 1.5 m artificial normal translation to the local source patch and its center; query full LAS again. Report detection rate along with unshifted controls. This is a sensitivity diagnostic on these patches.',
        hashes={str(f.relative_to(ROOT)):file_hash(f) for f in [Path(__file__).resolve(),out/'unknown_points.csv',out/'protocol.json']}))
    train,_,las,_,_,pool,_,_=lookup()
    tree=cKDTree(las)
    v=PlyData.read(ROOT/'assets/0929/0929.ply',mmap='r')['vertex'].data
    xyz=np.c_[v['x'],v['y'],v['z']].astype(float)
    good=np.isfinite(xyz).all(axis=1)&(v['opacity']>0)&np.all((xyz>=train.min(0))&(xyz<=train.max(0)),axis=1)
    xyz=xyz[good];xyz=xyz[~held_tiles(xyz)[1]]
    records=read_csv(out/'unknown_points.csv');results=[];synthetic=[]
    for seed in SEEDS:
        T=np.array(json.loads(archive(seed).read_text())['matrix'])
        dense=voxel(apply(xyz,T),.2);stree=cKDTree(dense);sxy=cKDTree(dense[:,:2])
        selected=[r for r in records if int(r['seed'])==seed and float(r['xy_nearest_m'])<=2]
        p=apply(pool[[int(r['pool_id']) for r in selected]],T)
        q=las[[int(r['las_id']) for r in selected]]
        _,ai=stree.query(p,k=64,distance_upper_bound=2.5,workers=2)
        _,bi=tree.query(q,k=64,distance_upper_bound=2.5,workers=2)
        columns=sxy.query_ball_point(p[:,:2],2.,workers=2)
        # Query only voxels actually examined by the companion check.
        all_ids=np.unique(np.concatenate([np.asarray(c,int) for c in columns]))
        distances=np.full(len(dense),np.inf);laser_ids=np.zeros(len(dense),int)
        distances[all_ids],laser_ids[all_ids]=tree.query(dense[all_ids],workers=2)
        for j,r in enumerate(selected):
            a=dense[ai[j][ai[j]<len(dense)]];b=las[bi[j][bi[j]<len(las)]]
            patch=compare_patches(p[j],float(r['distance_m']),a,b)
            count=companion_pairs(p[j],r['height_relation'],columns[j],distances,laser_ids,dense,las)
            results.append(dict(seed=seed,pool_id=int(r['pool_id']),source_patch_n=len(a),**patch,
                                companion_matches=count,companion_supported=count>=3))
        if seed==17:
            from structural_sampling import structure_masks
            from audit_unknown_tail import patch as fit_patch
            src=dict(np.load(ROOT/'results/segmentation/source_labels.npz'))
            cfg=json.loads((ROOT/'results/structural_sampling_0929/protocol.json').read_text())
            obj,_=structure_masks(pool,src,src['render_uv'],cfg)
            moved=apply(pool,T);dd,nn=tree.query(moved)
            rng=np.random.default_rng(929)
            for oid,name in enumerate(cfg['objects'],1):
                picked=[]
                for i in rng.permutation(np.flatnonzero((obj==oid)&(dd<=.35))):
                    pos=moved[i]
                    if any(np.linalg.norm(pos-last)<3 for last in picked):continue
                    _,aids=stree.query(pos,k=64,distance_upper_bound=2.5)
                    a=dense[aids[aids<len(dense)]]
                    _,bids=tree.query(las[nn[i]],k=64,distance_upper_bound=2.5)
                    b=las[bids[bids<len(las)]]
                    fit=fit_patch(b)
                    if fit is None or fit_patch(a) is None:continue
                    shift=1.5*fit[1]
                    dist,index=tree.query(pos+shift)
                    _,bids=tree.query(las[index],k=64,distance_upper_bound=2.5)
                    match=compare_patches(pos+shift,dist,a+shift,las[bids[bids<len(las)]])
                    synthetic.append(dict(structure=name,pool_id=int(i),injected_m=1.5,
                        unshifted_flag=compare_patches(pos,dd[i],a,b)['compatible'],shifted_flag=match['compatible']))
                    picked.append(pos)
                    if len(picked)==8:break
    write_csv(out/'dense_checks.csv',results)
    write_json(out/'sensitivity.json',dict(dense_source_records=len(xyz),in_footprint=len(results),
               dense_plane_candidates=sum(r['compatible'] for r in results),
               supported_companions=sum(r['companion_supported'] for r in results),synthetic=synthetic))
    print('Dense candidates',sum(r['compatible'] for r in results),'companions',sum(r['companion_supported'] for r in results),
          'injected',sum(r['shifted_flag'] for r in synthetic),'/',len(synthetic),flush=True)


if __name__=='__main__':
    pr=argparse.ArgumentParser(description=__doc__);pr.add_argument('--out',type=Path,default=OUT)
    dense_audit(pr.parse_args().out)

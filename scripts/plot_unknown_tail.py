"""Review measured LAS returns, projected imagery and vertical slices at tail voxels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree, ConvexHull

from audit_unknown_tail import OUT, lookup, pixel, projection
from camera_localization import read_model, local_pose, project
from project_data import ROOT, write_csv
from registration_ablation import apply, voxel
from report_vegetation_exclusion import read_csv
from run_semantic_icp import archive, write_json
from structural_sampling import SEG

MAGENTA='#c42670'
BLUE='#006b92'


def marker(ax,x,y,color):
    ax.scatter([x],[y],marker='+',s=85,color='white',linewidths=3,zorder=5)
    ax.scatter([x],[y],marker='+',s=65,color=color,linewidths=1.6,zorder=6)


def crop(ax,image,uv,radius):
    u,v=uv
    lims=(u-radius,v-radius,u+radius,v+radius)
    ax.set_facecolor('#e4e7ea')
    box=(max(0,int(lims[0])),max(0,int(lims[1])),min(image.width,int(lims[2])+1),min(image.height,int(lims[3])+1))
    if box[0]<box[2] and box[1]<box[3]:
        ax.imshow(image.crop(box),extent=(box[0]-.5,box[2]-.5,box[3]-.5,box[1]-.5),interpolation='nearest')
    ax.set(xlim=(lims[0],lims[2]),ylim=(lims[3],lims[1]),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
    marker(ax,u,v,MAGENTA)


def photo_context(p,q,poses,folder,ax):
    best=None
    for rec,camera,R,t in poses:
        cam=-R.T@t;direction=cam-p
        distance=np.linalg.norm(direction)
        if distance<1 or direction[2]<=0:continue
        pts=np.vstack([p,q]);z=(pts@R.T+t)[:,2]
        if z[0]<=1:continue
        uv,_=project(pts,R,t,camera['K'],camera['distortion'])
        w,h=camera['width'],camera['height']
        if not (180<uv[0,0]<w-180 and 180<uv[0,1]<h-180):continue
        elev=np.rad2deg(np.arcsin(np.clip(direction[2]/distance,-1,1)))
        score=np.linalg.norm((uv[0]-[w/2,h/2])/[w/2,h/2])+abs(elev-55)/90+distance*.002
        if best is None or score<best[0]:best=(score,rec['name'],uv,z)
    if best is None:
        ax.text(.5,.5,'No framed photo',ha='center',transform=ax.transAxes);ax.axis('off')
        return ''
    _,name,uv,z=best
    with Image.open(folder/name) as image:crop(ax,image,uv[0],180)
    if z[1]>0 and np.max(abs(uv[1]-uv[0]))<176:marker(ax,*uv[1],BLUE)
    return name


def draw(out):
    examples=json.loads((out/'examples.json').read_text())
    primary=read_csv(out/'unknown_points.csv')
    extra=read_csv(out/'dense_checks.csv')
    joined={(int(r['seed']),int(r['pool_id'])):r for r in extra}
    by_id={(int(r['seed']),int(r['pool_id'])):r for r in primary}
    picked={r['pool_id'] for r in examples}
    for criterion in ('dense candidate','reviewed object'):
        options=[r for r in extra if int(r['seed'])==17 and
                 (r['compatible']=='True' if criterion=='dense candidate' else by_id[17,int(r['pool_id'])]['paired_review_region'])]
        # Favor structure identities and different source voxels for supplementary cases.
        options.sort(key=lambda r:(not bool(by_id[17,int(r['pool_id'])]['paired_review_region']),int(r['pool_id'])))
        seen=[]
        for opt in options:
            i=int(opt['pool_id']);r=by_id[17,i]
            if i in picked or any(np.hypot(float(r['x'])-x,float(r['y'])-y)<8 for x,y in seen):continue
            seen.append((float(r['x']),float(r['y'])));picked.add(i)
            examples.append(dict(**r,case=f'C{len(examples)+1:02d}'))
            if len(seen)==2:break
    train,_,las,src,tgt,pool,suv,tuv=lookup()
    T=np.array(json.loads(archive(17).read_text())['matrix']);moved=apply(train,T)
    stree=cKDTree(moved[:,:2]);ttree=cKDTree(las[:,:2])
    suvk=cKDTree(suv);tuvk=cKDTree(tuv)
    smap,tmap=projection(src['points'],suv),projection(tgt['points'],tuv)
    up=json.loads((SEG/'projection.json').read_text())
    gs_image=Image.open(SEG/'source_rgb.png').convert('RGB');las_image=Image.open(SEG/'target_rgb.png').convert('RGB')
    path=ROOT/'assets/0929';cams,images=read_model(path/'colmap')
    alignment=json.loads((ROOT/'results/0929_baseline/alignment.json').read_text())
    sparse_to_local=T@np.linalg.inv(np.array(alignment['ply_to_sparse']))
    available={p.name for p in (path/'photos').glob('*')}
    poses=[(rec,cams[rec['camera_id']],*local_pose(rec,sparse_to_local)) for rec in images if rec['name'] in available]
    gallery=out/'cases';gallery.mkdir(exist_ok=True);rows=[]
    for r in examples:
        case=r['case'];i=int(r['pool_id']);original=pool[i];p=apply(original,T);q=las[int(r['las_id'])]
        su,tu=pixel(original,smap),pixel(p,tmap)
        sdist,si=suvk.query(su);tdist,ti=tuvk.query(tu)
        scale=np.cbrt(np.linalg.det(T[:3,:3]))
        sdepth=float((src['points'][si]-original)@up['source']['up']*scale) if sdist<=3 else None
        tdepth=float((tgt['points'][ti]-p)@up['target']['up']) if tdist<=2 else None
        fig,axs=plt.subplots(1,4,figsize=(12,3.45),gridspec_kw={'width_ratios':[1,1,1,1.45]})
        crop(axs[0],gs_image,su,60);crop(axs[1],las_image,tu,30)
        axs[0].set_title('3DGS overhead RGB',fontsize=9);axs[1].set_title('LAS RGB at query location',fontsize=9)
        photo=photo_context(p,q,poses,path/'photos',axs[2]);axs[2].set_title('Photo ray to 3DGS center',fontsize=9)
        axis=q[:2]-p[:2];distance=np.linalg.norm(axis)
        axis=axis/distance if distance>1e-6 else np.array([1.,0.])
        perp=np.array([-axis[1],axis[0]])
        margin=8.;mid=p[:2]+axis*distance/2;radius=distance/2+margin+3
        ax=axs[3]
        for cloud,tree,color,label in ((las,ttree,BLUE,'LAS'),(moved,stree,'#d88e35','3DGS fitting centers')):
            subset=cloud[tree.query_ball_point(mid,radius)]
            rel=subset[:,:2]-p[:2];u=rel@axis
            valid=(abs(rel@perp)<=2)&(u>=-margin)&(u<=distance+margin)
            ax.scatter(u[valid],subset[valid,2],s=3,alpha=.45,lw=0,c=color,label=label)
        marker(ax,0,p[2],MAGENTA);marker(ax,distance,q[2],BLUE)
        ax.plot([0,distance],[p[2],q[2]],'--',c='#65455a',lw=.9)
        ax.set(xlim=(-margin,distance+margin),xlabel='Along slice (m)',ylabel='Local height (m)')
        ax.set_title('Vertical slice · ±2 m corridor',fontsize=9);ax.tick_params(labelsize=7);ax.grid(alpha=.15)
        ax.legend(fontsize=6,loc='best')
        info=joined.get((17,i),{})
        fig.suptitle(f'{case}   ·   GS to nearest LAS {float(r["distance_m"]):.2f} m   ·   nearest LAS in XY {float(r["xy_nearest_m"]):.2f} m',fontsize=12)
        fig.tight_layout();fig.savefig(gallery/f'{case}.jpg',dpi=120);plt.close(fig)
        rows.append(dict(case=case,pool_id=i,category=r['category'],distance_m=float(r['distance_m']),xy_nearest_m=float(r['xy_nearest_m']),
                         height_relation=r['height_relation'],review_region=r['paired_review_region'],
                         source_visible_center_above_query_m=sdepth,las_visible_center_above_query_m=tdepth,photo=photo,
                         dense_offset_candidate=info.get('compatible','False'),companion_matches=info.get('companion_matches',0)))
    write_csv(out/'case_evidence.csv',rows)
    fig,ax=plt.subplots(figsize=(9,6))
    a=las[ConvexHull(las[:,:2]).vertices];ax.fill(a[:,0],a[:,1],facecolor='#edf2f4',edgecolor='#748997',label='LAS convex hull')
    ax.scatter(*las[::100,:2].T,s=.5,c='#a6baca',alpha=.5,lw=0)
    from audit_unknown_tail import EMPTY,LAYER,OFFSET,UNRESOLVED
    for category,color in [(EMPTY,'#c52b67'),(LAYER,'#d18a18'),(OFFSET,'#247546'),(UNRESOLVED,'#354b80')]:
        group=[r for r in primary if int(r['seed'])==17 and r['category']==category]
        if group:ax.scatter([float(r['x']) for r in group],[float(r['y']) for r in group],s=6,c=color,label=f'{category} ({len(group)})',lw=0)
    ax.set(aspect='equal',xlabel='Local easting (m)',ylabel='Local northing (m)',title='Unknown upper-decile fitting voxels · seed 17')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'coverage_map.png',dpi=125);plt.close(fig)
    print('Case figures:',len(rows))


if __name__=='__main__':
    pr=argparse.ArgumentParser(description=__doc__);pr.add_argument('--out',type=Path,default=OUT)
    draw(pr.parse_args().out)

"""Verify the exclusion experiment and estimate paired median and P90 intervals."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, measures, voxel
from run_registration_ablation import load_data
from run_semantic_icp import BASE, SEEDS, archive, write_json
from structural_sampling import SEG, native_uv
from vegetation_exclusion import OUT, mask_fields, masks, surface_normals


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def linear_block_quantiles(values,blocks,draws,quantiles=(.5,.9)):
    """Exact linear quantiles of the point population after re-sampling blocks."""
    order=np.argsort(values,kind='stable')
    sorted_values=values[order];groups=blocks[order]
    result=np.empty((len(draws),len(quantiles)))
    q=np.asarray(quantiles)
    for i,counts in enumerate(draws):
        cumulative=np.cumsum(counts[groups])
        rank=(cumulative[-1]-1)*q
        low=np.floor(rank).astype(int);high=np.ceil(rank).astype(int)
        a=sorted_values[np.searchsorted(cumulative,low+1)]
        b=sorted_values[np.searchsorted(cumulative,high+1)]
        result[i]=a+(rank-low)*(b-a)
    return result


def decision(arm,controls,stats,rows,quantity):
    other='median_m' if quantity=='p90_m' else 'p90_m'
    candidate=stats[arm]
    vector=lambda name:np.array([float(r[quantity]) for r in rows if r['method']==name])
    checks={}
    for c in controls:
        checks[c]=dict(mean_gain_2mm=bool(candidate[quantity]<=stats[c][quantity]-.002),
                       every_seed_lower=bool((vector(arm)<vector(c)).all()),
                       interval_below_zero=bool(candidate['paired_ci_mm'][c][quantity][1]<0))
    return dict(controls=checks,other_metric_guard=candidate[other]<=stats[controls[0]][other]+.002,
                convergence_guard=candidate['converged']>=stats[controls[0]]['converged'])


def gate_passed(checks):
    return all(all(v.values()) for v in checks['controls'].values()) and checks['other_metric_guard'] and checks['convergence_guard']


def draw_masks(out,src,tgt,fit,fine,sm,fm):
    suv,tuv=native_uv(src,tgt)
    fig,axs=plt.subplots(2,1,figsize=(10,7.2))
    for ax,side,uv,data,points,mask in [(axs[0],'source',suv,src,fit,sm),(axs[1],'target',tuv,tgt,fine,fm)]:
        ax.imshow(Image.open(SEG/f'{side}_rgb.png'))
        obs=cKDTree(data['points']).query(points[mask])[1]
        xy=uv[obs]
        ax.scatter(*xy.T,s=4 if side=='source' else 1.2,lw=0,c='#ff1d69',alpha=.8 if side=='source' else .45)
        w=2048 if side=='source' else 1024
        ax.set(xlim=(0,w),ylim=((1700 if side=='source' else 820),(420 if side=='source' else 180)),
               title=f'{"3DGS fitting sample, seed 17" if side=="source" else "Fine LAS target"} · {mask.sum():,} excluded voxels')
        ax.axis('off')
    fig.tight_layout();fig.savefig(out/'mask_locations.jpg',dpi=150,bbox_inches='tight');plt.close(fig)


def table(headers,rows):
    header=''.join(f'<th>{h}</th>' for h in headers)
    body=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><tr>{header}</tr>{body}</table></div>'


def report(out):
    dest=out/'runs'
    for filename,digest in json.loads((dest/'inputs.json').read_text()).items():
        assert file_hash(ROOT/filename)==digest,filename
    cfg=json.loads((out/'protocol.json').read_text())
    train,test,fit_ids,ids,_,las,src,tgt=load_data()
    with np.load(BASE/'evaluation.npz') as frozen:
        np.testing.assert_array_equal(ids,frozen['source_indices'])
        np.testing.assert_array_equal(test,frozen['source'])
        np.testing.assert_array_equal(fit_ids,frozen['fit_indices'])
    assert len(test)==48081 and not np.intersect1d(ids,fit_ids).size
    pool=voxel(train,.025);coarse=voxel(las,2.);fine,normal=fine_cloud(las,.6)
    suv,tuv=native_uv(src,tgt)
    up=json.loads((SEG/'projection.json').read_text())
    sf=mask_fields(pool,src,suv,.0125,128,np.array(up['source']['up']),surface_normals(pool))
    cf=mask_fields(coarse,tgt,tuv,1.,64,np.array(up['target']['up']),surface_normals(coarse))
    ff=mask_fields(fine,tgt,tuv,.3,64,np.array(up['target']['up']),normal)
    rows=read_csv(dest/'metrics.csv')
    methods=list(cfg['arms'])+['late_uniform','late_placebo','late_semantic']
    assert len(rows)==len(methods)*len(SEEDS)
    assert {(r['method'],int(r['seed'])) for r in rows}=={(m,s) for m in methods for s in SEEDS}
    full=cKDTree(las)
    distance_to_visible=cKDTree(src['points']).query(pool)[0]
    _,blocks=np.unique(np.floor(test/1.6).astype(int),axis=0,return_inverse=True)
    n=int(blocks.max()+1);rng=np.random.default_rng(2026)
    draws=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)])
    tail=[];boot={m:[] for m in methods}
    for seed in SEEDS:
        ref=json.loads(archive(seed).read_text())
        with np.load(dest/f'indices_{seed}.npz') as stored:
            source_ids=stored['source_pool_ids']
            expected=np.sort(np.random.default_rng(seed).choice(len(pool),10000,replace=False))
            np.testing.assert_array_equal(source_ids,expected)
            for side,fields,salt in [('source',[v[source_ids] for v in sf],1000),('coarse',cf,2000),('fine',ff,3000)]:
                regenerated=masks(*fields,seed+salt)
                for name in ('semantic','placebo'):
                    np.testing.assert_array_equal(np.flatnonzero(regenerated[name]),stored[f'{side}_{name}'])
            if seed==17:draw_masks(out,src,tgt,pool[source_ids],fine,np.isin(np.arange(10000),stored['source_semantic']),
                                   np.isin(np.arange(len(fine)),stored['fine_semantic']))
        labels=sf[0][source_ids]
        training_dist=full.query(apply(pool[source_ids],np.array(ref['matrix'])),workers=2)[0]
        high=training_dist>=np.quantile(training_dist,.9)
        in_reach=distance_to_visible[source_ids]<=.0125
        groups=[('masked vegetation',labels==4),('other known',(labels!=0)&(labels!=4)),('unknown',labels==0),
                ('unknown / no visible observation within transfer radius',(labels==0)&~in_reach),
                ('unknown / nearby observation unclassified',(labels==0)&in_reach)]
        for name,mask in groups:
            if mask.any():
                tail.append(dict(seed=seed,group=name,count=int(mask.sum()),upper_decile_count=int((mask&high).sum()),
                                 upper_decile_share=float((mask&high).sum()/high.sum()),median_m=float(np.median(training_dist[mask]))))
        cache={}
        for r in [x for x in rows if int(x['seed'])==seed]:
            method=r['method'];folder=dest/method/str(seed)
            T=np.loadtxt(folder/'T_local.txt')
            world=T.copy();world[:3,3]+=ORIGIN
            np.testing.assert_allclose(np.loadtxt(folder/'T_global.txt'),world,rtol=0,atol=1e-9)
            d=full.query(apply(test,T),workers=2)[0]
            with np.load(folder/'errors.npz') as old:np.testing.assert_allclose(d,old['distance_m'],rtol=0,atol=1e-9)
            for k,v in measures(d).items():np.testing.assert_allclose(v,float(r[k]),rtol=0,atol=1e-9)
            trace=json.loads((folder/'trace.json').read_text())
            late=method.startswith('late_')
            assert len(trace)==(2 if late else 9) and all(1<=t['iterations']<=200 for t in trace)
            assert (trace[-1]['converged'] if late else trace[-1]['stop_reason']=='tolerance')==(r['converged']=='True')
            if method in ('uniform','late_uniform'):np.testing.assert_allclose(T,ref['matrix'],rtol=0,atol=1e-7)
            key=T.tobytes()
            if key not in cache:cache[key]=linear_block_quantiles(d,blocks,draws)
            boot[method].append(cache[key])
    write_csv(out/'training_tail.csv',tail)
    stats={}
    for method in methods:
        group=[r for r in rows if r['method']==method]
        stats[method]={k:float(np.mean([float(r[k]) for r in group])) for k in ('median_m','p90_m','rmse_m','within_1m')}
        stats[method]['converged']=sum(r['converged']=='True' for r in group)
    checks={}
    for method in ('source_semantic','las_semantic','both_semantic','late_semantic'):
        controls=['late_uniform' if method.startswith('late_') else 'uniform',method.replace('semantic','placebo')]
        current=stats[method];current['paired_ci_mm']={}
        for c in controls:
            diffs=1000*(np.mean(boot[method],axis=0)-np.mean(boot[c],axis=0))
            ci=np.quantile(diffs,[.025,.975],axis=0)
            current['paired_ci_mm'][c]={q:ci[:,i].tolist() for i,q in enumerate(('median_m','p90_m'))}
        criteria={q:decision(method,controls,stats,rows,q) for q in ('median_m','p90_m')}
        checks[method]={q:dict(advance=gate_passed(v),checks=v) for q,v in criteria.items()}
    write_json(out/'summary.json',dict(methods=stats,decisions=checks,paired_blocks=n,heldout=len(test)))
    write_json(out/'verification.json',dict(verified_runs=len(rows),heldout_records=len(test),fit_overlap=0,
               semantic_and_matched_masks_rebuilt=True,full_las_distances_recomputed=True,
               archived_geometry_reproduced_for_all_seeds=True,local_global_transforms_checked=True))
    render_html(out,rows,stats,checks,tail)


def render_html(out,rows,stats,checks,tail):
    dest=out/'runs';base=stats['uniform']
    names={'uniform':'Ordinary ICP','source_placebo':'3DGS · matched removal','source_semantic':'3DGS · vegetation',
           'las_placebo':'LAS · matched removal','las_semantic':'LAS · vegetation',
           'both_placebo':'Both · matched removal','both_semantic':'Both · vegetation',
           'late_uniform':'Late · ordinary ICP','late_placebo':'Late · matched removal','late_semantic':'Late · vegetation'}
    metric_table=table(['Fitting mask','Median cm','P90 cm','P90 Δ vs baseline mm','RMSE m','Converged'],[
        (names[m],f'{v["median_m"]*100:.4f}',f'{v["p90_m"]*100:.4f}',f'{1000*(v["p90_m"]-base["p90_m"]):+.3f}',
         f'{v["rmse_m"]:.3f}',f'{v["converged"]}/3') for m,v in stats.items()])
    coverage=read_csv(dest/'coverage.csv')
    ct=table(['Seed','Fitting cloud','All voxels','Known class','Vegetation removed','Same removals in control','Different removals per mask'],
             [(r['seed'],r['cloud'],r['total'],r['known'],r['removed'],r['overlap'],r['semantic_only']) for r in coverage])
    lines=[]
    for m in ('both_semantic','late_semantic'):
        for c,interval in stats[m]['paired_ci_mm'].items():
            d=1000*(stats[m]['p90_m']-stats[c]['p90_m'])
            low,high=interval['p90_m']
            lines.append((names[m],names[c],f'{d:+.3f}',f'[{low:+.3f}, {high:+.3f}]'))
    it=table(['Vegetation arm','Comparison arm','P90 Δ mm','Paired 95% interval mm'],lines)
    primary=checks['both_semantic']['p90_m']['advance']
    late=checks['late_semantic']['p90_m']['advance']
    outcome=f'Full-pipeline P90 decision: {"passed" if primary else "criterion missed"}. Late-refinement P90 decision: {"passed" if late else "criterion missed"}.'
    baseline_gain=1000*(base['p90_m']-stats['both_semantic']['p90_m'])
    control_gain=1000*(stats['both_placebo']['p90_m']-stats['both_semantic']['p90_m'])
    tail_veg=[r for r in tail if r['group']=='masked vegetation']
    tail_unknown=[r for r in tail if r['group']=='unknown']
    absent=sum(r['upper_decile_share'] for r in tail if r['group']=='unknown / no visible observation within transfer radius')/len(SEEDS)
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>0929 · Does excluding vegetation improve registration?</title>
<style>body{{max-width:980px;margin:3rem auto;padding:0 1rem;color:#192f38;font:16px/1.53 system-ui}}h1,h2{{line-height:1.2}}.scroll,details{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:.43rem;text-align:right;border-bottom:1px solid #d2dadb}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf3f4}}a{{color:#075681}}img{{max-width:100%;height:auto}}</style>
<h1>Does excluding vegetation improve registration on 0929?</h1><p><b>{outcome}</b> The bilateral vegetation mask changed mean P90 by {-baseline_gain:+.3f} mm versus ordinary ICP and {-control_gain:+.3f} mm versus matched removal. All arms were scored on the same 48,081 held-out Gaussian centers and the full LAS reference.</p>
<h2>What the masks removed</h2><p>The frozen 0.6-confidence mask selected vegetation. Water and movable classes had zero eligible voxels on both sides. Unknown points remained in the fit. The controls removed equal counts from known surface points in each spatial cell and inclination bin. Overlap measures how often both masks removed the very same voxel.</p>
<img src="mask_locations.jpg" alt="Vegetation exclusions overlaid in pink on the source and LAS RGB projections">{ct}
<h2>Held-out agreement with LAS</h2><p>Numbers average per-run metrics over seeds 17, 29 and 43. Negative changes mean smaller distances. Full runs share one PCA start per seed and all nine geometric ICP gates. Late runs share the original pose at entry to the final 2 m and 1 m gates. Every gate allows up to 200 iterations.</p>{metric_table}{it}
<p>The primary test required a 2 mm P90 improvement over both ordinary ICP and matched removal, improvement at every seed, paired upper interval bounds below zero, a 2 mm median guard and at least the baseline convergence count. The earlier median criterion is evaluated separately in the <a href="summary.json">decision record</a>. Bootstrap draws resample 53 spatial blocks within a single previously explored capture.</p>
<h2>Where the large training residuals occur</h2><p>In the unmasked geometric baseline, vegetation predictions accounted for {100*np.mean([r['upper_decile_share'] for r in tail_veg]):.1f}% of the worst tenth of training distances, averaged over seeds. Unknown labels accounted for {100*np.mean([r['upper_decile_share'] for r in tail_unknown]):.1f}%. For {100*absent:.1f}% of the worst tenth, the nearest visible source observation was outside the label-transfer radius. These diagnostics use the fitting samples. A residual can reflect geometry, reference coverage or pose as well as a changing surface.</p>
<p><a href="training_tail.csv">Training residuals by class</a> · <a href="runs/baseline_pair_diagnostic.csv">Mask hits among retained pairs</a> · <a href="runs/metrics.csv">Per-seed metrics</a> · <a href="runs/coverage.csv">All mask counts</a> · <a href="protocol.json">Frozen protocol</a> · <a href="verification.json">Verification</a></p>
<details><summary>Local and global transformations</summary><ul>'''
    for m in names:
        links=' · '.join(f'{s} <a href="runs/{m}/{s}/T_local.txt">local</a> / <a href="runs/{m}/{s}/T_global.txt">global</a>' for s in SEEDS)
        html+=f'<li>{names[m]} · {links}</li>'
    html+='''</ul></details><details><summary>Reproduce locally</summary><pre>mkdir results/exclusion_repeat
cp results/semantic_exclusion_0929/protocol.json results/exclusion_repeat/
python scripts/vegetation_exclusion.py --out results/exclusion_repeat
python scripts/report_vegetation_exclusion.py --out results/exclusion_repeat</pre></details></html>'''
    (out/'inspection.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    report(p.parse_args().out)

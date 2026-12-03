"""Verify and report the published-method experiment without choosing test poses."""
import argparse
import html
import json
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

from accuracy_hypotheses import write_json
from project_data import ROOT, ORIGIN, file_hash, write_csv
from published_registration_methods import OUT, SEEDS, methods
from registration_ablation import apply, matrix_parts, measures
from verify_accuracy_hypotheses import resampled_medians


def build(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    completed=json.loads((out/'completed.json').read_text())
    protocol=json.loads((out/'protocol.json').read_text())
    records=json.loads((out/'results.json').read_text())
    assert completed['records']==len(methods())*2*len(SEEDS)==len(records)
    for name,digest in protocol['input_sha256'].items():
        assert file_hash(ROOT/name)==digest,name
    for name,digest in protocol['external_sha256'].items():
        assert file_hash(Path(name))==digest,name
    frozen=np.load(ROOT/'results/ablation/evaluation.npz')
    test=frozen['source']
    assert len(test)==48081 and not np.intersect1d(frozen['source_indices'],frozen['fit_indices']).size
    las=laspy.read(ROOT/'assets/0929/0929.las')
    full=cKDTree(np.c_[las.x,las.y,las.z]-ORIGIN)
    baseline={}
    for seed in SEEDS:
        folder=ROOT/f'results/ablation/iteration_budget_200/{seed}'
        baseline[seed]=np.load(folder/'errors.npz')['distance_m']
        expected=full.query(apply(test,np.loadtxt(folder/'T_final_local.txt')),workers=2)[0]
        np.testing.assert_allclose(baseline[seed],expected,rtol=0,atol=1e-8)
    distances={};rows=[];verified=0
    for r in records:
        if r['status']!='evaluated':
            continue
        folder=out/r['start']/r['id']/str(r['seed'])
        reference=ROOT/f"results/ablation/iteration_budget_200/{r['seed']}"
        suffix='final' if r['start']=='final' else 'point_to_point_icp'
        inherited=np.loadtxt(reference/f'T_{suffix}_local.txt')
        for stage in ['direct','polished']:
            T=np.loadtxt(folder/f'T_{stage}_local.txt');matrix_parts(T)
            if stage=='direct':
                np.testing.assert_allclose(np.linalg.det(T[:3,:3]),np.linalg.det(inherited[:3,:3]),rtol=1e-6)
            world=T.copy();world[:3,3]+=ORIGIN
            np.testing.assert_allclose(np.loadtxt(folder/f'T_{stage}_global.txt'),world,rtol=0,atol=1e-8)
            d=full.query(apply(test,T),workers=2)[0]
            saved=np.load(folder/f'{stage}_errors.npz')['distance_m']
            np.testing.assert_allclose(saved,d,rtol=0,atol=1e-8)
            metrics=measures(d)
            for name,value in metrics.items():
                np.testing.assert_allclose(value,r['metrics'][stage][name],rtol=0,atol=1e-9)
            distances[r['start'],r['id'],r['seed'],stage]=d
            verified+=1
    for start in ['final','coarse']:
        for cfg in methods():
            arm=[r for r in records if r['start']==start and r['id']==cfg['id'] and r['status']=='evaluated']
            if len(arm)!=3:
                continue
            for stage in ['direct','polished']:
                delta=np.array([np.median(distances[start,cfg['id'],s,stage])-np.median(baseline[s]) for s in SEEDS])
                p90=np.array([np.quantile(distances[start,cfg['id'],s,stage],.9)-np.quantile(baseline[s],.9) for s in SEEDS])
                row=dict(start=start,id=cfg['id'],method=cfg['label'],stage=stage,
                    median_cm=float(np.mean([np.median(distances[start,cfg['id'],s,stage]) for s in SEEDS])*100),
                    p90_cm=float(np.mean([np.quantile(distances[start,cfg['id'],s,stage],.9) for s in SEEDS])*100),
                    delta_median_mm=float(delta.mean()*1000),delta_p90_mm=float(p90.mean()*1000),
                    improved_seeds=int((delta<0).sum()),all_below_20cm=bool(all(np.median(distances[start,cfg['id'],s,stage])<.2 for s in SEEDS)),
                    material_screen_pass=bool(delta.mean()<=-.002 and delta.max()<0 and p90.mean()<=.002),
                    mean_method_seconds=float(np.mean([r['method_seconds'] for r in arm])),
                    mean_polish_seconds=float(np.mean([r['polish_seconds'] for r in arm])))
                rows.append(row)
    write_csv(out/'summary.csv',rows);write_json(out/'summary.json',rows)
    # Exploratory spatial interval for the largest observed gain; selected
    # after the screen, so this is explicitly not a confirmatory confidence claim.
    candidates=[r for r in rows if r['id'] not in ['production_control','plane_control']]
    best=min(candidates,key=lambda r:r['median_cm'])
    _,groups=np.unique(np.floor(test/1.6).astype(int),axis=0,return_inverse=True)
    count=int(groups.max())+1;rng=np.random.default_rng(2026)
    draws=np.array([np.bincount(rng.integers(count,size=count),minlength=count) for _ in range(500)])
    base_b=np.mean([resampled_medians(baseline[s],groups,draws) for s in SEEDS],axis=0)
    chosen_b=np.mean([resampled_medians(distances[best['start'],best['id'],s,best['stage']],groups,draws) for s in SEEDS],axis=0)
    interval=(np.quantile(chosen_b-base_b,[.025,.975])*1000).tolist()
    write_json(out/'uncertainty.json',dict(selected=best,paired_spatial_interval_mm=interval,
        occupied_blocks=count,replicates=500,block_width_native=1.6,
        caveat='Exploratory, selected after comparing many arms; not adjusted for multiple comparisons or independent-site uncertainty.'))
    checks=dict(verified_poses=verified,evaluation_centers=len(test),original_LAS_returns=len(las.points),
        all_distances_recomputed=True,all_metrics_recomputed=True,input_and_external_hashes_unchanged=True,
        global_matrices_checked=True,inherited_scale_checked_for_direct_methods=True,
        failed_runs=[dict(start=r['start'],id=r['id'],seed=r['seed'],reason=r['reason']) for r in records if r['status']=='failed'])
    write_json(out/'verification.json',checks)
    # Two distinct charts: absolute errors of the published methods, then the
    # changes after common polishing. No hidden axis breaks or omitted failures.
    base_m=float(np.mean([np.median(x) for x in baseline.values()])*100)
    base_p=float(np.mean([np.quantile(x,.9) for x in baseline.values()])*100)
    scale_changes=[]
    for seed in SEEDS:
        folder=ROOT/f'results/ablation/iteration_budget_200/{seed}'
        coarse_scale=np.cbrt(np.linalg.det(np.loadtxt(folder/'T_point_to_point_icp_local.txt')[:3,:3]))
        final_scale=np.cbrt(np.linalg.det(np.loadtxt(folder/'T_final_local.txt')[:3,:3]))
        scale_changes.append(100*(final_scale/coarse_scale-1))
    ids=[c['id'] for c in methods() if c['id']!='production_control']
    labels=[c['label'] for c in methods() if c['id']!='production_control']
    fig,axes=plt.subplots(1,2,figsize=(12,6.3),sharey=True)
    y=np.arange(len(ids));lookup={(r['start'],r['id'],r['stage']):r for r in rows}
    for ax,start,title in zip(axes,['final','coarse'],['Starting at the final 22 cm pose','Starting before point-to-plane ICP']):
        values=[lookup.get((start,i,'direct'),{}).get('median_cm',np.nan) for i in ids]
        ax.barh(y,values,color='#147c87')
        ax.axvline(base_m,color='#bc653d',lw=1.5,ls='--',label=f'Archived baseline {base_m:.2f} cm')
        ax.set_title(title,fontsize=11);ax.set_xlabel('Median distance to LAS (cm) · lower is better')
        ax.set_xlim(left=0);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    axes[0].set_yticks(y,labels,fontsize=9);axes[0].invert_yaxis()
    fig.suptitle('Published methods · direct outputs before common polishing',fontsize=14)
    fig.tight_layout();fig.savefig(out/'direct_methods.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,6.3),sharey=True)
    for ax,start,title in zip(axes,['final','coarse'],['Final-pose initialization','Earlier initialization']):
        values=[lookup.get((start,i,'polished'),{}).get('delta_median_mm',np.nan) for i in ids]
        ax.barh(y,values,color=['#147c87' if v<=0 else '#bc653d' for v in values])
        ax.axvline(0,color='#444444',lw=1)
        ax.axvline(-2,color='#147c87',lw=1,ls='--',label='2 mm improvement screen')
        ax.set_xlim(-2.15,2.15)
        for position,value in zip(y,values):
            if np.isfinite(value):
                ax.annotate(f'{value:+.3f} mm',(0,position),xytext=(8,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Change versus archived median (mm) · left is better')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.legend(fontsize=7,loc='upper right')
    axes[0].set_yticks(y,labels,fontsize=9);axes[0].invert_yaxis()
    fig.suptitle('After identical Sim(3) polishing, changes are almost zero',fontsize=14)
    fig.tight_layout();fig.savefig(out/'polished_methods.png',dpi=180);plt.close(fig)
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in
        [r['start'],r['method'],r['stage'],f"{r['median_cm']:.4f}",f"{r['delta_median_mm']:+.3f}",
         f"{r['p90_cm']:.3f}",f"{r['delta_p90_mm']:+.3f}",f"{r['improved_seeds']}/3",'yes' if r['material_screen_pass'] else 'no'])+'</tr>' for r in rows)
    links=''.join(f'<li><a href="{html.escape(url)}">{html.escape(name.replace("_"," "))}</a></li>' for name,url in protocol['references'].items())
    fail=''.join(f"<li>{html.escape(r['start']+' / '+r['id']+' / '+str(r['seed']))}: {html.escape(r['reason'])}</li>" for r in checks['failed_runs']) or '<li>None in the corrected experiment.</li>'
    polish_bound=float(np.ceil(100*max(abs(r['delta_median_mm']) for r in rows if r['stage']=='polished'))/100)
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>0929 · Published registration methods</title><style>body{{font:17px/1.6 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#1d3340}}h1{{font-size:36px;line-height:1.2}}h2{{margin-top:40px}}img{{max-width:100%;height:auto}}a{{color:#147c87}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;width:100%}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #dae1e5}}th{{background:#edf2f4}}code{{font-size:14px}}</style>
<h1>Do published methods improve the 0929 alignment?</h1>
<p>Five algorithm families: Symmetric ICP, Normal Distributions Transform, Voxelized GICP, Fast Robust ICP, and Sparse ICP. Eight published-method settings, two initialization stages, three seeds, and two geometric controls.</p>
<p><strong>Archived reference:</strong> median {base_m:.4f} cm; P90 {base_p:.3f} cm. Every value uses the same 48,081 withheld Gaussian centers and all 2,499,670 original LAS returns.</p>
<p><strong>Best observed mean median:</strong> {best['median_cm']:.4f} cm ({html.escape(best['method'])}, {best['start']} start, {best['stage']} output). Median change: {best['delta_median_mm']:+.3f} mm; P90 change: {best['delta_p90_mm']:+.3f} mm. Variants passing the predefined material-improvement screen: {sum(r['material_screen_pass'] for r in candidates)}.</p>
<p>The exploratory 95% paired spatial interval for that median change is [{interval[0]:+.3f}, {interval[1]:+.3f}] mm. It is selected after comparing many variants and does not establish generalization to another site.</p>
<h2>1. What the new methods produce directly</h2><p>Each solver starts either from the final archived pose or from the earlier point-to-point stage (about 1.21 m median). Published solvers estimate rigid corrections; the inherited scene scale is held fixed. The dashed line is the completed archived PCA + ICP result, so earlier-start direct rows also differ in optimization stage.</p>
<p>In the archived pipeline, scale increases by {min(scale_changes):.2f}–{max(scale_changes):.2f}% between these stages. A rigid solver cannot make this correction. Earlier-start direct results therefore are not a fair standalone accuracy ranking against a fully refined Sim(3) pose; the common-polishing results below complete that comparison.</p>
<img src="direct_methods.png" alt="Absolute median distances for each published method from two initial poses">
<h2>2. What remains after identical final refinement</h2><p>Every output then receives the same Sim(3) point-to-plane refinement, which can update scale. All resulting mean median changes are no greater than {polish_bound:.2f} mm. The figure uses the same millimetre scale in both panels, including the 2 mm improvement screen, so these tiny differences are not visually exaggerated. This separates the effect of a different starting solution from the effect of the final geometric solver.</p>
<img src="polished_methods.png" alt="Changes in median after identical point-to-plane polishing">
<h2>Complete numerical comparison</h2><p>Means of three per-seed medians and P90 values. The descriptive screen requires at least 2 mm mean median improvement, improvement in every seed, and no more than 2 mm mean P90 deterioration. Target: median below 20 cm in all seeds.</p>
<div class="scroll"><table><thead><tr><th>Start</th><th>Method</th><th>Output</th><th>Median cm</th><th>Change mm</th><th>P90 cm</th><th>P90 change mm</th><th>Seeds improved</th><th>Screen pass</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>Implementation and fairness</h2><p>Open3D 0.20.0 supplies Symmetric ICP and NDT. small_gicp 1.0.1 supplies VGICP. Fast Robust ICP and Sparse ICP use the unchanged algorithms from the authors' FRICP repository at commit <code>{protocol['versions']['fricp_commit']}</code>, called through a small coordinate and matrix adapter. Sparse ICP uses p=0.4. Normalization is inverted exactly; independently recentering partially overlapping clouds is disabled.</p>
<p>All use the same training source sample. Correspondence methods use 0.6 m LAS voxels; NDT uses the full LAS to estimate local distributions. Native robust continuation and inner ADMM updates differ from ICP iterations; 200 is not an equal computational budget across algorithms. Timings include method preparation inside each worker but exclude the shared data preparation.</p>
<p>No control points, test errors, or BIM coordinates select transformations. The coarse-start production control reproduces the archived final matrix for every seed. This is a targeted comparison of published implementations and prespecified settings, not exhaustive tuning or an independent benchmark.</p>
<h2>Failures and verification</h2><ul>{fail}</ul><p>The initial integration attempt was stopped because Open3D rejected read-only arrays. It is retained separately with an aborted marker and excluded from this comparison. The corrected adapter passed known-pose and read-only-array tests.</p>
<p>Independently re-evaluated {verified} saved transformations. Original input hashes, external implementation hashes, distances, metrics, global coordinates, and inherited scales match. The production alignment and paper were not replaced.</p>
<h2>Reproducing the experiment</h2><p>The runner and adapters are <code>scripts/published_registration_methods.py</code> and <code>scripts/published_icp_bridge.cpp</code>. The numerical verifier and report builder is <code>scripts/report_published_methods.py</code>. Third-party packages are isolated under <code>/tmp/splat2bim-registration-methods</code>; the main project dependencies were not changed.</p>
<p>Install <code>small-gicp==1.0.1</code> with <code>pip --target /tmp/splat2bim-registration-methods/python --no-deps</code>. Clone <code>yaoyx689/Fast-Robust-ICP</code> into that directory and check out the pinned commit above. Build the bridge against its headers, Eigen and OpenMP. The library must be named <code>libpublished_icp.dylib</code> on this macOS environment. The native bridge and small_gicp use separate worker processes to avoid loading two OpenMP runtimes together.</p>
<p>Run <code>OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -B scripts/published_registration_methods.py --out results/published_methods_replication</code>, then <code>.venv/bin/python -B scripts/report_published_methods.py --out results/published_methods_replication</code>. Existing run folders are never overwritten.</p>
<h2>Primary sources and implementations</h2><ul>{links}</ul>
<p><a href="summary.csv">CSV</a> · <a href="protocol.json">Frozen protocol</a> · <a href="results.json">Per-run diagnostics</a> · <a href="verification.json">Verification</a> · <a href="uncertainty.json">Spatial uncertainty</a></p></html>'''
    (out/'inspection.html').write_text(page)
    print(json.dumps(dict(best=best,interval_mm=interval,verified_poses=verified,failures=checks['failed_runs']),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
    build(parser.parse_args().out)

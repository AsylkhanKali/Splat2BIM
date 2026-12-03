"""Verify denominators and distances and publish the 0929 tail investigation locally."""
import argparse
import csv
import json
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from audit_unknown_tail import EMPTY,LAYER,OFFSET,UNRESOLVED,OUT,lookup
from project_data import ROOT, file_hash, write_csv
from registration_ablation import apply, voxel
from run_semantic_icp import SEEDS,archive,write_json
from semantic_icp import transfer_labels


def read_rows(file):
    with file.open() as f:return list(csv.DictReader(f))


def table(head,rows):
    headers=''.join(f'<th>{escape(str(k))}</th>' for k in head)
    body=''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in r)+'</tr>' for r in rows)
    return f'<div class="scroll"><table><tr>{headers}</tr>{body}</table></div>'


def report(out):
    for files in (json.loads((out/'inputs.json').read_text()),json.loads((out/'dense_protocol.json').read_text())['hashes']):
        for filename,digest in files.items():assert file_hash(ROOT/filename)==digest,filename
    train,test,las,src,_,pool,_,_=lookup()
    tree=cKDTree(las);xy=cKDTree(las[:,:2]);fine=cKDTree(voxel(las,.6))
    labels,_=transfer_labels(pool,src,.0125)
    records=read_rows(out/'unknown_points.csv');coverage=read_rows(out/'coverage.csv');checks=read_rows(out/'dense_checks.csv')
    summary=json.loads((out/'summary.json').read_text());sensitivity=json.loads((out/'sensitivity.json').read_text())
    pairs=[];gates=[];companions=[]
    for seed in SEEDS:
        selected=[r for r in records if int(r['seed'])==seed]
        ids=np.sort(np.random.default_rng(seed).choice(len(pool),10000,replace=False))
        T=np.array(json.loads(archive(seed).read_text())['matrix'])
        p=apply(pool[ids],T);d,nn=tree.query(p,workers=2)
        high=d>=np.quantile(d,.9)
        use=high & (labels[ids]==0)
        np.testing.assert_array_equal(ids[use],[int(r['pool_id']) for r in selected])
        np.testing.assert_allclose(d[use],[float(r['distance_m']) for r in selected],rtol=0,atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(las[[int(r['las_id']) for r in selected]]-p[use],axis=1),d[use],rtol=0,atol=1e-8)
        h=xy.query(p[use,:2],workers=2)[0]
        np.testing.assert_allclose(h,[float(r['xy_nearest_m']) for r in selected],rtol=0,atol=1e-8)
        fine_d=fine.query(p,distance_upper_bound=1.,workers=2)[0];cut=float(np.quantile(np.minimum(fine_d,1.),.75))
        kept=(fine_d<1.)&(fine_d<=cut)
        pairs.append(dict(seed=seed,upper_decile_points=int(high.sum()),unknown_upper_decile=int(use.sum()),
                          reconstructed_final_pairs=int(kept.sum()),eligible_upper_decile=int((kept&high).sum()),
                          eligible_unknown_upper_decile=int((kept&use).sum()),trim_cut_m=cut))
        t=apply(test,T);ed=tree.query(t,workers=2)[0];exy=xy.query(t[:,:2],workers=2)[0]
        for r in [v for v in coverage if int(v['seed'])==seed]:
            hd,dist=(h,d[use]) if r['cohort']=='unknown fitting tail' else (exy,ed)
            missing=hd>float(r['radius_m'])
            assert len(dist)==int(r['n']) and missing.sum()==int(r['empty'])
            np.testing.assert_allclose(np.sum(dist[missing]**2)/np.sum(dist**2),float(r['fraction_sum_squared_distance']),rtol=0,atol=1e-10)
        dense=[r for r in checks if int(r['seed'])==seed]
        inside=[r for r in selected if float(r['xy_nearest_m'])<=2]
        assert {int(r['pool_id']) for r in dense}=={int(r['pool_id']) for r in inside}
        assert len(inside)==len(dense)
        by_id={int(r['pool_id']):r for r in inside}
        gates.append(dict(seed=seed,in_footprint=len(inside),dense_source_planar=sum(r['source_planar']=='True' for r in dense),
                          las_planar=sum(r['las_planar']=='True' for r in dense),
                          both_planar=sum(r['source_planar']==r['las_planar']=='True' for r in dense),
                          candidates=sum(r['compatible']=='True' for r in dense)))
        for direction in ('above','below'):
            subset=[r for r in dense if by_id[int(r['pool_id'])]['height_relation']==direction]
            companions.append(dict(seed=seed,side=direction,n=len(subset),with_companion=sum(r['companion_supported']=='True' for r in subset)))
    write_csv(out/'terminal_pair_check.csv',pairs);write_csv(out/'patch_support.csv',gates);write_csv(out/'layer_check.csv',companions)
    n=len(records);unique=len(set(r['pool_id'] for r in records))
    assert n==summary['records'] and unique==summary['distinct_tail_voxels']
    groups={k:sum(r['category']==k for r in records) for k in (EMPTY,LAYER,OFFSET,UNRESOLVED)}
    assert sum(groups.values())==n
    notes={r['case']:r for r in read_rows(out/'visual_review.csv')};examples=read_rows(out/'case_evidence.csv')
    assert set(notes)=={r['case'] for r in examples}
    outside=[r for r in coverage if r['radius_m']=='2' and r['cohort']=='whole held-out']
    verified=dict(unknown_tail_observations=n,distinct_fitting_voxels=unique,all_3d_and_xy_distances_reproduced=True,
                  heldout_denominator=len(test),checked_coverage_scales_m=[1,2,4],original_fit_changed=False,
                  illustrated_cases=len(examples),eligible_final_unknown_tail=sum(r['eligible_unknown_upper_decile'] for r in pairs),
                  visual_review='Codex interpretation, conditional on the images, projection and local samples')
    write_json(out/'verification.json',verified)
    cat_table=table(['Seed','Top tenth starts at (m)','Unknown in top 1,000','Empty XY column','Different local height','Parallel offset candidate','Unresolved'],
        [(a['seed'],f'{a["tail_threshold_m"]:.2f}',a['unknown'],*[a['by_category'][k] for k in (EMPTY,LAYER,OFFSET,UNRESOLVED)]) for a in summary['per_seed']])
    cov_table=table(['XY radius','Held-out centers outside (range)','Fraction of full squared error','RMSE on XY-supported subset'],
        [(f'{rad} m',f'{min(int(r["empty"]) for r in subset)}–{max(int(r["empty"]) for r in subset)}',
          f'{100*np.mean([float(r["fraction_sum_squared_distance"]) for r in subset]):.2f}%',
          f'{np.mean([float(r["xy_supported_rmse_m"]) for r in subset]):.2f} m') for rad in (1,2,4)
         for subset in [[r for r in coverage if int(r['radius_m'])==rad and r['cohort']=='whole held-out']]])
    dense_table=table(['Seed','XY supported','Planar 3DGS patch','Planar LAS patch','Both planar','All offset checks passed'],
                      [list(r.values()) for r in gates])
    synthetic=sensitivity['synthetic'];det=sum(r['shifted_flag'] for r in synthetic);false=sum(r['unshifted_flag'] for r in synthetic)
    samples=sum(r['n'] for r in companions);supported=sum(r['with_companion'] for r in companions)
    assert supported==sensitivity['supported_companions']
    gallery=''
    for r in examples:
        key=r['case']
        gallery+=f'<details><summary>{key} · {escape(notes[key]["review"])} · {float(r["distance_m"]):.2f} m</summary><img loading="lazy" src="cases/{key}.jpg" alt="Native source and LAS crops, photo ray and measured section for {key}"><p>{escape(notes[key]["interpretation"])}</p></details>'
    mean_fraction=100*np.mean([float(r['empty_fraction']) for r in outside])
    ss=100*np.mean([float(r['fraction_sum_squared_distance']) for r in outside])
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>0929 · Diagnosing unknown residuals</title>
<style>body{{max-width:1020px;margin:3rem auto;padding:0 1rem;color:#18303a;font:16px/1.55 system-ui}}h1,h2{{line-height:1.18}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:right;border-bottom:1px solid #d7dfe1}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf3f4}}.scroll{{overflow:auto}}img{{max-width:100%;height:auto}}a{{color:#07637a}}details{{padding:.45rem 0}}summary{{cursor:pointer}}</style>
<h1>Where do the largest unknown 0929 residuals come from?</h1>
<p>About {mean_fraction:.2f}% of all 48,081 held-out centers have no measured LAS return within 2 m horizontally. They contribute {ss:.2f}% of the full sum of squared distances. Within the unknown training tail, a second, common pattern is a Gaussian center at a different height from nearby LAS returns. In {supported:,} of {samples:,} such observations, other source centers in the same column closely match a measured layer.</p>
<h2>Unknown points in the fitting samples</h2><p>Replayed the ordinary 200-step geometric pose for each seed. Each row selects the 1,000 largest distances from that seed’s original 10,000 fitting voxels and retains the unknown labels. There are {n:,} seed observations and {unique:,} distinct source voxels. Counts across seeds include repeated voxels.</p>{cat_table}
<img src="coverage_map.png" alt="Map of the seed-17 unknown tail against the measured LAS footprint">
<p>All {groups[EMPTY]} empty-column observations lie beyond the convex hull of the measured LAS footprint. A different local height means at least six returns in the 2 m column, with the query above the 95th or below the 5th height percentile by more than 0.75 m. Other cases include mixed elevations, suspected edges and sparse local evidence.</p>
<h2>Impact on the existing whole-scene score</h2>{cov_table}<p>The original full-cohort RMSE averages {np.mean([float(r['full_rmse_m']) for r in outside]):.2f} m. Subset RMSE describes the influence of coverage. Full-cohort scores continue to use all points. An empty column is assessed under each frozen pose.</p>
<h2>Can the evidence establish a displaced structure?</h2><p>Screened for two spatially supported planar patches, parallel within 15°, with a bracketed perpendicular offset of 0.4–3 m and consistent sign across the source patch. Repeated the screen using {sensitivity['dense_source_records']:,} original training-side Gaussian centers, voxelized at 0.2 m. Counts below use the denser source.</p>{dense_table}
<p>Few queries supported two reliable surfaces. The observed count of coherent offset candidates is {sensitivity['dense_plane_candidates']}; visual inspection also left same-object displacement unconfirmed. In a separate sensitivity check the screen detected {det}/{len(synthetic)} artificial 1.5 m offsets on geometrically supported, previously reviewed patches ({false} unshifted positives). These controls are easier than the unknown tail.</p>
<p>The companion check required three source voxels and three distinct LAS neighbors on the other height layer, across two or more half-meter XY cells, each pair within 0.35 m in 3D. This supports a shared surface in the vicinity. It leaves room for occlusion, interior structure, vegetation, moving equipment or reconstruction scatter at the query itself.</p>
<h2>What can actually influence fine ICP?</h2><p>Replaying the final 1 m gate and 75% trimming at the saved poses retained {min(r['reconstructed_final_pairs'] for r in pairs):,}–{max(r['reconstructed_final_pairs'] for r in pairs):,} pairs per seed. It admitted {verified['eligible_final_unknown_tail']} of the {n:,} unknown tail observations across the three samples. This check describes the terminal pose. Earlier, wider gates can use other pairs.</p>
<h2>Visual review · {len(examples)} examples</h2><p>Magenta shows the Gaussian center and blue the nearest 3D LAS return. Overhead views show projected location and can show a surface above the point. The photo shows the corresponding viewing ray using supplied COLMAP calibration and the archived PLY-to-sparse map. Occlusion and projection uncertainty limit depth attribution. Each vertical slice spans ±2 m across its axis and uses separate horizontal and vertical scales. The photo and native render are contextual evidence. LAS coverage is calculated from the raw returns.</p>{gallery}
<p><a href="unknown_points.csv">All tail observations</a> · <a href="coverage.csv">Coverage sensitivity</a> · <a href="dense_checks.csv">Dense patch and companion checks</a> · <a href="case_evidence.csv">Case measurements and photo names</a> · <a href="terminal_pair_check.csv">Final ICP eligibility</a> · <a href="verification.json">Verification</a></p>
<details><summary>Protocol and reproduction</summary><p><a href="protocol.json">Primary protocol</a> · <a href="dense_protocol.json">Follow-up rules</a> · <a href="sensitivity.json">Injected-offset controls</a>. Use the local research environment and a fresh output directory under the checkout.</p><pre>mkdir results/tail_repeat
cp results/unknown_tail_0929/{{protocol.json,visual_review.csv}} results/tail_repeat/
python scripts/audit_unknown_tail.py --out results/tail_repeat
python scripts/dense_unknown_tail.py --out results/tail_repeat
python scripts/plot_unknown_tail.py --out results/tail_repeat
python scripts/report_unknown_tail.py --out results/tail_repeat</pre></details></html>'''
    (out/'inspection.html').write_text(html)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href'):assert (out/v).is_file(),v
    Links().feed(html)
    print(json.dumps(verified,indent=2))


if __name__=='__main__':
    pr=argparse.ArgumentParser(description=__doc__);pr.add_argument('--out',type=Path,default=OUT)
    report(pr.parse_args().out)

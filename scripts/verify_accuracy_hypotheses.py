"""Independently re-evaluate every saved pose and quantify spatial consistency."""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

from accuracy_hypotheses import OUT, SEEDS, configurations, write_json
from project_data import ROOT, ORIGIN, file_hash
from registration_ablation import apply, matrix_parts, measures


def resampled_medians(values, groups, draws):
    """Exact median of the point sample induced by resampling whole blocks.

    Block multiplicities weight all points in that block. This estimates the
    original pooled median, not an equal-weight average of block medians.
    Both central observations are averaged when the resample size is even.
    """
    order = np.argsort(values)
    sorted_values = values[order]
    result = []
    for start in range(0, len(draws), 20):
        weights = draws[start:start+20, groups[order]]
        cumulative = np.cumsum(weights, axis=1)
        total = cumulative[:, -1]
        low = (total-1)//2
        high = total//2
        i = np.argmax(cumulative > low[:, None], axis=1)
        j = np.argmax(cumulative > high[:, None], axis=1)
        result.extend((sorted_values[i]+sorted_values[j])/2)
    return np.asarray(result)


def verify(out):
    protocol = json.loads((out/'protocol.json').read_text())
    records = json.loads((out/'results.json').read_text())
    for name, expected in protocol['inputs'].items():
        assert file_hash(ROOT/name) == expected, name
    with np.load(ROOT/'results/ablation/evaluation.npz') as archive:
        source = archive['source']
        ids = archive['source_indices']
        assert len(ids) == 48081 and not np.intersect1d(ids, archive['fit_indices']).size
    laser = laspy.read(ROOT/'assets/0929/0929.las')
    tree = cKDTree(np.c_[laser.x,laser.y,laser.z]-ORIGIN)
    distance = {}
    matrices = {}
    for r in records:
        if r['status'] != 'evaluated':
            continue
        key = r['id'],r['seed']
        folder = out/r['id']/str(r['seed'])
        T = np.loadtxt(folder/'T_local.txt')
        matrix_parts(T)
        world = T.copy();world[:3,3] += ORIGIN
        np.testing.assert_allclose(np.loadtxt(folder/'T_global.txt'),world,rtol=0,atol=1e-8)
        actual = tree.query(apply(source,T),workers=2)[0]
        with np.load(folder/'errors.npz') as f:
            np.testing.assert_allclose(actual,f['distance_m'],rtol=0,atol=1e-8)
        for metric,value in measures(actual).items():
            np.testing.assert_allclose(value,r['metrics'][metric],rtol=0,atol=1e-9)
        matrices[key] = T
        distance[key] = actual
    for cfg in configurations():
        runs = [r for r in records if r['id']==cfg['id']]
        if cfg.get('kind') == 'eligibility':
            assert len(runs)==1 and runs[0]['status']=='ineligible_existing_evidence'
        else:
            assert sorted(r['seed'] for r in runs)==SEEDS
    for name in ['H11','H16','H19','o3d_control']:
        for seed in SEEDS:
            if (name,seed) in matrices:
                np.testing.assert_allclose(np.linalg.det(matrices[name,seed][:3,:3]),
                                           np.linalg.det(matrices['baseline',seed][:3,:3]),rtol=1e-10)
    # Examine spatially occupied source blocks using a fixed, pre-existing width.
    _, groups = np.unique(np.floor(source/1.6).astype(int),axis=0,return_inverse=True)
    n = int(groups.max())+1
    support = np.bincount(groups)
    summaries = json.loads((out/'summary.json').read_text())
    promising = []
    for row in sorted([r for r in summaries if r['id'].startswith('H')],key=lambda r:r['delta_median_mm']):
        duplicate = any(all(np.allclose(matrices[row['id'],s],matrices[other['id'],s],rtol=0,atol=1e-8)
                            for s in SEEDS) for other in promising)
        if not duplicate:
            promising.append(row)
        if len(promising)==3:
            break
    rng = np.random.default_rng(2026)
    draws = np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(500)])
    baseline_boot = np.mean([resampled_medians(distance['baseline',s],groups,draws) for s in SEEDS],axis=0)
    uncertainty = []
    for row in promising:
        name = row['id']
        b = np.mean([resampled_medians(distance[name,s],groups,draws) for s in SEEDS],axis=0)
        region = []
        for g in np.flatnonzero(support>=200):
            delta = np.mean([np.median(distance[name,s][groups==g])-np.median(distance['baseline',s][groups==g]) for s in SEEDS])
            region.append(dict(block=int(g),n=int(support[g]),delta_median_mm=float(delta*1000)))
        uncertainty.append(dict(id=name, mean_delta_median_mm=row['delta_median_mm'],
            paired_spatial_bootstrap_95pct_mm=(np.quantile(b-baseline_boot,[.025,.975])*1000).tolist(),
            occupied_blocks=n, blocks_at_least_200_points=len(region),
            blocks_worse_by_over_5mm=sum(r['delta_median_mm']>5 for r in region),
            regional_results=region))
    write_json(out/'spatial_uncertainty.json',dict(
        method='500 paired resamples of complete spatial blocks, width 1.6 native source units; pooled point median per seed, averaged over seeds',
        caveat='Exploratory intervals for the three largest observed median gains among distinct fitted poses; not adjusted for selecting among many arms and not independent-site uncertainty',
        results=uncertainty))
    result = dict(verified_poses=len(distance),records=len(records),evaluation_count=len(source),
        input_hashes_unchanged=True,all_saved_distances_recomputed=True,
        all_global_matrices_checked=True,fixed_scale_arms_preserve_scale=True,
        failed_runs=[dict(id=r['id'],seed=r['seed'],reason=r['reason']) for r in records if r['status']=='failed'],
        test_data_used_for_fitting=False)
    write_json(out/'verification.json',result)
    # Add a plain-language result and uncertainty to the standalone report.
    # This edits only the new output HTML, never the frozen experiment script.
    best = min([r for r in summaries if r['id'].startswith('H')],key=lambda r:r['median_cm'])
    baseline = next(r for r in summaries if r['id']=='baseline')
    passed = [r for r in summaries if r['material_screen_pass']]
    colored = next(r for r in summaries if r['id']=='H19')
    color_control = next(r for r in summaries if r['id']=='o3d_control')
    color_delta = (colored['median_cm']-color_control['median_cm'])*10
    finding = (f"<section id='verified-findings'><h2>What changed?</h2>"
        f"<p>Baseline: <strong>{baseline['median_cm']:.4f} cm</strong>. "
        f"The smallest observed mean median was <strong>{best['median_cm']:.4f} cm</strong> "
        f"({best['id']}: {best['title']}), a change of <strong>{best['delta_median_mm']:+.3f} mm</strong>. "
        f"Its mean P90 changed by {best['delta_p90_mm']:+.3f} mm. "
        f"Variants passing the predefined 2 mm / three-seed / P90 screen: <strong>{len(passed)}</strong>.</p>"
        "<p><strong>No variant reached 20 cm.</strong> Nineteen hypotheses were evaluated numerically "
        "in 21 settings, each with three seeds, plus controls. The remaining hypothesis, H18, "
        "does not have sufficient verified edge support.</p>"
        "<p>H08 and H10 converge to the same result: at the final gate, the 0.25 m distance limit "
        "determines the accepted pairs, so the different trim fractions no longer change them. "
        f"Colored ICP changes the mean median by only {color_delta:+.3f} mm relative to its own "
        "Open3D geometric control. Its apparent gain against the archived baseline therefore "
        "does not demonstrate a useful contribution from color.</p>"
        "<p>A small positive result in this table is an exploratory lead, not a demonstrated new accuracy level. "
        "We did not replace the production alignment or lower evaluation thresholds.</p></section>")
    uncertainty_rows = ''.join(f"<tr><td>{r['id']}</td><td>{r['mean_delta_median_mm']:+.3f}</td>"
        f"<td>[{r['paired_spatial_bootstrap_95pct_mm'][0]:+.3f}, {r['paired_spatial_bootstrap_95pct_mm'][1]:+.3f}]</td>"
        f"<td>{r['blocks_worse_by_over_5mm']}/{r['blocks_at_least_200_points']}</td></tr>" for r in uncertainty)
    appendix = ("<section id='verified-uncertainty'><h2>Does the change hold across the site?</h2>"
        "<p>These paired spatial bootstrap intervals resample whole spatial blocks (500 repeats). "
        "They estimate changes in the same pooled-point median. They are exploratory, selected after comparing "
        "many variants, and do not represent independent sites.</p>"
        "<div class='scroll'><table><thead><tr><th>Variant</th><th>Change, mm</th>"
        "<th>95% spatial interval, mm</th><th>Large blocks worsened &gt;5 mm</th></tr></thead><tbody>"
        + uncertainty_rows + "</tbody></table></div>"
        f"<p>All {len(distance)} saved transforms were independently re-evaluated against the original LAS. "
        "Saved distances, reported statistics, global matrices, and frozen input hashes match. "
        "<a href='verification.json'>Verification</a> · "
        "<a href='spatial_uncertainty.json'>Spatial details</a></p></section>")
    path = out/'inspection.html'
    page = path.read_text()
    import re
    page = re.sub(r"<section id='verified-(?:findings|uncertainty)'>.*?</section>", '', page, flags=re.S)
    page = page.replace('<h2>Measured results</h2>', finding+'<h2>Measured results</h2>')
    page = page.replace('</body>',appendix+'</body>') if '</body>' in page else page.replace('</html>',appendix+'</html>')
    path.write_text(page)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    verify(parser.parse_args().out)

"""Verify held-out distances and build the semantic ICP pilot report."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial import cKDTree

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, measures, sample, voxel
from run_registration_ablation import load_data
from run_semantic_icp import ARMS, BASE, SEEDS, archive, regional_masks, write_json
from semantic_icp import EXTRA_DISTANCE_M, K, correspondences, transfer_labels
from semantic_projection import GROUPS

NAMES = {'baseline':'Geometric ICP', 'geometry_k':'Geometric neighbour search',
         'compatible':'Compatible neighbour', 'compatible_shuffled':'Compatible, shuffled',
         'soft_conflict':'Half weight on conflicts', 'soft_conflict_shuffled':'Half weight, shuffled'}


def bootstrap_medians(values, blocks, multiplicity):
    order = np.argsort(values)
    values = values[order]
    groups = blocks[order]
    result = []
    for start in range(0, len(multiplicity), 8):
        for counts in multiplicity[start:start+8]:
            cumulative = np.cumsum(counts[groups])
            n = cumulative[-1]
            positions = np.searchsorted(cumulative, [(n-1)//2+1, n//2+1])
            result.append(values[positions].mean())
    return np.array(result)


def draw_examples(out, source, target):
    examples = json.loads((out/'pair_examples.json').read_text())
    if not examples:
        return
    folder = ROOT/'results/segmentation'
    rgb = {side: np.array(Image.open(folder/f'{side}_rgb.png').convert('RGB')) for side in ('source','target')}
    target_image = np.array(Image.open(folder/'target_semantic.png').convert('RGB'))
    y, x = np.nonzero(np.any(target_image != 245, axis=2))
    assert len(x) == len(target['points'])
    xy = {'source':source['render_uv'], 'target':np.c_[x, y]}
    # Pairs on the frozen final pose are easier to interpret than intermediate poses.
    selected = [r for r in examples if r['stage']=='archived_final'] or examples[:4]
    fig, axes = plt.subplots(len(selected), 2, figsize=(7, 2.45*len(selected)), squeeze=False)
    for row, example in enumerate(selected):
        for ax, side in zip(axes[row], ('source','target')):
            u, v = xy[side][example[f'{side}_index']]
            radius = 42 if side=='source' else 21
            ax.imshow(rgb[side])
            ax.set_xlim(u-radius,u+radius)
            ax.set_ylim(v+radius,v-radius)
            ax.plot(u,v,marker='+',color='#fe1673',markersize=10)
            label = GROUPS[example[f'{side}_class']]
            ax.set_title(f'{"3DGS" if side=="source" else "LAS"} · {label}   ({example["distance_m"]:.2f} m pair)',fontsize=9)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'pair_review.png',dpi=125,bbox_inches='tight')
    plt.close(fig)


def report(out):
    protocol = json.loads((out/'protocol.json').read_text())
    for collection in ('inputs', 'references'):
        for name, expected in protocol[collection].items():
            assert file_hash(ROOT/name) == expected, name
    train, evaluation, _, ids, _, las, source, target = load_data()
    with np.load(BASE/'evaluation.npz') as frozen:
        np.testing.assert_array_equal(ids, frozen['source_indices'])
    tree = cKDTree(las)
    regions = regional_masks(evaluation)
    _, blocks = np.unique(np.floor(evaluation/1.6).astype(int),axis=0,return_inverse=True)
    number = int(blocks.max()+1)
    rng = np.random.default_rng(2026)
    multiplicity = np.array([np.bincount(rng.integers(number,size=number),minlength=number) for _ in range(1000)])
    aggregate, boot, rows, region_rows, boot_cache = {}, {}, [], [], {}
    for arm in ARMS:
        records, medians = [], []
        for seed in SEEDS:
            folder = out/arm/str(seed)
            record = json.loads((folder/'result.json').read_text())
            local = np.loadtxt(folder/'T_local.txt')
            world = local.copy()
            world[:3,3] += ORIGIN
            np.testing.assert_allclose(world, np.loadtxt(folder/'T_global.txt'), rtol=0, atol=1e-9)
            errors = tree.query(apply(evaluation, local),workers=2)[0]
            with np.load(folder/'errors.npz') as stored:
                np.testing.assert_allclose(errors,stored['distance_m'],rtol=0,atol=1e-9)
            metrics = measures(errors)
            np.testing.assert_allclose(list(metrics.values()),[record['metrics'][k] for k in metrics],rtol=0,atol=1e-9)
            if arm in ('baseline','geometry_k'):
                np.testing.assert_allclose(local,json.loads(archive(seed).read_text())['matrix'],rtol=0,atol=1e-7)
            for name,mask in regions.items():
                if not mask.any():
                    continue
                reg = measures(errors[mask])
                np.testing.assert_allclose(reg['median_m'],record['regions'][name]['median_m'],rtol=0,atol=1e-9)
                region_rows.append(dict(arm=arm,seed=seed,region=name,**reg))
            row = dict(arm=arm,seed=seed,**metrics,converged=record['trace'][-1]['converged'],
                       gate2_switch_observations=record['trace'][0]['switched_observations'],
                       gate1_switch_observations=record['trace'][1]['switched_observations'])
            records.append(row)
            key = local.tobytes()
            if key not in boot_cache:
                boot_cache[key] = bootstrap_medians(errors, blocks, multiplicity)
            medians.append(boot_cache[key])
        rows.extend(records)
        boot[arm] = np.mean(medians,axis=0)
        aggregate[arm] = {k:float(np.mean([r[k] for r in records])) for k in ('median_m','p90_m','rmse_m','within_1m')}
        aggregate[arm]['converged'] = sum(r['converged'] for r in records)
    write_csv(out/'regions.csv',region_rows)
    write_csv(out/'verified_runs.csv',rows)
    baseline = aggregate['baseline']
    for arm, stats in aggregate.items():
        stats['median_delta_mm'] = 1000*(stats['median_m']-baseline['median_m'])
        stats['interval_mm'] = (np.quantile(boot[arm]-boot['baseline'],[.025,.975])*1000).tolist()
    decisions = {}
    for arm in ('compatible','soft_conflict'):
        stats = aggregate[arm]
        by_seed = [r['median_m'] for r in rows if r['arm']==arm]
        bases = [r['median_m'] for r in rows if r['arm']=='baseline']
        criteria = dict(all_seeds_lower=bool(np.all(np.array(by_seed)<bases)),gain_2mm=stats['median_delta_mm']<=-2,
                        p90_guard=stats['p90_m']<=baseline['p90_m']+.002,convergence=stats['converged']>=baseline['converged'],
                        beats_placebo=stats['median_m']<aggregate[arm+'_shuffled']['median_m'],interval_below_zero=stats['interval_mm'][1]<0)
        decisions[arm] = dict(criteria=criteria,advance=all(criteria.values()))
    # Explain which geometric constraint prevents switches at the final training pose.
    points, _ = fine_cloud(las,.6)
    fine = cKDTree(points)
    target_classes, _ = transfer_labels(points,target,.3)
    pool = voxel(train,.025)
    funnel = []
    for seed in SEEDS:
        fit = sample(pool,10000,seed)
        labels,_ = transfer_labels(fit,source,.0125)
        moved = apply(fit,np.loadtxt(out/'baseline'/str(seed)/'T_local.txt'))
        kept, idx, diag, _ = correspondences(moved,fine,1.,labels,target_classes,'nearest')
        conflict = (labels[kept]!=0)&(target_classes[idx]!=0)&(labels[kept]!=target_classes[idx])&((labels[kept]==1)|(target_classes[idx]==1))
        d, near = fine.query(moved[kept[conflict]],k=K)
        compatible = target_classes[near]==labels[kept[conflict],None]
        nearest = fine.query(moved)[0]
        cut = np.quantile(np.minimum(nearest,1.),.75)
        allowed = compatible & (d<1.)
        trimmed = allowed & (d<=cut)
        final = trimmed & (d<=nearest[kept[conflict],None]+EXTRA_DISTANCE_M)
        funnel.append(dict(seed=seed,**diag,ground_to_built=int(((labels[kept]==3)&(target_classes[idx]==1)).sum()),
            built_to_ground=int(((labels[kept]==1)&(target_classes[idx]==3)).sum()),compatible_in_first_8=int(compatible.any(axis=1).sum()),
            within_gate=int(allowed.any(axis=1).sum()),within_trim=int(trimmed.any(axis=1).sum()),
            within_extra_distance=int(final.any(axis=1).sum()),trim_m=float(cut)))
    write_csv(out/'training_pairs.csv',funnel)
    write_json(out/'summary.json',dict(verified_runs=len(rows),held_out=len(evaluation),blocks=number,
               aggregate=aggregate,advance=decisions,training_pairs=funnel))
    draw_examples(out,source,target)
    table = ''.join(f'<tr><td>{NAMES[a]}</td><td>{v["median_m"]*100:.4f}</td><td>{v["median_delta_mm"]:+.3f}</td><td>{v["p90_m"]*100:.3f}</td><td>{v["rmse_m"]:.4f}</td><td>{v["converged"]}/3</td></tr>' for a,v in aggregate.items())
    diagnostics = ''.join(f'<tr><td>{r["seed"]}</td><td>{r["pairs"]}</td><td>{r["both_known"]}</td><td>{r["built_conflicts"]}</td><td>{r["compatible_in_first_8"]}</td><td>{r["within_gate"]}</td><td>{r["within_trim"]}</td><td>{r["within_extra_distance"]}</td></tr>' for r in funnel)
    controls = ''
    for name, mask in regions.items():
        values = []
        for arm in ('baseline','compatible','soft_conflict'):
            medians = [r['median_m'] for r in region_rows if r['region']==name and r['arm']==arm]
            values.append(f'{np.mean(medians)*100:.3f}' if medians else 'No samples')
        cells = ''.join(f'<td>{v}</td>' for v in values)
        controls += f'<tr><td>{name}</td><td>{mask.sum()}</td>{cells}</tr>'
    outcome = ', '.join(NAMES[a] for a,v in decisions.items() if v['advance']) or 'Neither semantic variant qualified for testing on additional dates.'
    details = ''.join(f'<li>{NAMES[a]} had a paired median change of {aggregate[a]["median_delta_mm"]:+.3f} mm (95% spatial block interval {aggregate[a]["interval_mm"][0]:+.3f} to {aggregate[a]["interval_mm"][1]:+.3f} mm).</li>' for a in decisions)
    conflict_note = ', '.join(f'{r["ground_to_built"]}/{r["built_conflicts"]} for seed {r["seed"]}' for r in funnel)
    matrix_links = ''.join('<li>' + NAMES[a] + ' · ' + ' · '.join(
        f'{s} <a href="{a}/{s}/T_local.txt">local</a> / <a href="{a}/{s}/T_global.txt">global</a>'
        for s in SEEDS) + '</li>' for a in ARMS)
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semantic correspondences in ICP · 0929</title>
<style>body{{max-width:980px;margin:3rem auto;padding:0 1rem;color:#182d37;font:16px/1.5 system-ui}}h1,h2{{line-height:1.2}}section{{overflow:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:right;border-bottom:1px solid #d3dcde}}td:first-child,th:first-child{{text-align:left}}th{{background:#eef3f4}}img{{max-width:100%;height:auto}}a{{color:#075681}}</style>
<h1>Can semantic labels improve late ICP on 0929?</h1><p><strong>{outcome}</strong></p>
<p>Each method starts at the same pose within each seed. PCA, coarse ICP and the first three fine ICP gates are shared. Labels can alter point pairs or their weights at the 2 m and 1 m gates. Each gate allows 200 iterations. Fixed confidence, distance and trim settings are documented in the <a href="protocol.json">frozen protocol</a>.</p>
<h2>Agreement with LAS on 48,081 held-out Gaussian centers</h2><p>Values average the per-seed metrics for seeds 17, 29 and 43. Negative changes mean smaller distances.</p>
<section><table><tr><th>Method</th><th>Median cm</th><th>Change mm</th><th>P90 cm</th><th>RMSE m</th><th>Converged</th></tr>{table}</table></section><ul>{details}</ul>
<h2>Which pairs can labels change?</h2><p>At the final baseline pose, count retained training pairs at the 1 m gate. Successive columns show the number of conflicts that still have an eligible alternative. The extra-distance cap is 15 cm.</p>
<section><table><tr><th>Seed</th><th>Retained</th><th>Both known</th><th>Built conflicts</th><th>Match in 8</th><th>Within gate</th><th>Within trim</th><th>Within extra cap</th></tr>{diagnostics}</table></section>
<p>Among building conflicts, 3DGS predicted bare ground while LAS predicted a built surface in {conflict_note}. Both labels come from model predictions. The image crops below show examples.</p><p>The compatible-neighbour arm searches for a nearby point of the same class. The soft arm keeps the original pair and halves its squared-error weight on a confident building conflict. Shuffled controls preserve the locations and counts of known source labels.</p>
<h2>Stable-region controls</h2><p>Mean regional medians in cm. Source membership is fixed from the seed-17 reference and the existing region masks. Small regional samples limit interpretation.</p>
<section><table><tr><th>Region</th><th>Points</th><th>Geometric</th><th>Compatible</th><th>Half weight</th></tr>{controls}</table></section>
<h2>Examples of conflicting predictions</h2><p>Seed 17, final geometric pose. Crosses mark the visible observations used to label the two voxels. Each column uses its native projection. The distance is between fitted geometric points. The images show predicted classes and cannot establish which correspondence is correct.</p><img src="pair_review.png" alt="Paired source and LAS image crops with labeled sample locations">
<h2>Reproduce and inspect</h2><p>Run <code>python scripts/run_semantic_icp.py --out PATH</code> in a fresh output directory, then <code>python scripts/report_semantic_icp.py --out PATH</code>. Each arm/seed subfolder contains local and global 4×4 matrices, traces and held-out distances. All 18 distance arrays were checked against a fresh full-LAS nearest-neighbour calculation. The geometric controls reproduced the archived 200-step transforms.</p>
<details><summary>Transformation matrices by method and seed</summary><ul>{matrix_links}</ul></details><p><a href="metrics.csv">Per-run metrics</a> · <a href="verified_runs.csv">Pair switches and convergence</a> · <a href="regions.csv">Regional controls</a> · <a href="summary.json">Decision criteria and intervals</a></p>
<p>Interpretation is limited to one previously explored capture. All three seeds share its points. Confidence intervals resample spatial blocks within that capture. LAS agreement measures consistency with the reference cloud.</p></html>'''
    (out/'inspection.html').write_text(html)
    print(json.dumps(dict(aggregate=aggregate,decisions=decisions,funnel=funnel),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/semantic_icp_0929')
    report(parser.parse_args().out)

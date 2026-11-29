"""0929: does the fit/evaluation sampling protocol change PCA + ICP results?

Protocols share one spatial fit/held-out tile rule and one PCA + ICP setup
(geometry ranking, trim 0.75, fine voxel 0.6 m, 200 iterations per gate):

  stride10        original: every 10th record, then split, random 10k fit sample
  full_random     split on all records, random 10k fit sample
  full_spatial    split on all records, 10k fit sample with equal quota per cell
  full_spatial40  as full_spatial with 40k fit points
  full_spatial_fit spatial cells for the ICP fit sample only; PCA start ranked on
                  a random sample as before, to separate start choice from ICP

Every pose is evaluated on the same cohorts: the original 48,081 held-out
centers, all held-out centers, cell-balanced, LAS-covered and point-to-plane.
"""
import argparse, json, platform, time
from html import escape
from importlib.metadata import version
from pathlib import Path

import laspy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, voxel, sample, pca_hypotheses, scores, refine, fine_cloud, measures, matrix_parts, convergence_summary
from sampling_study import load_records, split_fit_heldout, spatial_sample, cell_balanced, surface_model, evaluate_pose

OUT = ROOT / 'results/sampling_study_0929'
SEEDS = [17, 29, 43]
ITERATIONS = 200
CELL = .1           # source units, about 6.3 m after the ~63x scale to metres
BALANCE_CELL = .1
PROTOCOLS = [
    {'name': 'stride10', 'stride': 10, 'selection': 'random', 'budget': 10000},
    {'name': 'full_random', 'stride': 1, 'selection': 'random', 'budget': 10000},
    {'name': 'full_spatial', 'stride': 1, 'selection': 'spatial', 'budget': 10000},
    {'name': 'full_spatial40', 'stride': 1, 'selection': 'spatial', 'budget': 40000},
    {'name': 'full_spatial_fit', 'stride': 1, 'selection': 'spatial', 'rank_selection': 'random', 'budget': 10000},
]
LABELS = {'stride10': 'Every 10th record (original)', 'full_random': 'Full set, random sample',
          'full_spatial': 'Full set, spatial cells', 'full_spatial40': 'Full set, spatial cells, 40k',
          'full_spatial_fit': 'Full set, spatial cells for ICP only'}


def pick(points, budget, seed, selection):
    return sample(points, budget, seed) if selection == 'random' else spatial_sample(points, budget, CELL, seed)


def run():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; results are never overwritten.')
    OUT.mkdir(parents=True)
    inputs = ['assets/0929/0929.ply', 'assets/0929/0929.las', 'results/ablation/evaluation.npz']
    (OUT / 'protocol.json').write_text(json.dumps({
        'date': '0929', 'seeds': SEEDS, 'protocols': PROTOCOLS, 'iterations_per_gate': ITERATIONS,
        'pose_pipeline': 'Four PCA hypotheses, geometric 75th-percentile ranking on 4096 points, one start, point-to-point then point-to-plane ICP (trim 0.75, fine voxel 0.6 m)',
        'heldout_rule': 'sum(floor(source_xyz / 0.4)) modulo 4 == 0; identical for every protocol, so no protocol fits on any held-out center',
        'spatial_cell_source_units': CELL, 'balance_cell_source_units': BALANCE_CELL,
        'coverage_rule': 'transformed center within 1 m horizontally of any LAS return',
        'surface_rule': 'LAS voxelized at 0.2 m, normals from <=30 neighbours within 1 m; |(p-q).n| for nearest voxel point within 1 m',
        'input_sha256': {n: file_hash(ROOT / n) for n in inputs},
        'runtime': {n: version(n) for n in ['numpy', 'scipy', 'open3d', 'laspy', 'plyfile']}, 'platform': platform.platform(),
        'frozen_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, indent=2) + '\n')

    vertices = PlyData.read(ROOT / 'assets/0929/0929.ply', mmap='r')['vertex'].data
    las = laspy.read(ROOT / 'assets/0929/0929.las')
    target = np.c_[las.x, las.y, las.z] - ORIGIN
    las_tree, las_xy_tree = cKDTree(target), cKDTree(target[:, :2])
    surface = surface_model(target)
    coarse = voxel(target, 2.)
    rank_tree = cKDTree(coarse)
    fine = fine_cloud(target, .6)

    # Shared evaluation cohorts from the complete record set.
    xyz, ids, logit, finite, keep, account_full = load_records(vertices)
    _, held_full = split_fit_heldout(xyz, keep)
    _, held_any = split_fit_heldout(xyz, finite)
    old = np.load(ROOT / 'results/ablation/evaluation.npz')
    cohorts = {'original_48k': old['source'], 'all_heldout': xyz[held_full],
               'translucent_heldout': xyz[held_any & ~keep]}
    # The original cohort must be exactly the stride-10 subset of the full one.
    assert np.isin(old['source_indices'], ids[held_full]).all()
    assert set(old['source_indices'] % 10) == {0}

    accounts, runs, rows = {'full': account_full}, [], []
    for protocol in PROTOCOLS:
        started = time.perf_counter()
        p_xyz, p_ids, _, _, p_keep, account = load_records(vertices, protocol['stride'])
        fit_mask, held_mask = split_fit_heldout(p_xyz, p_keep)
        train = p_xyz[fit_mask]
        load_s = time.perf_counter() - started
        accounts[protocol['name']] = {**account, 'fit_records': int(fit_mask.sum()), 'heldout_records': int(held_mask.sum())}
        if protocol['name'] == 'stride10':
            np.testing.assert_array_equal(p_ids[held_mask], old['source_indices'])
        for seed in SEEDS:
            t0 = time.perf_counter()
            pca_source = voxel(train, .06)
            pool = pca_hypotheses(pca_source, coarse)
            fit = pick(voxel(train, .025), protocol['budget'], seed, protocol['selection'])
            rank = pick(pca_source, 4096, seed, protocol.get('rank_selection', protocol['selection']))
            initial = [scores(T, rank, rank_tree, [], 0.)['geometry'] for T in pool]
            start = int(np.argmin(initial))
            prep_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            T, coarse_T, trace = refine(fit, coarse, pool[start], .75, ITERATIONS, fine)
            icp_s = time.perf_counter() - t1
            folder = OUT / protocol['name'] / str(seed)
            folder.mkdir(parents=True)
            np.savetxt(folder / 'T_local.txt', T, fmt='%.15g')
            global_T = T.copy(); global_T[:3, 3] += ORIGIN
            np.savetxt(folder / 'T_global.txt', global_T, fmt='%.15g')
            np.savez_compressed(folder / 'fit_points.npz', fit=fit)

            t2 = time.perf_counter()
            full_point = las_tree.query(apply(cohorts['all_heldout'], T), workers=-1)[0]
            eval_full_s = time.perf_counter() - t2
            metrics = {}
            for cohort, points in cohorts.items():
                point, covered, plane, supported = evaluate_pose(T, points, las_tree, las_xy_tree, surface)
                if cohort == 'all_heldout':
                    np.testing.assert_allclose(point, full_point)
                    np.savez_compressed(folder / 'all_heldout_errors.npz', point=point.astype(np.float32),
                                        plane=plane.astype(np.float32), covered=covered)
                metrics[cohort] = {'point': measures(point), 'covered': measures(point[covered]),
                                   'covered_fraction': float(covered.mean()),
                                   'cell_balanced': cell_balanced(point, points, BALANCE_CELL),
                                   'point_on_surface_supported': measures(point[supported]),
                                   'plane': measures(plane[supported]),
                                   'surface_supported_fraction': float(supported.mean())}
            record = {'protocol': protocol['name'], 'seed': seed, 'start': start, 'matrix': T.tolist(),
                      'parts': matrix_parts(T), 'convergence': convergence_summary(trace), 'trace': trace,
                      'fit_points': len(fit), 'fit_cells': int(len(np.unique(np.floor(fit[:, :2] / CELL), axis=0))),
                      'seconds': {'load_split': load_s, 'prep_pca_rank': prep_s, 'icp': icp_s,
                                  'eval_all_heldout_nearest': eval_full_s,
                                  'pose_total': load_s + prep_s + icp_s},
                      'metrics': metrics}
            if protocol['name'] == 'stride10':
                previous = json.loads((ROOT / f'results/ablation/iteration_budget_200/{seed}/result.json').read_text())
                np.testing.assert_allclose(T, previous['matrix'], rtol=0, atol=1e-6)
                assert abs(metrics['original_48k']['point']['median_m'] - previous['metrics']['median_m']) < 1e-6
                record['reproduces_archived_200_iteration_pose'] = True
            (folder / 'result.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
            runs.append(record)
            m = metrics
            rows.append({'protocol': protocol['name'], 'seed': seed, 'start': start, 'fit_cells': record['fit_cells'],
                         'converged': record['convergence']['terminal_converged'], 'iterations': record['convergence']['total_iterations'],
                         'orig48k_median_m': m['original_48k']['point']['median_m'], 'orig48k_p90_m': m['original_48k']['point']['p90_m'],
                         'all_median_m': m['all_heldout']['point']['median_m'], 'all_p90_m': m['all_heldout']['point']['p90_m'],
                         'all_rmse_m': m['all_heldout']['point']['rmse_m'],
                         'covered_median_m': m['all_heldout']['covered']['median_m'], 'covered_rmse_m': m['all_heldout']['covered']['rmse_m'],
                         'cell_balanced_median_m': m['all_heldout']['cell_balanced']['median_m'],
                         'plane_median_m': m['all_heldout']['plane']['median_m'], 'plane_p90_m': m['all_heldout']['plane']['p90_m'],
                         'surface_supported': m['all_heldout']['surface_supported_fraction'],
                         'translucent_median_m': m['translucent_heldout']['point']['median_m'],
                         'icp_s': icp_s, 'pose_total_s': record['seconds']['pose_total'], 'eval_all_s': eval_full_s})
            print(protocol['name'], seed, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)

    (OUT / 'accounts.json').write_text(json.dumps({**accounts, 'cohort_sizes': {k: len(v) for k, v in cohorts.items()}}, indent=2) + '\n')
    (OUT / 'results.json').write_text(json.dumps(runs, indent=2, allow_nan=False) + '\n')
    write_csv(OUT / 'runs.csv', rows)
    for name, digest in json.loads((OUT / 'protocol.json').read_text())['input_sha256'].items():
        assert file_hash(ROOT / name) == digest


def table(headers, rows):
    head = ''.join(f'<th>{escape(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(c))}</td>' for c in r) + '</tr>' for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def cm(x):
    return f'{100 * x:.2f}'


def figures(runs, accounts):
    names = [p['name'] for p in PROTOCOLS]
    mean = lambda f: [np.mean([f(r) for r in runs if r['protocol'] == n]) for n in names]
    colors = ['#8a9ba8', '#4c7a9e', '#b5651d', '#c48a3a', '#1f6f5c']
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cohorts = [('Original 48k', lambda r: r['metrics']['original_48k']['point']['median_m']),
               ('All held-out', lambda r: r['metrics']['all_heldout']['point']['median_m']),
               ('Cell-balanced', lambda r: r['metrics']['all_heldout']['cell_balanced']['median_m']),
               ('Point-to-plane', lambda r: r['metrics']['all_heldout']['plane']['median_m'])]
    width = .16
    for i, n in enumerate(names):
        values = [100 * np.mean([f(r) for r in runs if r['protocol'] == n]) for _, f in cohorts]
        bars = ax.bar(np.arange(len(cohorts)) + (i - 2) * width, values, width, label=LABELS[n], color=colors[i])
        ax.bar_label(bars, fmt='%.1f', fontsize=7, padding=2)
    ax.set_xticks(range(len(cohorts)), [c for c, _ in cohorts]); ax.set_ylabel('Median distance, cm (log scale, mean of 3 seeds)')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper left'); ax.set_yscale('log')
    fig.tight_layout(); fig.savefig(OUT / 'medians.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, n in zip(axes, ['stride10', 'full_spatial']):
        fit = np.load(OUT / n / '29' / 'fit_points.npz')['fit']
        ax.scatter(fit[:, 0], fit[:, 1], s=.6, c=colors[names.index(n)], alpha=.5, linewidths=0)
        ax.set_title(f'{LABELS[n]}: {len(fit):,} fit points', fontsize=10); ax.set_aspect('equal'); ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'fit_coverage.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    parts = [('Load + split', 'load_split'), ('Prepare + PCA', 'prep_pca_rank'), ('ICP', 'icp')]
    bottom = np.zeros(len(names))
    for (label, key), color in zip(parts, ['#c9d3da', '#8a9ba8', '#1f6f5c']):
        values = np.array(mean(lambda r: r['seconds'][key]))
        ax.barh([LABELS[n] for n in names], values, left=bottom, color=color, label=label); bottom += values
    for y, v in enumerate(bottom):
        ax.text(v + .3, y, f'{v:.1f} s', va='center', fontsize=8)
    ax.set_xlabel('Seconds per pose (mean of 3 seeds, Apple M2 Pro)'); ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False); ax.legend(fontsize=8, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig(OUT / 'timing.png', dpi=160); plt.close(fig)

    errors = np.load(OUT / 'full_spatial' / '29' / 'all_heldout_errors.npz')
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bins = np.logspace(-3, 1.5, 80)
    ax.hist(errors['point'], bins, histtype='step', lw=1.5, color='#4c7a9e', label='Center to nearest LAS point')
    ax.hist(errors['plane'][np.isfinite(errors['plane'])], bins, histtype='step', lw=1.5, color='#b5651d', label='Center to local LAS plane (supported)')
    ax.set_xscale('log'); ax.set_xlabel('Distance, m'); ax.set_ylabel('Held-out centers')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'distance_types.png', dpi=160); plt.close(fig)


def report():
    runs = json.loads((OUT / 'results.json').read_text())
    accounts = json.loads((OUT / 'accounts.json').read_text())
    figures(runs, accounts)
    names = [p['name'] for p in PROTOCOLS]
    by = {n: [r for r in runs if r['protocol'] == n] for n in names}
    avg = lambda n, f: float(np.mean([f(r) for r in by[n]]))
    full = accounts['full']; sizes = accounts['cohort_sizes']

    exclusion = table(['', 'Records'], [
        ['PLY records', f"{full['records_considered']:,}"],
        ['Non-finite coordinates or opacity', f"{full['nonfinite_coordinates_or_opacity']:,}"],
        [f"Excluded by opacity rule {full['opacity_rule']}", f"{full['excluded_by_opacity']:,} ({100 * full['excluded_by_opacity'] / full['records_considered']:.1f}%)"],
        ['… of which alpha ≤ 0.05 (nearly transparent)', f"{full['excluded_alpha_at_most_005']:,}"],
        ['… of which 0.05 < alpha ≤ 0.5 (translucent)', f"{full['excluded_alpha_005_to_rule']:,}"],
        ['Kept', f"{full['kept']:,}"],
        ['Held-out centers, original stride-10 cohort', f"{sizes['original_48k']:,}"],
        ['Held-out centers, complete cohort', f"{sizes['all_heldout']:,}"],
        ['Held-out centers excluded by the opacity rule (reported separately)', f"{sizes['translucent_heldout']:,}"]])

    accuracy = table(['Protocol', 'PCA start', 'Scale', 'Fit cells', 'Original 48k median', 'All held-out median', 'All held-out P90', 'Cell-balanced median', 'Covered median', 'Point-to-plane median', 'Converged'], [
        [LABELS[n], '/'.join(str(r['start']) for r in by[n]), f"{avg(n, lambda r: r['parts']['scale']):.1f}", f"{avg(n, lambda r: r['fit_cells']):.0f}",
         cm(avg(n, lambda r: r['metrics']['original_48k']['point']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['all_heldout']['point']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['all_heldout']['point']['p90_m'])),
         cm(avg(n, lambda r: r['metrics']['all_heldout']['cell_balanced']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['all_heldout']['covered']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['all_heldout']['plane']['median_m'])),
         f"{sum(bool(r['convergence']['terminal_converged']) for r in by[n])}/3"] for n in names])

    per_seed = table(['Protocol', 'Seed', 'All held-out median, cm', 'P90, cm', 'RMSE, m', 'Covered RMSE, m', 'ICP iterations', 'ICP s'], [
        [LABELS[r['protocol']], r['seed'], cm(r['metrics']['all_heldout']['point']['median_m']),
         cm(r['metrics']['all_heldout']['point']['p90_m']), f"{r['metrics']['all_heldout']['point']['rmse_m']:.2f}",
         f"{r['metrics']['all_heldout']['covered']['rmse_m']:.2f}", r['convergence']['total_iterations'], f"{r['seconds']['icp']:.1f}"] for r in runs])

    timing = table(['Protocol', 'Load + split, s', 'Prepare + PCA, s', 'ICP, s', 'Pose total, s', 'Evaluate all held-out, s'], [
        [LABELS[n]] + [f"{avg(n, lambda r, k=k: r['seconds'][k]):.1f}" for k in ['load_split', 'prep_pca_rank', 'icp', 'pose_total', 'eval_all_heldout_nearest']] for n in names])

    surface = by['full_spatial'][1]['metrics']['all_heldout']
    translucent = table(['Protocol', 'Kept held-out median, cm', 'Opacity-excluded held-out median, cm', 'Opacity-excluded P90, cm'], [
        [LABELS[n], cm(avg(n, lambda r: r['metrics']['all_heldout']['point']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['translucent_heldout']['point']['median_m'])),
         cm(avg(n, lambda r: r['metrics']['translucent_heldout']['point']['p90_m']))] for n in names])

    base, new = 'stride10', 'full_spatial'
    d_all = 100 * (avg(new, lambda r: r['metrics']['all_heldout']['point']['median_m']) - avg(base, lambda r: r['metrics']['all_heldout']['point']['median_m']))
    d_48 = 100 * (avg(base, lambda r: r['metrics']['all_heldout']['point']['median_m']) - avg(base, lambda r: r['metrics']['original_48k']['point']['median_m']))

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sampling Protocol Study</title>
<style>:root{{--ink:#19323c;--muted:#5b6b73;--line:#d6dde1;--bg:#fbfcfc;--accent:#1f6f5c}}
body{{max-width:980px;margin:40px auto;padding:0 18px;font:16px/1.55 system-ui,-apple-system,sans-serif;color:var(--ink);background:var(--bg)}}
h1{{font-size:1.9rem;margin-bottom:.2em}}h2{{margin-top:2.2em;border-top:1px solid var(--line);padding-top:1em}}
.lede{{color:var(--muted)}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;min-width:100%;font-size:.92rem}}
td,th{{padding:.45em .7em;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:#eef2f3}}
img{{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}}
.note{{border-left:3px solid var(--accent);padding:.4em 1em;background:#eef5f2}}code{{background:#eef2f3;padding:0 .3em;border-radius:3px}}
@media (prefers-color-scheme:dark){{:root{{--ink:#dce6ea;--muted:#9fb0b8;--line:#334047;--bg:#111a1e}}th,code{{background:#1b262b}}.note{{background:#16261f}}img{{background:#fff}}}}</style></head><body>
<h1>Sampling protocol study — 0929</h1>
<p class="lede">Does choosing fit and evaluation centers by every-tenth record, instead of by spatial cells on the complete record set, change PCA + ICP results? Same pose pipeline (200 iterations per gate), same held-out tiles, seeds 17 / 29 / 43.</p>

<h2>1. Which centers are used</h2>
<p>No center has invalid coordinates. The opacity rule is the material exclusion: PLY stores opacity as a logit, so the former “positive opacity” filter actually keeps only Gaussians with <strong>alpha &gt; 0.5</strong>. It is retained here so results stay comparable, and the excluded held-out centers are evaluated separately in section 5.</p>
{exclusion}

<h2>2. Accuracy by protocol</h2>
<p>Values are means over three seeds, in centimetres. Every protocol is evaluated on the same held-out tiles, which none of them fit on.</p>
{accuracy}
<p><img src="medians.png" alt="Median distance by protocol and evaluation cohort"></p>
<p class="note">The original 48,081-center cohort is an every-tenth subset of the complete held-out cohort. For the original protocol, moving from that subset to all {sizes['all_heldout']:,} held-out centers changes the median by {d_48:+.2f} cm. Switching the fit protocol to spatial cells changes the complete-cohort median by {d_all:+.2f} cm.</p>
{per_seed}

<h2>3. Where fit points come from</h2>
<p>Seed 29. Every-tenth records follow the reconstruction density, so dense areas dominate. Spatial selection gives each occupied cell ({CELL} source units, about 6 m) an equal quota before any cell receives a second point.</p>
<p><img src="fit_coverage.png" alt="Fit point locations for both protocols"></p>

<h2>4. What the distance measures</h2>
<p>The main metric is the distance from a <em>Gaussian center</em> to the <em>nearest LAS return</em>. It is not a pure registration error. It also depends on where 3DGS places the center — inside or behind a surface, floating, or in an area the LAS never scanned — and on how densely the LAS samples that surface: between sparse returns, a perfectly registered center can still be tens of centimetres from the nearest point.</p>
<p>Two complementary views are therefore reported. <strong>Covered</strong> keeps centers within 1 m horizontally of any LAS return. <strong>Point-to-plane</strong> measures the distance to the local LAS surface (0.2 m voxels, normals from a 1 m neighbourhood) for centers with a surface within 1 m; for full_spatial seed 29 that is {100 * surface['surface_supported_fraction']:.1f}% of held-out centers. Point-to-plane removes the sampling-gap component but is undefined away from surfaces and unreliable on edges and vegetation, where normals are poorly defined.</p>
<p><img src="distance_types.png" alt="Distributions of nearest-point and point-to-plane distances"></p>

<h2>5. Centers excluded by the opacity rule</h2>
<p>Same poses, evaluated on held-out centers with alpha ≤ 0.5. They were never used for fitting under any protocol.</p>
{translucent}

<h2>6. Time</h2>
<p>Seconds per pose on Apple M2 Pro, excluding evaluation. Loading reads the same memory-mapped PLY in every protocol.</p>
{timing}
<p><img src="timing.png" alt="Time per pose by protocol"></p>

<h2>Checks and limits</h2>
<ul><li>The original protocol reproduces the archived 200-iteration matrices for all three seeds (absolute tolerance 1e-6) and the archived 48,081-center medians.</li>
<li>The original held-out cohort is verified to be exactly the every-tenth subset of the complete held-out cohort. Input file hashes are unchanged after the run.</li>
<li>One capture, three seeds. LAS is reference geometry, not independent survey truth.</li></ul>
<p>Matrices: <code>results/sampling_study_0929/&lt;protocol&gt;/&lt;seed&gt;/T_local.txt</code> and <code>T_global.txt</code>. Per-run data: <code>runs.csv</code>, <code>results.json</code>.</p>
</body></html>"""
    (OUT / 'inspection.html').write_text(html)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if not args.report_only:
        run()
    report()

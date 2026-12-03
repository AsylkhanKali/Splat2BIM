"""Compare late semantic correspondences against the frozen 0929 200-step control."""
import argparse
import json
from pathlib import Path

from matplotlib.path import Path as Polygon
import numpy as np
from scipy.spatial import cKDTree

from project_data import ROOT, ORIGIN, file_hash, write_csv
from registration_ablation import apply, fine_cloud, matrix_parts, measures, sample, voxel
from run_registration_ablation import load_data
from semantic_icp import CONFIDENCE, EXTRA_DISTANCE_M, K, correspondences, plane_gates, transfer_labels

BASE = ROOT/'results/ablation'
SEEDS = (17, 29, 43)
ARMS = {'baseline': ('nearest', False), 'geometry_k': ('geometry_k', False),
        'compatible': ('semantic', False), 'compatible_shuffled': ('semantic', True),
        'soft_conflict': ('soft_conflict', False), 'soft_conflict_shuffled': ('soft_conflict', True)}
PROTOCOL = {
    'date': '0929', 'seeds': SEEDS, 'arms': ARMS, 'cap_per_gate': 200, 'trim': .75,
    'training': 'Original 10000 fitting voxels per seed. Reuse frozen geometric point-to-point matrix. Replay fine gates 18, 9, 4 m once, then branch at 2 and 1 m.',
    'labels': 'Closest visible observation, including unknowns. Maximum transfer distance .0125 source units or .3 LAS metres (half the voxel side).',
    'confidence': CONFIDENCE, 'k': K, 'extra_distance_m': EXTRA_DISTANCE_M,
    'rule': 'Only known mismatches involving built. Prefer the closest matching class within the original gate, trim and extra distance. Otherwise keep original.',
    'soft_rule': 'Keep the nearest pair. Halve its squared-residual weight for a known built conflict. Keep the existing robust geometric weight.',
    'shuffle': 'Permute known source classes among known fitting points per seed, preserving class counts and coverage. Identical shuffle for both placebo arms.',
    'diagnostic': 'Training pairs at archived final baseline and common branch start. Baseline audit motivated soft weighting before any new evaluation.',
    'model_selection': 'One fixed setting per hypothesis, chosen before scoring. No tuning sweep. Spatially held-out source IDs identical to the frozen study.',
    'primary': 'Mean paired difference in per-seed full-cohort median nearest-LAS distance, new minus baseline.',
    'rollout': 'All three medians lower, mean gain >= 2 mm, mean P90 worsening <= 2 mm, no fewer terminal convergences, beats matched shuffled mean median and upper paired block-bootstrap bound < 0.',
    'uncertainty': '1000 paired resamples of spatial blocks of side 1.6 source units; same block multiplicities for all arms and seeds. Recompute pooled point medians per seed. Seeds share one capture.',
    'regions': 'Same held-out point IDs in each arm. Select by frozen seed-17 baseline coordinates and existing roof/bank polygons and heights. Descriptive control.',
    'limits': 'Historical capture and cohort previously explored. Semantic labels are predicted from top views; footprints and nearby tiles can overlap. LAS is the reference.',
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def archive(seed):
    return BASE/'iteration_budget_200'/str(seed)/'result.json'


def regional_masks(evaluation):
    matrix = np.array(json.loads(archive(17).read_text())['matrix'])
    position = apply(evaluation, matrix)
    regions = json.loads((ROOT/'results/static_structures/manifest.json').read_text())['regions']
    masks = {}
    for region in regions:
        lo, hi = region['z_range']
        masks[region['id']] = (Polygon(region['polygon']).contains_points(position[:, :2]) &
                               (position[:, 2] >= lo) & (position[:, 2] <= hi))
    return masks


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    inputs = json.loads((BASE/'protocol.json').read_text())['input_sha256']
    for name, expected in inputs.items():
        if file_hash(ROOT/name) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    references = [archive(s) for s in SEEDS] + [BASE/'evaluation.npz', ROOT/'results/static_structures/manifest.json',
                 Path(__file__).resolve(), ROOT/'scripts/semantic_icp.py', ROOT/'scripts/registration_ablation.py',
                 ROOT/'scripts/run_registration_ablation.py']
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in references}
    write_json(out/'protocol.json', dict(PROTOCOL, inputs=inputs, references=hashes))
    train, evaluation, train_ids, ids, _, las, source_pred, target_pred = load_data()
    with np.load(BASE/'evaluation.npz') as frozen:
        np.testing.assert_array_equal(ids, frozen['source_indices'])
        np.testing.assert_array_equal(evaluation, frozen['source'])
        np.testing.assert_array_equal(train_ids, frozen['fit_indices'])
    assert len(ids) == 48081 and not np.intersect1d(ids, train_ids).size
    fit_pool = voxel(train, .025)
    points, normals = fine_cloud(las, .6)
    tree = cKDTree(points)
    target_labels, target_obs = transfer_labels(points, target_pred, .3)
    full_tree = cKDTree(las)
    regions = regional_masks(evaluation)
    rows, review = [], []
    for seed in SEEDS:
        reference = json.loads(archive(seed).read_text())
        coarse = np.array(reference['candidates'][0]['coarse_matrix'])
        fit = sample(fit_pool, 10000, seed)
        labels, source_obs = transfer_labels(fit, source_pred, .0125)
        shuffled = labels.copy()
        known = labels != 0
        shuffled[known] = np.random.default_rng(seed).permutation(labels[known])
        common, early_trace = plane_gates(fit, points, normals, tree, coarse, [18., 9., 4.], labels, target_labels, 'nearest')
        diagnostics = {}
        for stage, transform, gate in [('branch_start', common, 2.), ('archived_final', np.array(reference['matrix']), 1.)]:
            moved = apply(fit, transform)
            kept, first, _, _ = correspondences(moved, tree, gate, labels, target_labels, 'nearest')
            _, _, counts, examples = correspondences(moved, tree, gate, labels, target_labels, 'semantic')
            diagnostics[stage] = counts
            if seed == 17:
                conflict = (labels[kept] != 0) & (target_labels[first] != 0) & (labels[kept] != target_labels[first]) & ((labels[kept] == 1) | (target_labels[first] == 1))
                switched = {int(i):int(new) for i, _, new in examples}
                eligible = np.flatnonzero(conflict)
                for j in eligible[np.linspace(0, len(eligible)-1, min(4, len(eligible)), dtype=int)]:
                    i, target_id = int(kept[j]), int(first[j])
                    review.append(dict(stage=stage, source_index=int(source_obs[i]), target_index=int(target_obs[target_id]),
                                       source_class=int(labels[i]), target_class=int(target_labels[target_id]),
                                       distance_m=float(np.linalg.norm(moved[i]-points[target_id])), switched=i in switched))
        print('Training diagnostic', seed, diagnostics, flush=True)
        for arm, (mode, shuffle) in ARMS.items():
            transform, trace = plane_gates(fit, points, normals, tree, common, [2., 1.],
                                           shuffled if shuffle else labels, target_labels, mode)
            matrix_parts(transform)
            distance = full_tree.query(apply(evaluation, transform), workers=2)[0]
            if arm in ('baseline','geometry_k'):
                np.testing.assert_allclose(transform, reference['matrix'], rtol=0, atol=1e-7)
                with np.load(archive(seed).parent/'errors.npz') as frozen:
                    np.testing.assert_allclose(distance, frozen['distance_m'], rtol=0, atol=1e-6)
            folder = out/arm/str(seed)
            folder.mkdir(parents=True)
            metrics = measures(distance)
            global_matrix = transform.copy()
            global_matrix[:3, 3] += ORIGIN
            np.savetxt(folder/'T_local.txt', transform, fmt='%.17g')
            np.savetxt(folder/'T_global.txt', global_matrix, fmt='%.17g')
            np.savez_compressed(folder/'errors.npz', distance_m=distance)
            summaries = {name: measures(distance[mask]) for name, mask in regions.items() if mask.any()}
            write_json(folder/'result.json', dict(seed=seed, arm=arm, metrics=metrics, regions=summaries,
                       common_start=common.tolist(), common_trace=early_trace, trace=trace, training_diagnostic=diagnostics))
            rows.append(dict(seed=seed, arm=arm, **metrics, converged=trace[-1]['converged']))
            print(arm, seed, metrics['median_m'], metrics['p90_m'], trace[-1]['converged'], flush=True)
    write_csv(out/'metrics.csv', rows)
    write_json(out/'pair_examples.json', review)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results/semantic_icp_0929')
    main(parser.parse_args().out)

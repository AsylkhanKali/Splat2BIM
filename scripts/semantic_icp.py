"""Late ICP with a bounded preference for compatible building correspondences."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from registration_ablation import apply

CONFIDENCE = .6
K = 8
EXTRA_DISTANCE_M = .15


def transfer_labels(points, predictions, radius):
    # The closest observation can itself be unknown. Skipping it would extend
    # confident classes behind visible faces or into holes in the predictions.
    distance, observed = cKDTree(predictions['points']).query(points)
    valid = (distance <= radius) & (predictions['confidence'][observed] >= CONFIDENCE)
    labels = np.where(valid, predictions['labels'][observed], 0)
    return labels, observed


def correspondences(moved, tree, gate, source_labels, target_labels, mode):
    distance, index = tree.query(moved, workers=2, distance_upper_bound=gate)
    cut = np.quantile(np.minimum(distance, gate), .75)
    kept = np.flatnonzero((distance < gate) & (distance <= cut))
    selected = index[kept].copy()
    src = source_labels[kept]
    dst = target_labels[selected]
    both = (src != 0) & (dst != 0)
    conflict = both & (src != dst) & ((src == 1) | (dst == 1))
    rows = np.flatnonzero(conflict)
    examples = np.empty((0, 3), dtype=int)
    if mode in ('geometry_k', 'semantic') and len(rows):
        queries = kept[rows]
        d, ids = tree.query(moved[queries], k=K, distance_upper_bound=gate)
        safe = np.minimum(ids, len(target_labels) - 1)
        allowed = ((d < gate) & (d <= cut) &
                   (d <= distance[queries, None] + EXTRA_DISTANCE_M))
        if mode != 'geometry_k':
            allowed &= target_labels[safe] == src[rows, None]
        valid = allowed.any(axis=1)
        chosen = ids[valid, np.argmax(allowed[valid], axis=1)]
        # Preserve the original 1-NN in geometric ties.
        if mode == 'geometry_k':
            chosen = np.where(d[valid, 0] == distance[queries[valid]], selected[rows[valid]], chosen)
        changed_rows = rows[valid][chosen != selected[rows[valid]]]
        before = selected[changed_rows].copy()
        selected[rows[valid]] = chosen
        examples = np.column_stack((kept[changed_rows], before, selected[changed_rows]))
    counts = dict(pairs=len(kept), both_known=int(both.sum()), built_conflicts=len(rows),
                  switches=len(examples))
    return kept, selected, counts, examples


def plane_gates(fit, points, normals, tree, initial, gates, source_labels, target_labels, mode):
    transform = initial.copy()
    trace = []
    for gate in gates:
        switches = set()
        switched_observations = 0
        for iteration in range(200):
            moved = apply(fit, transform)
            kept, selected, counts, examples = correspondences(
                moved, tree, gate, source_labels, target_labels, mode)
            if len(kept) < 100:
                raise ValueError('Insufficient point-to-plane correspondences')
            switches.update(examples[:, 0].tolist())
            switched_observations += len(examples)
            p, q, n = moved[kept], points[selected], normals[selected]
            residual = np.sum((p-q)*n, axis=1)
            w = np.sqrt(np.minimum(1, .25/np.maximum(abs(residual), 1e-9)))
            if mode == 'soft_conflict':
                a, b = source_labels[kept], target_labels[selected]
                conflict = (a != 0) & (b != 0) & (a != b) & ((a == 1) | (b == 1))
                w[conflict] *= np.sqrt(.5)
            jacobian = np.c_[np.cross(p, n), n, np.sum(p*n, axis=1)]
            step = np.linalg.lstsq(jacobian*w[:, None], -residual*w, rcond=None)[0]
            step /= max(1, np.linalg.norm(step[:3])/.08, abs(step[6])/.05, np.linalg.norm(step[3:6])/5)
            delta = np.eye(4)
            delta[:3, :3] = np.exp(step[6])*Rotation.from_rotvec(step[:3]).as_matrix()
            delta[:3, 3] = step[3:6]
            transform = delta @ transform
            update = float(np.linalg.norm(step))
            if update < 1e-6:
                break
        trace.append(dict(gate_m=gate, iterations=iteration+1, terminal_update=update,
                          converged=update < 1e-6, last_pairs=counts,
                          distinct_switched_fit_points=len(switches),
                          switched_observations=switched_observations))
    return transform, trace

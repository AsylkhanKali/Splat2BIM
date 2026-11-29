"""Sampling and evaluation helpers for the 0929 sampling-protocol study.

The original ablation took every tenth PLY record before splitting fit and
held-out tiles. These helpers split the complete record set first, select fit
points with an equal quota per spatial cell, and report evaluation metrics that
expose the limits of a center-to-nearest-LAS distance.
"""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from registration_ablation import apply, held_tiles


def cell_keys(points, cell):
    """Integer id of the XY cell containing each point; cell is in input units."""
    return np.unique(np.floor(points[:, :2] / cell).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def spatial_sample(points, budget, cell, seed):
    """Select up to budget points, taking them round-robin across XY cells.

    Every occupied cell first gives one random point, then a second, and so on.
    Sparse areas therefore stay represented instead of being drowned out by
    dense ones, which a random or every-n-th selection reproduces.
    """
    return points[stratified_indices(cell_keys(points, cell), budget, seed)]


def normal_bins(normals, polar_bins=6, azimuth_bins=6):
    """Bin unoriented normals by direction (Rusinkiewicz & Levoy, 2001).

    A normal and its negation constrain ICP identically, so azimuth is taken
    modulo 180 degrees; this keeps near-horizontal normals stable under noise.
    """
    n = normals * np.where(normals[:, 2:3] < 0, -1, 1)
    polar = np.minimum((np.arccos(np.clip(n[:, 2], -1, 1)) / (np.pi / 2) * polar_bins).astype(int), polar_bins - 1)
    azimuth = (np.mod(np.arctan2(n[:, 1], n[:, 0]), np.pi) / np.pi * azimuth_bins).astype(int) % azimuth_bins
    # Near-vertical normals share one bin regardless of azimuth.
    return np.where(polar == 0, 0, 1 + (polar - 1) * azimuth_bins + azimuth)


def stratified_indices(key, budget, seed):
    """Indices of up to budget items, round-robin over the groups in key."""
    if len(key) <= budget:
        return np.arange(len(key))
    rng = np.random.default_rng(seed)
    priority = rng.random(len(key))
    # Sort by cell, then by random priority, and rank points inside each cell.
    order = np.lexsort((priority, key))
    sorted_key = key[order]
    first = np.r_[0, np.flatnonzero(np.diff(sorted_key)) + 1]
    rank = np.empty(len(key), np.int64)
    rank[order] = np.arange(len(key)) - np.repeat(first, np.diff(np.r_[first, len(key)]))
    # Take all rank-0 points, then rank-1, ...; random priority breaks ties.
    return np.sort(np.lexsort((priority, rank))[:budget])


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, q * cumulative[-1])])


def cell_balanced(distances, points, cell):
    """Metrics where every occupied XY cell has equal total weight."""
    key = cell_keys(points, cell)
    counts = np.bincount(key)
    weights = 1.0 / counts[key]
    return {'cells': int(len(counts)),
            'median_m': weighted_quantile(distances, weights, .5),
            'p90_m': weighted_quantile(distances, weights, .9)}


def load_records(vertices, stride=1, opacity_logit_min=0.0):
    """Return PLY centers, indices and an explicit exclusion account.

    PLY opacity is stored as a logit, so logit > 0 means alpha > 0.5. Rejected
    records are counted by reason, never silently dropped.
    """
    ids = np.arange(0, len(vertices), stride)
    v = vertices[ids]
    xyz = np.c_[v['x'], v['y'], v['z']].astype(float)
    logit = np.asarray(v['opacity'], float)
    finite = np.isfinite(xyz).all(1) & np.isfinite(logit)
    opaque = finite & (logit > opacity_logit_min)
    alpha_floor = float(1 / (1 + np.exp(-opacity_logit_min)))
    translucent = finite & ~opaque
    nearly_transparent = translucent & (logit <= np.log(.05 / .95))
    account = {'stride': stride, 'records_considered': int(len(ids)),
               'nonfinite_coordinates_or_opacity': int((~finite).sum()),
               'opacity_rule': f'logit > {opacity_logit_min:g} (alpha > {alpha_floor:.3f})',
               'excluded_by_opacity': int(translucent.sum()),
               'excluded_alpha_at_most_005': int(nearly_transparent.sum()),
               'excluded_alpha_005_to_rule': int((translucent & ~nearly_transparent).sum()),
               'kept': int(opaque.sum())}
    return xyz, ids, logit, finite, opaque, account


def split_fit_heldout(xyz, keep):
    """Held-out spatial tiles on the given records; fit crop uses training only."""
    _, held = held_tiles(xyz)
    held = held & keep
    train = keep & ~held
    lo, hi = np.quantile(xyz[train], [.005, .995], axis=0)
    fit = train & np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return fit, held


def surface_model(target, size=.2, radius=1., max_nn=30):
    """Voxelized LAS with local normals for point-to-surface distances."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    cloud = cloud.voxel_down_sample(size)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    points = np.asarray(cloud.points)
    return cKDTree(points), np.asarray(cloud.normals), points


def evaluate_pose(T, source, las_tree, las_xy_tree, surface, coverage_m=1., support_m=1.):
    """Nearest-point, coverage and point-to-plane distances for one pose."""
    moved = apply(source, T)
    point = las_tree.query(moved, workers=-1)[0]
    covered = las_xy_tree.query(moved[:, :2], workers=-1)[0] < coverage_m
    tree, normals, points = surface
    gap, index = tree.query(moved, workers=-1, distance_upper_bound=support_m)
    supported = np.isfinite(gap)
    plane = np.full(len(moved), np.nan)
    plane[supported] = np.abs(np.sum((moved[supported] - points[index[supported]]) * normals[index[supported]], axis=1))
    return point, covered, plane, supported

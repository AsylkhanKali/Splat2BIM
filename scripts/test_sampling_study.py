import unittest
import numpy as np
from scipy.spatial import cKDTree
from sampling_study import normal_bins, stratified_indices, spatial_sample, cell_balanced, weighted_quantile, load_records, split_fit_heldout, evaluate_pose, surface_model


class SamplingStudyTests(unittest.TestCase):
    def test_spatial_sample_keeps_sparse_cells(self):
        rng = np.random.default_rng(1)
        dense = rng.random((10000, 3)) * [1, 1, 1]                 # one cell
        sparse = rng.random((20, 3)) * [1, 1, 1] + [5, 5, 0]        # another cell
        points = np.r_[dense, sparse]
        chosen = spatial_sample(points, 40, 1., seed=3)
        self.assertEqual(len(chosen), 40)
        self.assertEqual(int((chosen[:, 0] > 4).sum()), 20)        # equal quota per cell
        self.assertEqual(len(np.unique(chosen, axis=0)), 40)        # no duplicates

    def test_spatial_sample_round_robin_and_repeatable(self):
        points = np.random.default_rng(2).random((5000, 3)) * [10, 10, 1]
        a = spatial_sample(points, 100, 1., seed=7)
        np.testing.assert_array_equal(a, spatial_sample(points, 100, 1., seed=7))
        counts = np.unique(np.floor(a[:, :2]).astype(int), axis=0, return_counts=True)[1]
        self.assertEqual(len(counts), 100)                          # 100 cells, one each
        self.assertEqual(len(spatial_sample(points[:50], 100, 1., 0)), 50)

    def test_cell_balanced_gives_cells_equal_weight(self):
        points = np.r_[np.zeros((99, 3)), np.full((1, 3), 5.)]
        distances = np.r_[np.zeros(99), np.ones(1)]
        self.assertEqual(np.median(distances), 0.)
        self.assertEqual(cell_balanced(distances, points, 1.)['p90_m'], 1.)
        self.assertEqual(weighted_quantile(np.array([1., 2, 3]), np.ones(3), .5), 2.)

    def test_load_records_accounts_for_exclusions(self):
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('opacity', 'f4')]
        v = np.array([(0, 0, 0, 1.), (1, 1, 1, -1.), (np.nan, 0, 0, 2.), (2, 2, 2, -5.)], dtype)
        _, ids, _, finite, keep, account = load_records(v)
        self.assertEqual(account['nonfinite_coordinates_or_opacity'], 1)
        self.assertEqual(account['excluded_by_opacity'], 2)
        self.assertEqual(account['excluded_alpha_at_most_005'], 1)  # logit -5 -> alpha 0.007
        self.assertEqual(account['kept'], 1)
        np.testing.assert_array_equal(keep, [True, False, False, False])

    def test_split_is_disjoint_and_stride_subset(self):
        xyz = np.random.default_rng(4).random((20000, 3)) * 4
        keep = np.ones(len(xyz), bool)
        fit, held = split_fit_heldout(xyz, keep)
        self.assertFalse((fit & held).any())
        sub = np.arange(0, len(xyz), 10)
        _, held_sub = split_fit_heldout(xyz[sub], keep[sub])
        np.testing.assert_array_equal(held_sub, held[sub])           # held tiles are positional

    def test_plane_distance_ignores_sampling_gaps(self):
        g = np.arange(0, 10, .5)
        plane = np.c_[np.repeat(g, len(g)), np.tile(g, len(g)), np.zeros(len(g) ** 2)]
        probe = np.array([[4.25, 4.25, .1]])                       # between returns, 10 cm above
        point, covered, distance, supported = evaluate_pose(np.eye(4), probe, cKDTree(plane), cKDTree(plane[:, :2]),
                                                            surface_model(plane, size=.01, radius=1.2))
        self.assertGreater(point[0], .3)
        self.assertAlmostEqual(distance[0], .1, places=6)
        self.assertTrue(covered[0] and supported[0])

    def test_normal_space_sampling_balances_orientations(self):
        rng = np.random.default_rng(6)
        normals = np.r_[np.tile([0, 0, 1.], (9000, 1)), np.tile([np.cos(.25), np.sin(.25), 0.], (500, 1)), np.tile([np.cos(2.), np.sin(2.), 0.], (500, 1))]
        bins = normal_bins(normals + rng.normal(scale=1e-3, size=normals.shape))
        self.assertEqual(len(np.unique(bins)), 3)
        self.assertEqual(normal_bins(np.array([[0, 0, -1.]]))[0], normal_bins(np.array([[0, 0, 1.]]))[0])
        chosen = stratified_indices(bins, 300, 1)
        self.assertEqual(np.bincount(np.unique(bins, return_inverse=True)[1][chosen]).tolist(), [100, 100, 100])


if __name__ == '__main__':
    unittest.main()

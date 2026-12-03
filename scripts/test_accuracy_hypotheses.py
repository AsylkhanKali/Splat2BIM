"""Numerical checks for the separate accuracy experiment, not the production code."""
import unittest
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from accuracy_hypotheses import representatives, balanced_sample, point_jacobian, centered_delta, plane_refine, local_geometry
from registration_ablation import apply
from semantic_icp import plane_gates


class AccuracyHypothesisTests(unittest.TestCase):
    def test_jacobian_against_finite_differences(self):
        points = np.random.default_rng(1).normal(size=(8,3))
        J = point_jacobian(points)
        for j in range(7):
            step = np.zeros(7);step[j] = 1e-7
            numerical = (apply(points, centered_delta(step,np.zeros(3)))-points)/1e-7
            np.testing.assert_allclose(J[:,:,j],numerical,atol=3e-7)

    def test_control_matches_existing_plane_solver(self):
        rng = np.random.default_rng(4)
        source = rng.normal(size=(1600,3))*[4,2,1]
        T = np.eye(4);T[:3,:3] = 1.002*Rotation.from_rotvec([.001,.002,-.001]).as_matrix();T[:3,3] = [.01,.02,-.01]
        target = apply(source,T)
        normals = rng.normal(size=source.shape);normals /= np.linalg.norm(normals,axis=1)[:,None]
        tree = cKDTree(target)
        expected,_ = plane_gates(source,target,normals,tree,np.eye(4),[1.],np.zeros(len(source),int),np.zeros(len(target),int),'nearest')
        actual,_ = plane_refine(source,(target,normals,np.ones(len(target)),tree),np.eye(4),{})
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
        np.testing.assert_allclose(actual,T,rtol=0,atol=1e-7)

    def test_rigid_update_preserves_scale(self):
        rng = np.random.default_rng(10)
        source = rng.normal(size=(1000,3))
        initial = np.eye(4);initial[:3,:3] *= 4
        target = apply(source,initial)+[.01,-.02,.03]
        normals = rng.normal(size=target.shape);normals /= np.linalg.norm(normals,axis=1)[:,None]
        actual,_ = plane_refine(source,(target,normals,np.ones(len(target)),cKDTree(target)),initial,{'rigid':True})
        self.assertAlmostEqual(np.cbrt(np.linalg.det(actual[:3,:3])),4.,places=10)
        np.testing.assert_allclose(apply(source,actual),target,atol=1e-7)

    def test_representatives_are_real_and_one_per_cell(self):
        points = np.random.default_rng(5).normal(size=(1000,3))
        selected = representatives(points,.4)
        self.assertTrue(np.all(cKDTree(points).query(selected)[0] == 0))
        keys = np.floor((points-points.min(0)+.2)/.4).astype(int)
        self.assertEqual(len(selected),len(np.unique(keys,axis=0)))

    def test_balancing_has_no_duplicate_samples(self):
        points = np.random.default_rng(6).normal(size=(1000,3))
        selected = balanced_sample(points,300,17)
        self.assertEqual(len(np.unique(selected,axis=0)),300)
        self.assertTrue(np.all(cKDTree(points).query(selected)[0] == 0))

    def test_plane_normal_and_quality(self):
        x,y = np.meshgrid(np.linspace(-2,2,30),np.linspace(-2,2,30))
        points = np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        normals,quality = local_geometry(points,(.5,1.,3.))
        np.testing.assert_allclose(abs(normals[:,2]),1.,atol=1e-10)
        self.assertTrue(np.all((quality>=0)&(quality<=1+1e-10)))


if __name__ == '__main__':
    unittest.main()

"""Known-pose integration checks for third-party registration adapters."""
import unittest
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from published_registration_methods import solve
from registration_ablation import apply


class PublishedMethodTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(22)
        self.x=rng.normal(size=(1000,3))*[3,2,1]+[110,-40,20]
        self.T=np.eye(4)
        self.T[:3,:3]=Rotation.from_rotvec([.004,-.006,.003]).as_matrix()
        self.T[:3,3]=[.02,-.03,.01]
        self.y=apply(self.x,self.T)
        self.n=rng.normal(size=self.x.shape)
        self.n/=np.linalg.norm(self.n,axis=1)[:,None]

    def test_author_native_adapters_preserve_origin_and_units(self):
        # The authors' native bridge and the small_gicp wheel ship different
        # OpenMP runtimes. Keep them in separate processes, just like real runs.
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'case.npz'
            np.savez(path,x=self.x,y=self.y,n=self.n)
            code='''import sys,numpy as np
from published_registration_methods import native_registration
from registration_ablation import apply
a=np.load(sys.argv[1])
for mode in [3,5,6,7]:
 T,_=native_registration(a['x'],a['y'],a['n'],mode)
 assert np.max(np.linalg.norm(apply(a['x'],T)-a['y'],axis=1))<.002
 np.testing.assert_allclose(np.linalg.det(T[:3,:3]),1.,atol=1e-8)
'''
            subprocess.run([sys.executable,'-B','-c',code,str(path)],cwd=Path(__file__).parent,check=True)

    def test_symmetric_api_source_to_target(self):
        self.y.flags.writeable=False;self.n.flags.writeable=False
        T,_=solve(self.x,self.n@self.T[:3,:3],self.y,self.n,self.y,{'kind':'symmetric'},'final')
        self.assertLess(np.max(np.linalg.norm(apply(self.x,T)-self.y,axis=1)),.002)

    def test_vgicp_direction_on_identical_shape(self):
        rng=np.random.default_rng(33)
        x=rng.normal(size=(1400,3))*[3,2,1];y=x+[.03,-.02,.01]
        n=np.tile([0.,0.,1.],(len(x),1))
        T,_=solve(x,n,y,n,y,{'kind':'vgicp','resolution':.5},'final')
        self.assertLess(np.median(np.linalg.norm(apply(x,T)-y,axis=1)),.002)

    def test_ndt_returns_finite_rigid_transform(self):
        # NDT fits local distributions, so sparse random samples need not return
        # exact point correspondences. This checks finite pose and useful direction.
        rng=np.random.default_rng(33)
        x=rng.normal(size=(1400,3))*[3,2,1];y=x+[.03,-.02,.01]
        n=np.tile([0.,0.,1.],(len(x),1))
        T,_=solve(x,n,y,n,y,{'kind':'ndt'},'final')
        self.assertTrue(np.isfinite(T).all())
        self.assertAlmostEqual(np.linalg.det(T[:3,:3]),1.,places=8)
        self.assertLess(np.median(np.linalg.norm(apply(x,T)-y,axis=1)),np.linalg.norm([.03,-.02,.01]))


if __name__=='__main__':
    unittest.main()

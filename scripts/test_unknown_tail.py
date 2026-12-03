import unittest
import numpy as np

from audit_unknown_tail import compare_patches, local_class, EMPTY, OFFSET, LAYER, UNRESOLVED
from dense_unknown_tail import companion_pairs


class TailDiagnostics(unittest.TestCase):
    def test_parallel_shift_requires_two_supported_bracketing_patches(self):
        x,y=np.meshgrid(np.linspace(-1,1,7),np.linspace(-1,1,7))
        plane=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        moved=plane+[0,0,1.5]
        self.assertTrue(compare_patches(np.array([0,0,1.5]),1.5,moved,plane)['compatible'])
        self.assertFalse(compare_patches(np.array([0,0,1.5]),1.5,moved[:5],plane)['compatible'])
        self.assertFalse(compare_patches(np.array([0,0,1.5]),1.5,moved,plane+[3,0,0])['compatible'])

    def test_coverage_precedes_offset_and_separates_sparse_columns(self):
        self.assertEqual(local_class(2.01,'below',True),EMPTY)
        self.assertEqual(local_class(2.,'below',True),OFFSET)
        self.assertEqual(local_class(.1,'below',False),LAYER)
        self.assertEqual(local_class(.1,'too few returns',False),UNRESOLVED)

    def test_companions_require_distinct_las_points_and_same_height_direction(self):
        points=np.array([[0,0,3],[.6,0,3],[.8,.2,3]],float)
        p=np.zeros(3);ids=np.arange(3)
        self.assertEqual(companion_pairs(p,'below',ids,np.zeros(3),ids,points,points),3)
        self.assertEqual(companion_pairs(p,'above',ids,np.zeros(3),ids,points,points),0)
        self.assertEqual(companion_pairs(p,'below',ids,np.zeros(3),np.zeros(3,int),points,points),0)
        self.assertEqual(companion_pairs(p,'below',ids,np.full(3,.5),ids,points,points),0)

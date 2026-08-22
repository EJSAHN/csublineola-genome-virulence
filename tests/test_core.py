import unittest
import numpy as np
import pandas as pd
from csub_snp_virulence.distance import pairwise_ibs_distance, virulence_hamming_distance
from csub_snp_virulence.io import HapMapData
from csub_snp_virulence.pipeline import _marker_masks, PRIMARY_MARKER_SET, REPORTED_COUNT_MARKER_SET, VALIDATION_MARKER_SET

class CoreDistanceTests(unittest.TestCase):
    def test_pairwise_ibs_distance(self):
        dosage=np.array([[0,1,2],[0,2,2],[2,1,np.nan]],dtype=float)
        d,o=pairwise_ibs_distance(dosage)
        self.assertAlmostEqual(d[0,1],1/6); self.assertEqual(o[0,1],3)
        self.assertAlmostEqual(d[0,2],0.5); self.assertEqual(o[0,2],2)
    def test_virulence_hamming_distance(self):
        y=np.array([[0,0,1],[0,1,1],[1,1,1]],dtype=int)
        d=virulence_hamming_distance(y)
        self.assertAlmostEqual(d[0,1],1/3); self.assertAlmostEqual(d[0,2],2/3)
    def test_marker_filters_use_strict_maf_and_literal_missing_rule(self):
        n=140
        maf=np.array([0.050,0.051,0.051,0.051])
        miss=np.array([0,13,15,2])
        markers=pd.DataFrame({'rs':['a','b','c','d']})
        h=HapMapData(markers,[str(i) for i in range(n)],np.empty((n,4)),miss,miss,maf)
        masks=_marker_masks(h,validate_expected=False)
        self.assertFalse(masks[PRIMARY_MARKER_SET][0])
        self.assertTrue(masks[PRIMARY_MARKER_SET][1])
        self.assertFalse(masks[PRIMARY_MARKER_SET][2])
        self.assertTrue(masks[REPORTED_COUNT_MARKER_SET][2])
        self.assertTrue(masks[VALIDATION_MARKER_SET][3])

if __name__=='__main__': unittest.main()

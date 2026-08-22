import tempfile, unittest
from pathlib import Path
from csub_snp_virulence.io import read_hapmap
from csub_snp_virulence.distance import pairwise_ibs_distance

class HapMapIntegrationTests(unittest.TestCase):
    def test_read_hapmap_and_compute_distance(self):
        header=['rs','alleles','chrom','pos','strand','assembly','center','protLSID','assayLSID','panelLSID','QCcode','A','B','No. of NN']
        rows=[['m1','A/G','s1','1','+','','','','','','','AA','AG','0'],['m2','C/T','s1','2','+','','','','','','','TT','CC','0']]
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'tiny.hmp.txt'; p.write_text('\t'.join(header)+'\n'+'\n'.join('\t'.join(r) for r in rows)+'\n')
            h=read_hapmap(p); d,o=pairwise_ibs_distance(h.dosage)
            self.assertEqual(len(h.markers),2); self.assertEqual(d.shape,(2,2)); self.assertEqual(o[0,1],2)
if __name__=='__main__': unittest.main()

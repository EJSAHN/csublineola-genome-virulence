import unittest

import numpy as np
import pandas as pd

from csub_snp_virulence.pipeline import _candidate_isolate_table


class CandidateOriginTests(unittest.TestCase):
    def test_replication_neighbour_is_within_origin(self):
        metadata = pd.DataFrame(
            {
                "isolate_id": ["GA_sel", "PR_sel", "TX_sel", "TX_cand", "PR_cand"],
                "origin": ["GA", "PR", "TX", "TX", "PR"],
            }
        )
        sample_ids = metadata["isolate_id"].tolist()
        selected = np.array([0, 1, 2], dtype=int)
        distance = np.zeros((5, 5), dtype=float)
        # TX_cand is globally closest to PR_sel but must use TX_sel for replication.
        distance[3, selected] = [0.40, 0.01, 0.12]
        distance[selected, 3] = distance[3, selected]
        # PR_cand is closest to PR_sel both globally and within origin.
        distance[4, selected] = [0.30, 0.05, 0.20]
        distance[selected, 4] = distance[4, selected]

        result = _candidate_isolate_table(metadata, sample_ids, selected, distance)
        tx = result.set_index("isolate_id").loc["TX_cand"]
        self.assertEqual(tx["nearest_any_phenotyped_isolate"], "PR_sel")
        self.assertAlmostEqual(tx["nearest_any_panel_distance"], 0.01)
        self.assertEqual(tx["nearest_within_origin_phenotyped_isolate"], "TX_sel")
        self.assertAlmostEqual(tx["nearest_within_origin_distance"], 0.12)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for haploid genotype auditing, distance calculation, QAP, PERMANOVA, and tie-aware kNN."""
from __future__ import annotations

import unittest
import numpy as np
from scipy import stats

from csub_snp_virulence.distance import (
    pairwise_haploid_distance,
    pairwise_legacy_diploid_distance,
    pcoa_with_eigen_accounting,
    virulence_hamming_distance,
)
from csub_snp_virulence.statistics import (
    knn_predict_tie_aware,
    majority_baseline,
    permanova_oneway,
    qap_matrix_correlation,
)


class TestHaploidPipelineCore(unittest.TestCase):
    def test_haploid_equals_diploid_when_no_mixed_calls(self) -> None:
        hap = np.array([
            [0.0, 1.0, np.nan, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, np.nan],
        ])
        dos = hap * 2.0
        d_h, o_h = pairwise_haploid_distance(hap)
        d_d, o_d = pairwise_legacy_diploid_distance(dos)
        np.testing.assert_allclose(d_h, d_d, atol=1e-12)
        np.testing.assert_array_equal(o_h, o_d)

    def test_mixed_calls_excluded_in_haploid_distance(self) -> None:
        # Isolate 0 vs 1: locus 0 matches (0,0), locus 1 mixed (NaN vs 0), locus 2 differs (1,0) => 1/2 = 0.5
        hap = np.array([
            [0.0, np.nan, 1.0],
            [0.0, 0.0, 0.0],
        ])
        d_h, o_h = pairwise_haploid_distance(hap)
        self.assertAlmostEqual(d_h[0, 1], 0.5, places=12)
        self.assertEqual(o_h[0, 1], 2)

    def test_qap_matches_scipy_observed(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(12, 5))
        Y = rng.normal(size=(12, 5))
        dx = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        dy = np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2))
        res = qap_matrix_correlation(dx, dy, reps=99, seed=1729)
        iu = np.triu_indices(12, k=1)
        self.assertAlmostEqual(res["pearson_r"], stats.pearsonr(dx[iu], dy[iu]).statistic, places=12)
        self.assertAlmostEqual(res["spearman_rho"], stats.spearmanr(dx[iu], dy[iu]).statistic, places=12)

    def test_permanova_recovers_strong_group_structure(self) -> None:
        coords = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 5.0])
        rng = np.random.default_rng(7)
        coords += rng.normal(scale=0.2, size=coords.shape)
        D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
        groups = ["A"] * 10 + ["B"] * 10
        res = permanova_oneway(D, groups, reps=199, seed=1729)
        self.assertGreater(res["R2"], 0.90)
        self.assertLessEqual(res["p_value"], 0.01)

    def test_pcoa_eigen_accounting_euclidean_has_zero_negative(self) -> None:
        rng = np.random.default_rng(1)
        pts = rng.normal(size=(15, 4))
        D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
        pc = pcoa_with_eigen_accounting(D, dims=2) if False else pcoa_with_eigen_accounting(D, dimensions=2)
        self.assertAlmostEqual(pc["negative_eigenvalue_fraction"], 0.0, places=12)
        self.assertAlmostEqual(pc["pct_var_positive_denom"][0], pc["pct_var_abs_denom"][0], places=12)

    def test_tie_aware_knn_handles_zero_distance_ties(self) -> None:
        # Three isolates at distance 0 from isolate 0 with responses [1, 1, 0] -> mean 2/3 > 0.5 => 1
        D = np.array([
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.5, 0.5, 1.0],
            [0.0, 0.5, 0.0, 0.5, 1.0],
            [0.0, 0.5, 0.5, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 0.0],
        ])
        y = np.array([[0], [1], [1], [0], [0]], dtype=np.int8)
        pred, n_ties = knn_predict_tie_aware(D, y, k=1)
        self.assertGreaterEqual(n_ties, 1)
        self.assertEqual(int(pred[0, 0]), 1)

    def test_virulence_hamming_and_majority_baseline(self) -> None:
        y = np.array([[0, 1], [0, 1], [0, 0], [1, 1]], dtype=np.int8)
        vd = virulence_hamming_distance(y)
        self.assertAlmostEqual(vd[0, 2], 0.5)
        mb = majority_baseline(y)
        self.assertIn("macro_balanced_accuracy", mb)


if __name__ == "__main__":
    unittest.main()

"""Haploid allele-mismatch distance, legacy diploid IBS audit distance, virulence Hamming distance, and PCoA."""
from __future__ import annotations

import numpy as np


def pairwise_haploid_distance(haploid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise haploid allele-mismatch distance across jointly callable unambiguous loci.

    Diagonal entries of the overlap matrix record each isolate's callable unambiguous locus count.
    """
    haploid = np.asarray(haploid, dtype=np.float64)
    valid = np.isfinite(haploid).astype(np.float64)
    z1 = np.where(np.isfinite(haploid), haploid, 0.0)
    z0 = valid - z1
    overlap = (valid @ valid.T).round().astype(np.int32)
    mismatches = z1 @ z0.T + z0 @ z1.T
    iu = np.triu_indices(haploid.shape[0], k=1)
    if np.any(overlap[iu] == 0):
        raise ValueError("At least one isolate pair has zero jointly callable unambiguous loci.")
    distance = np.where(overlap > 0, mismatches / np.maximum(overlap, 1), np.nan)
    np.fill_diagonal(distance, 0.0)
    return distance, overlap


def pairwise_legacy_diploid_distance(dosage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legacy diploid allele-sharing distance: mean |d_i - d_j| / 2 over comparable non-NN loci."""
    dosage = np.asarray(dosage, dtype=np.float64)
    n = dosage.shape[0]
    distance = np.zeros((n, n), dtype=np.float64)
    overlap = np.zeros((n, n), dtype=np.int32)
    valid = np.isfinite(dosage)
    for i in range(n):
        vi = valid[i]
        xi = dosage[i]
        overlap[i, i] = int(vi.sum())
        for j in range(i + 1, n):
            m = vi & valid[j]
            cnt = int(m.sum())
            if cnt == 0:
                raise ValueError(f"Zero comparable loci between isolates {i} and {j}.")
            val = float(np.mean(np.abs(xi[m] - dosage[j, m]) / 2.0))
            distance[i, j] = distance[j, i] = val
            overlap[i, j] = overlap[j, i] = cnt
    return distance, overlap


def virulence_hamming_distance(response: np.ndarray) -> np.ndarray:
    response = np.asarray(response)
    if response.ndim != 2:
        raise ValueError("Virulence response must be a 2D isolate-by-host matrix.")
    return np.mean(response[:, None, :] != response[None, :, :], axis=2, dtype=np.float64)


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix)[np.triu_indices_from(matrix, k=1)]


def pcoa_with_eigen_accounting(distance: np.ndarray, dimensions: int = 4) -> dict[str, object]:
    """Classical PCoA returning coordinates, eigenvalues, positive-denominator % variance,
    absolute-denominator % variance, and negative-eigenvalue fraction.
    """
    distance = np.asarray(distance, dtype=np.float64)
    n = distance.shape[0]
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distance ** 2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    pos = eigenvalues > 1e-12
    neg = eigenvalues < -1e-12
    sum_pos = float(eigenvalues[pos].sum())
    sum_neg_abs = float(np.abs(eigenvalues[neg]).sum())
    neg_frac = sum_neg_abs / (sum_pos + sum_neg_abs) if (sum_pos + sum_neg_abs) > 0 else 0.0
    kept = eigenvalues[pos][:dimensions]
    coords = eigenvectors[:, pos][:, :dimensions] * np.sqrt(kept)
    return {
        "coordinates": coords,
        "eigenvalues": eigenvalues,
        "n_positive": int(pos.sum()),
        "n_negative": int(neg.sum()),
        "sum_positive": sum_pos,
        "sum_negative_abs": sum_neg_abs,
        "negative_eigenvalue_fraction": neg_frac,
        "pct_var_positive_denom": [float(100.0 * v / sum_pos) for v in kept],
        "pct_var_abs_denom": [float(100.0 * v / (sum_pos + sum_neg_abs)) for v in kept],
    }

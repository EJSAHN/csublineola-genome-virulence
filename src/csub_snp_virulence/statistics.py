"""Permutation tests for matrix concordance, pathotype separation, PERMANOVA,
PERMDISP, overlap-distance QAP, and tie-aware kNN prediction.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats

from .distance import upper_triangle

TIE_TOL = 1e-12


def qap_matrix_correlation(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    reps: int,
    seed: int,
    groups: Sequence[str] | None = None,
) -> dict[str, float]:
    """Simultaneous row/column isolate-label QAP for Pearson r and Spearman rho."""
    n = mat_a.shape[0]
    iu = np.triu_indices(n, k=1)
    va = np.asarray(mat_a, dtype=np.float64)[iu]
    vb = np.asarray(mat_b, dtype=np.float64)[iu]
    obs_r = float(stats.pearsonr(va, vb).statistic)
    obs_rho = float(stats.spearmanr(va, vb).statistic)

    def _std_sym(vec: np.ndarray) -> np.ndarray:
        v = vec - vec.mean()
        norm = np.linalg.norm(v)
        v = v / norm if norm > 0 else np.zeros_like(v)
        M = np.zeros((n, n), dtype=np.float64)
        M[iu] = v
        M[(iu[1], iu[0])] = v
        return M

    Ap, Bp = _std_sym(va), _std_sym(vb)
    As, Bs = _std_sym(stats.rankdata(va)), _std_sym(stats.rankdata(vb))

    rng = np.random.default_rng(seed)
    group_indices = None
    if groups is not None:
        g_arr = np.asarray(groups)
        group_indices = [np.flatnonzero(g_arr == g) for g in np.unique(g_arr)]

    null_r = np.empty(reps, dtype=np.float64)
    null_rho = np.empty(reps, dtype=np.float64)
    for r_i in range(reps):
        if group_indices is None:
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)
            for idx in group_indices:
                perm[idx] = rng.permutation(idx)
        null_r[r_i] = 0.5 * np.sum(Ap * Bp[perm][:, perm])
        null_rho[r_i] = 0.5 * np.sum(As * Bs[perm][:, perm])

    return {
        "pearson_r": obs_r,
        "pearson_p": float((1 + np.sum(np.abs(null_r) >= abs(obs_r) - 1e-15)) / (reps + 1)),
        "pearson_null_q025": float(np.quantile(null_r, 0.025)),
        "pearson_null_q975": float(np.quantile(null_r, 0.975)),
        "spearman_rho": obs_rho,
        "spearman_p": float((1 + np.sum(np.abs(null_rho) >= abs(obs_rho) - 1e-15)) / (reps + 1)),
        "spearman_null_q025": float(np.quantile(null_rho, 0.025)),
        "spearman_null_q975": float(np.quantile(null_rho, 0.975)),
    }


def pathotype_separation_permutation(
    distance: np.ndarray,
    pathotypes: Sequence[object],
    reps: int,
    seed: int,
) -> dict[str, float]:
    iu = np.triu_indices(distance.shape[0], k=1)
    vals = np.asarray(distance, dtype=np.float64)[iu]
    labels = np.asarray(pathotypes)
    same = labels[iu[0]] == labels[iu[1]]
    if not np.any(same):
        raise ValueError("No within-pathotype pairs available.")
    w_mean = float(vals[same].mean())
    b_mean = float(vals[~same].mean())
    obs = b_mean - w_mean
    rng = np.random.default_rng(seed)
    null = np.empty(reps, dtype=np.float64)
    for r_i in range(reps):
        pl = rng.permutation(labels)
        ps = pl[iu[0]] == pl[iu[1]]
        null[r_i] = vals[~ps].mean() - vals[ps].mean()
    return {
        "within_pairs": int(same.sum()),
        "between_pairs": int((~same).sum()),
        "within_mean": w_mean,
        "between_mean": b_mean,
        "between_minus_within": obs,
        "p_value": float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-15)) / (reps + 1)),
        "null_q025": float(np.quantile(null, 0.025)),
        "null_q975": float(np.quantile(null, 0.975)),
    }


def permanova_oneway(distance: np.ndarray, groups: Sequence[str], reps: int, seed: int) -> dict[str, float]:
    D2 = np.asarray(distance, dtype=np.float64) ** 2
    n = D2.shape[0]
    levels, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = len(levels)
    if k < 2:
        raise ValueError("PERMANOVA requires at least two groups.")
    counts = np.bincount(inv)
    total_ss = float(np.sum(D2) / (2.0 * n))

    within_ss = 0.0
    for g in range(k):
        idx = np.flatnonzero(inv == g)
        if len(idx) >= 2:
            within_ss += float(np.sum(D2[np.ix_(idx, idx)]) / (2.0 * len(idx)))
    between_ss = total_ss - within_ss
    obs_f = float((between_ss / (k - 1)) / (within_ss / (n - k)))
    obs_r2 = float(between_ss / total_ss) if total_ss > 0 else float("nan")

    starts = np.cumsum([0] + list(counts[:-1]))
    ends = np.cumsum(counts)
    rng = np.random.default_rng(seed)
    null_f = np.empty(reps, dtype=np.float64)
    batch = 500
    pos = 0
    while pos < reps:
        b = min(batch, reps - pos)
        perms = np.array([rng.permutation(n) for _ in range(b)], dtype=np.int32)
        w_b = np.zeros(b, dtype=np.float64)
        for g in range(k):
            cnt = int(counts[g])
            if cnt < 2:
                continue
            idx = perms[:, starts[g]:ends[g]]
            w_b += D2[idx[:, :, None], idx[:, None, :]].sum(axis=(1, 2)) / (2.0 * cnt)
        null_f[pos:pos + b] = ((total_ss - w_b) / (k - 1)) / (w_b / (n - k))
        pos += b

    return {
        "n": int(n),
        "n_groups": int(k),
        "pseudo_F": obs_f,
        "R2": obs_r2,
        "p_value": float((1 + np.sum(null_f >= obs_f - 1e-15)) / (reps + 1)),
        "null_q025": float(np.quantile(null_f, 0.025)),
        "null_q975": float(np.quantile(null_f, 0.975)),
    }


def macro_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n = y_true.shape[0]
    poly = np.flatnonzero((y_true.sum(axis=0) > 0) & (y_true.sum(axis=0) < n))
    per_host = np.empty(len(poly), dtype=np.float64)
    for idx, h in enumerate(poly):
        obs = y_true[:, h]
        pred = y_pred[:, h]
        per_host[idx] = 0.5 * (np.mean(pred[obs == 0] == 0) + np.mean(pred[obs == 1] == 1))
    return float(per_host.mean()), per_host, poly


def knn_predict_tie_aware(distance: np.ndarray, response: np.ndarray, k: int, tol: float = TIE_TOL) -> tuple[np.ndarray, int]:
    """LOO kNN prediction averaging all neighbors tied within tol of the k-th distance boundary."""
    n, n_hosts = response.shape
    col_sums = response.sum(axis=0)
    pred = np.zeros((n, n_hosts), dtype=np.int8)
    n_ties = 0
    for i in range(n):
        row = np.asarray(distance[i], dtype=np.float64).copy()
        row[i] = np.inf
        d_k = np.sort(row)[k - 1]
        nbrs = np.flatnonzero(row <= d_k + tol)
        if len(nbrs) > k:
            n_ties += 1
        probs = response[nbrs].mean(axis=0)
        loo_prior = (col_sums - response[i]) / float(n - 1)
        pred[i] = np.where(probs > 0.5 + 1e-15, 1, np.where(probs < 0.5 - 1e-15, 0, (loo_prior > 0.5).astype(np.int8))).astype(np.int8)
    return pred, n_ties


def knn_permutation_test(
    distance: np.ndarray,
    response: np.ndarray,
    k: int,
    reps: int,
    seed: int,
    groups: Sequence[str] | None = None,
) -> dict[str, float]:
    n = response.shape[0]
    nbr_lists = []
    for i in range(n):
        row = np.asarray(distance[i], dtype=np.float64).copy()
        row[i] = np.inf
        d_k = np.sort(row)[k - 1]
        nbr_lists.append(np.flatnonzero(row <= d_k + TIE_TOL))
    obs_pred, n_ties = knn_predict_tie_aware(distance, response, k)
    obs_bal, _, poly = macro_balanced_accuracy(response, obs_pred)
    all_exact_k = all(len(nl) == k for nl in nbr_lists)
    nbr_mat = np.array(nbr_lists, dtype=np.int32) if all_exact_k else None

    col_sums = response.sum(axis=0)
    n_pos = response[:, poly].sum(axis=0).astype(np.float64)
    n_neg = (n - n_pos).astype(np.float64)
    rng = np.random.default_rng(seed)
    group_indices = [np.flatnonzero(np.asarray(groups) == g) for g in np.unique(groups)] if groups is not None else None
    null_bal = np.empty(reps, dtype=np.float64)

    for r_i in range(reps):
        if group_indices is None:
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)
            for idx in group_indices:
                perm[idx] = rng.permutation(idx)
        y_p = response[perm]
        if all_exact_k and nbr_mat is not None:
            pred_p = (y_p[nbr_mat].mean(axis=1) > 0.5).astype(np.int8)
        else:
            pred_p = np.empty_like(y_p)
            for i_s in range(n):
                pr = y_p[nbr_lists[i_s]].mean(axis=0)
                loo_pr = (col_sums - y_p[i_s]) / float(n - 1)
                pred_p[i_s] = np.where(pr > 0.5 + 1e-15, 1, np.where(pr < 0.5 - 1e-15, 0, (loo_pr > 0.5).astype(np.int8)))
        yt, yp = y_p[:, poly], pred_p[:, poly]
        tp = np.sum((yt == 1) & (yp == 1), axis=0)
        tn = np.sum((yt == 0) & (yp == 0), axis=0)
        null_bal[r_i] = float(np.mean(0.5 * (tp / n_pos + tn / n_neg)))

    return {
        "k": int(k),
        "n_isolates_with_ties": int(n_ties),
        "micro_accuracy": float(np.mean(obs_pred == response)),
        "macro_balanced_accuracy": obs_bal,
        "exact_profile_accuracy": float(np.mean(np.all(obs_pred == response, axis=1))),
        "p_value": float((1 + np.sum(null_bal >= obs_bal - 1e-15)) / (reps + 1)),
        "null_q025": float(np.quantile(null_bal, 0.025)),
        "null_q975": float(np.quantile(null_bal, 0.975)),
    }


def majority_baseline(response: np.ndarray) -> dict[str, float]:
    n = response.shape[0]
    cs = response.sum(axis=0)
    pred = np.zeros_like(response)
    for i in range(n):
        pred[i] = (((cs - response[i]) / float(n - 1)) > 0.5).astype(np.int8)
    bal, _, _ = macro_balanced_accuracy(response, pred)
    return {
        "micro_accuracy": float(np.mean(pred == response)),
        "macro_balanced_accuracy": bal,
        "exact_profile_accuracy": float(np.mean(np.all(pred == response, axis=1))),
    }

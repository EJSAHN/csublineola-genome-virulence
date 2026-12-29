"""Farthest-first isolate-panel construction, sequential augmentation, and randomization audit."""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

from .distance import upper_triangle

TIE_TOL = 1e-12


def panel_metrics(distance: np.ndarray, selected_indices: Sequence[int]) -> dict[str, float]:
    distance = np.asarray(distance, dtype=float)
    selected = np.asarray(sorted(set(int(i) for i in selected_indices)), dtype=int)
    unselected = np.setdiff1d(np.arange(distance.shape[0]), selected)
    within = upper_triangle(distance[np.ix_(selected, selected)])
    nearest = distance[np.ix_(unselected, selected)].min(axis=1)
    return {
        "panel_size": int(len(selected)),
        "mean_within_distance": float(within.mean()),
        "median_within_distance": float(np.median(within)),
        "mean_unselected_nearest_distance": float(nearest.mean()),
        "median_unselected_nearest_distance": float(np.median(nearest)),
        "p95_unselected_nearest_distance": float(np.quantile(nearest, 0.95)),
        "max_unselected_nearest_distance": float(nearest.max()),
    }


def _candidate_priority(distance: np.ndarray, selected: list[int], candidates: np.ndarray, sample_ids: Sequence[str]) -> int:
    nearest = distance[np.ix_(candidates, np.asarray(selected, dtype=int))].min(axis=1)
    best = nearest.max()
    tied = candidates[np.isclose(nearest, best, rtol=0.0, atol=TIE_TOL)]
    if len(tied) == 1:
        return int(tied[0])
    mean_to = distance[np.ix_(tied, np.asarray(selected, dtype=int))].mean(axis=1)
    tied2 = tied[np.isclose(mean_to, mean_to.max(), rtol=0.0, atol=TIE_TOL)]
    return int(sorted(tied2, key=lambda i: str(sample_ids[int(i)]))[0])


def farthest_first_panel(
    distance: np.ndarray,
    sample_ids: Sequence[str],
    panel_size: int,
    *,
    start_index: int,
    groups: Sequence[str] | None = None,
    quotas: dict[str, int] | None = None,
) -> list[int]:
    distance = np.asarray(distance, dtype=float)
    all_indices = np.arange(distance.shape[0])
    selected = [int(start_index)]
    rem = Counter({str(k): int(v) for k, v in quotas.items()}) if quotas is not None else None
    g_arr = np.asarray(groups) if groups is not None else None
    if rem is not None and g_arr is not None:
        rem[str(g_arr[start_index])] -= 1
    while len(selected) < panel_size:
        cands = np.setdiff1d(all_indices, np.asarray(selected, dtype=int))
        if rem is not None and g_arr is not None:
            cands = np.asarray([i for i in cands if rem[str(g_arr[i])] > 0], dtype=int)
        choice = _candidate_priority(distance, selected, cands, sample_ids)
        selected.append(choice)
        if rem is not None and g_arr is not None:
            rem[str(g_arr[choice])] -= 1
    return selected


def optimize_farthest_first_panel(
    distance: np.ndarray,
    sample_ids: Sequence[str],
    panel_size: int,
    *,
    groups: Sequence[str] | None = None,
    quotas: dict[str, int] | None = None,
) -> tuple[list[int], dict[str, float]]:
    g_arr = np.asarray(groups) if groups is not None else None
    starts = list(range(distance.shape[0]))
    if quotas is not None and g_arr is not None:
        starts = [i for i in starts if quotas.get(str(g_arr[i]), 0) > 0]
    best_p, best_m, best_s = None, None, None
    for st in starts:
        p = farthest_first_panel(distance, sample_ids, panel_size, start_index=st, groups=groups, quotas=quotas)
        m = panel_metrics(distance, p)
        sc = (
            m["max_unselected_nearest_distance"],
            m["p95_unselected_nearest_distance"],
            m["mean_unselected_nearest_distance"],
            -m["mean_within_distance"],
            -m["median_within_distance"],
        )
        if best_s is None or sc < best_s:
            best_s, best_p, best_m = sc, p, m
        elif sc == best_s and best_p is not None:
            if tuple(sorted(str(sample_ids[i]) for i in p)) < tuple(sorted(str(sample_ids[i]) for i in best_p)):
                best_p, best_m = p, m
    assert best_p is not None and best_m is not None
    return best_p, best_m


def augment_panel_farthest_first(
    distance: np.ndarray,
    sample_ids: Sequence[str],
    initial_indices: Sequence[int],
    final_size: int,
) -> tuple[list[int], pd.DataFrame, pd.DataFrame]:
    selected = list(dict.fromkeys(int(i) for i in initial_indices))
    all_indices = np.arange(distance.shape[0])
    curve = [{"addition_number": 0, **panel_metrics(distance, selected)}]
    adds = []
    while len(selected) < final_size:
        cands = np.setdiff1d(all_indices, np.asarray(selected, dtype=int))
        nb = distance[np.ix_(cands, np.asarray(selected, dtype=int))].min(axis=1)
        ch = _candidate_priority(distance, selected, cands, sample_ids)
        pos = int(np.flatnonzero(cands == ch)[0])
        adds.append({
            "addition_number": len(selected) - len(initial_indices) + 1,
            "panel_size_after_addition": len(selected) + 1,
            "isolate_id": str(sample_ids[ch]),
            "distance_to_panel_before_addition": float(nb[pos]),
        })
        selected.append(ch)
        curve.append({"addition_number": len(selected) - len(initial_indices), **panel_metrics(distance, selected)})
    return selected, pd.DataFrame(adds), pd.DataFrame(curve)

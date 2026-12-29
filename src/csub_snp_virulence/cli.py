"""Command-line interface for the haploid-audited C. sublineola SNP-virulence pipeline (v2.0.0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import __version__
from .distance import (
    pairwise_haploid_distance,
    pairwise_legacy_diploid_distance,
    pcoa_with_eigen_accounting,
    upper_triangle,
    virulence_hamming_distance,
)
from .io import read_and_audit_hapmap, read_isolate_metadata, read_virulence, thin_radtags
from .panel_design import augment_panel_farthest_first, optimize_farthest_first_panel, panel_metrics
from .statistics import (
    TIE_TOL,
    knn_permutation_test,
    knn_predict_tie_aware,
    macro_balanced_accuracy,
    majority_baseline,
    pathotype_separation_permutation,
    permanova_oneway,
    qap_matrix_correlation,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pipeline(
    hapmap_path: Path,
    metadata_path: Path,
    virulence_path: Path,
    output_dir: Path,
    *,
    reps: int = 20000,
    seed: int = 1729,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    matrices_dir = output_dir / "matrices"
    panels_dir = output_dir / "hapmap_panels"
    for d in (tables_dir, matrices_dir, panels_dir):
        d.mkdir(parents=True, exist_ok=True)

    audited = read_and_audit_hapmap(hapmap_path)
    meta = read_isolate_metadata(metadata_path, audited.sample_ids)
    vir = read_virulence(virulence_path)
    loc = audited.locus_qc
    n_samp = len(audited.sample_ids)

    loc.to_csv(tables_dir / "source7398_locus_qc.csv", index=False)

    # Pre-specified panel masks
    mask_hap_primary = (
        (loc["mixed_frac_called"] <= 0.10)
        & (loc["postmask_missing_count"] < 0.40 * n_samp)
        & loc["haploid_maf_gt_005"]
    ).to_numpy()
    mask_hap_strict5 = (
        (loc["mixed_frac_called"] <= 0.05)
        & (loc["postmask_missing_count"] < 0.50 * n_samp)
        & loc["haploid_maf_gt_005"]
    ).to_numpy()
    mask_hap_broad10 = (
        (loc["mixed_frac_called"] <= 0.10)
        & (loc["postmask_missing_count"] < 0.50 * n_samp)
        & loc["haploid_maf_gt_005"]
    ).to_numpy()
    mask_hap_radtag = thin_radtags(loc, mask_hap_primary, window_bp=120)
    mask_hap_refilter161 = (
        (loc["postmask_missing_count"] < 0.10 * n_samp)
        & loc["haploid_maf_gt_005"]
    ).to_numpy()
    mask_leg_1135 = ((loc["n_nn"] < 0.10 * n_samp) & (loc["legacy_maf"] > 0.05)).to_numpy()
    mask_leg_1244 = ((loc["n_nn"] <= 15) & (loc["legacy_maf"] > 0.05)).to_numpy()
    mask_leg_400 = ((loc["n_nn"] <= 2) & (loc["legacy_maf"] >= 0.05)).to_numpy()

    panel_specs = [
        ("haploid_primary", "haploid", mask_hap_primary),
        ("haploid_strict_het5", "haploid", mask_hap_strict5),
        ("haploid_broad_het10", "haploid", mask_hap_broad10),
        ("haploid_radtag_thinned", "haploid", mask_hap_radtag),
        ("haploid_refilter161", "haploid", mask_hap_refilter161),
        ("fixed1135_masked", "haploid", mask_leg_1135),
        ("legacy1135_diploid", "legacy_diploid", mask_leg_1135),
        ("legacy1244_masked", "haploid", mask_leg_1244),
        ("legacy1244_diploid", "legacy_diploid", mask_leg_1244),
        ("legacy400_masked", "haploid", mask_leg_400),
        ("legacy400_diploid", "legacy_diploid", mask_leg_400),
    ]

    sid_to_pos = {s: i for i, s in enumerate(audited.sample_ids)}
    idx_138 = np.flatnonzero(meta["source_host"].values == "Sorghum")
    idx_30 = np.array([sid_to_pos[s] for s in vir.isolate_ids], dtype=int)
    geo_140 = meta["geographic_origin"].values
    geo_138 = geo_140[idx_138]
    geo_30 = geo_140[idx_30]
    idx_28 = np.flatnonzero(geo_30 != "NC")
    geo_28 = geo_30[idx_28]
    vir_dist = virulence_hamming_distance(vir.response)
    pd.DataFrame(vir_dist, index=vir.isolate_ids, columns=vir.isolate_ids).to_csv(matrices_dir / "virulence_hamming_30.csv")

    panel_rows, qap_rows, geo_rows, conc_rows, pt_rows, knn_rows, scen_rows = [], [], [], [], [], [], []
    ids_138 = [audited.sample_ids[i] for i in idx_138]
    id138_map = {s: i for i, s in enumerate(ids_138)}
    sel30_in138 = np.array([id138_map[s] for s in vir.isolate_ids], dtype=int)
    quotas_30 = dict(Counter(geo_30))

    for pid, rep, mask in panel_specs:
        cols = np.flatnonzero(mask)
        if pid in ("haploid_primary", "haploid_strict_het5", "haploid_broad_het10", "haploid_radtag_thinned", "haploid_refilter161"):
            audited.markers.loc[mask].to_csv(panels_dir / f"{pid}.hmp.txt", sep="\t", index=False)
        if rep == "haploid":
            D, O = pairwise_haploid_distance(audited.haploid[:, cols])
        else:
            D, O = pairwise_legacy_diploid_distance(audited.dosage[:, cols])
        pd.DataFrame(D, index=audited.sample_ids, columns=audited.sample_ids).to_csv(matrices_dir / f"{pid}_dist140.csv")

        D30 = D[np.ix_(idx_30, idx_30)]
        O30 = O[np.ix_(idx_30, idx_30)]
        iu140 = np.triu_indices(n_samp, k=1)
        iu30 = np.triu_indices(len(idx_30), k=1)
        panel_rows.append({
            "panel": pid,
            "representation": rep,
            "n_loci": int(len(cols)),
            "n_scaffolds": int(loc.iloc[cols]["scaffold"].nunique()),
            "ov140_min": int(O[iu140].min()),
            "ov140_median": float(np.median(O[iu140])),
            "ov30_min": int(O30[iu30].min()),
            "ov30_median": float(np.median(O30[iu30])),
            "zero_dist_pairs_30": int(np.sum(D30[iu30] <= TIE_TOL)),
            "mean_dist_140": float(D[iu140].mean()),
        })

        for cname, dm, om, gv in [("all140", D, O, geo_140), ("phenotyped30", D30, O30, geo_30)]:
            qu = qap_matrix_correlation(dm, om.astype(float), reps=reps, seed=seed)
            qi = qap_matrix_correlation(dm, om.astype(float), reps=reps, seed=seed + 1, groups=gv)
            qap_rows.append({"panel": pid, "cohort": cname, "pearson_r": qu["pearson_r"], "p_unrestricted": qu["pearson_p"], "p_within_origin": qi["pearson_p"]})

        for cname, dm, gv in [
            ("all140_geography", D, geo_140),
            ("sorghum138_geography", D[np.ix_(idx_138, idx_138)], geo_138),
            ("phenotyped30_geography", D30, geo_30),
            ("phenotyped28_noNC", D30[np.ix_(idx_28, idx_28)], geo_28),
        ]:
            pm = permanova_oneway(dm, gv, reps=reps, seed=seed)
            pc = pcoa_with_eigen_accounting(dm, dimensions=2)
            geo_rows.append({
                "panel": pid, "cohort": cname, "n": pm["n"], "pseudo_F": pm["pseudo_F"], "R2": pm["R2"],
                "permanova_p": pm["p_value"], "pcoa1_pct_pos": pc["pct_var_positive_denom"][0],
                "pcoa2_pct_pos": pc["pct_var_positive_denom"][1], "neg_eig_frac": pc["negative_eigenvalue_fraction"],
            })

        cu = qap_matrix_correlation(D30, vir_dist, reps=reps, seed=seed)
        ci = qap_matrix_correlation(D30, vir_dist, reps=reps, seed=seed + 1, groups=geo_30)
        conc_rows.append({
            "panel": pid, "pearson_r": cu["pearson_r"], "pearson_p_unrestricted": cu["pearson_p"],
            "pearson_p_within_origin": ci["pearson_p"], "spearman_rho": cu["spearman_rho"],
            "spearman_p_unrestricted": cu["spearman_p"], "spearman_p_within_origin": ci["spearman_p"],
        })
        pt_rows.append({"panel": pid, **pathotype_separation_permutation(D30, vir.pathotypes, reps=reps, seed=seed)})
        ku = knn_permutation_test(D30, vir.response, k=1, reps=reps, seed=seed)
        ki = knn_permutation_test(D30, vir.response, k=1, reps=reps, seed=seed + 1, groups=geo_30)
        knn_rows.append({
            "panel": pid, "k": 1, "n_isolates_with_ties": ku["n_isolates_with_ties"],
            "micro_accuracy": ku["micro_accuracy"], "macro_balanced_accuracy": ku["macro_balanced_accuracy"],
            "exact_profile_accuracy": ku["exact_profile_accuracy"], "p_unrestricted": ku["p_value"],
            "p_within_origin": ki["p_value"],
        })

        if pid in ("haploid_primary", "haploid_strict_het5", "haploid_broad_het10", "haploid_radtag_thinned", "fixed1135_masked", "legacy1135_diploid"):
            D138 = D[np.ix_(idx_138, idx_138)]
            obs_m = panel_metrics(D138, sel30_in138)
            _, ff_m = optimize_farthest_first_panel(D138, ids_138, 30)
            _, ffq_m = optimize_farthest_first_panel(D138, ids_138, 30, groups=geo_138, quotas=quotas_30)
            aug_idx, adds_df, _ = augment_panel_farthest_first(D138, ids_138, list(sel30_in138), 50)
            aug_m = panel_metrics(D138, aug_idx)
            for sc, md in [("observed_30", obs_m), ("farthest_first_30", ff_m), ("origin_quota_30", ffq_m), ("augmented_50", aug_m)]:
                scen_rows.append({"panel": pid, "scenario": sc, **md})
            if pid == "haploid_primary":
                adds_df.to_csv(tables_dir / "augmentation_order_haploid_primary.csv", index=False)

    # Virulence geography on matched 30 & 28
    for cname, dm, gv in [("phenotyped30_geography", vir_dist, geo_30), ("phenotyped28_noNC", vir_dist[np.ix_(idx_28, idx_28)], geo_28)]:
        pm = permanova_oneway(dm, gv, reps=reps, seed=seed)
        pc = pcoa_with_eigen_accounting(dm, dimensions=2)
        geo_rows.append({
            "panel": "virulence_hamming_18hosts", "cohort": cname, "n": pm["n"], "pseudo_F": pm["pseudo_F"], "R2": pm["R2"],
            "permanova_p": pm["p_value"], "pcoa1_pct_pos": pc["pct_var_positive_denom"][0],
            "pcoa2_pct_pos": pc["pct_var_positive_denom"][1], "neg_eig_frac": pc["negative_eigenvalue_fraction"],
        })

    pd.DataFrame(panel_rows).to_csv(tables_dir / "panel_summary.csv", index=False)
    pd.DataFrame(qap_rows).to_csv(tables_dir / "overlap_distance_qap.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(tables_dir / "geographic_permanova.csv", index=False)
    pd.DataFrame(conc_rows).to_csv(tables_dir / "global_concordance.csv", index=False)
    pd.DataFrame(pt_rows).to_csv(tables_dir / "pathotype_separation.csv", index=False)
    pd.DataFrame(knn_rows).to_csv(tables_dir / "knn_prediction_k1.csv", index=False)
    pd.DataFrame(scen_rows).to_csv(tables_dir / "panel_scenarios.csv", index=False)

    env_info = {
        "package_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": stats.__package__ and __import__("scipy").__version__,
        "permutations": reps,
        "seed": seed,
        "majority_baseline_loo": majority_baseline(vir.response),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    # Write SHA-256 checksums for all output files
    checksum_lines = []
    for p in sorted(output_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            checksum_lines.append(f"{_sha256(p)}  {p.relative_to(output_dir).as_posix()}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return env_info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Haploid-audited RAD-seq and virulence analysis for Colletotrichum sublineola.")
    parser.add_argument("--hapmap", required=True, type=Path, help="Path to 7,398-marker source HapMap file.")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to 140-isolate metadata CSV.")
    parser.add_argument("--virulence", type=Path, default=None, help="Path to 30x18 virulence R/S CSV.")
    parser.add_argument("--output", required=True, type=Path, help="Output directory.")
    parser.add_argument("--mode", choices=["fast", "full"], default="full", help="fast=1,000 permutations; full=20,000 permutations.")
    parser.add_argument("--seed", type=int, default=1729, help="Random seed.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    meta_path = args.metadata or (repo_root / "data" / "isolate_metadata_140.csv")
    vir_path = args.virulence or (repo_root / "data" / "Prom_Anthracnose_Diversity_Data_2024.csv")
    reps = 1000 if args.mode == "fast" else 20000
    run_pipeline(args.hapmap, meta_path, vir_path, args.output, reps=reps, seed=args.seed)


if __name__ == "__main__":
    main()

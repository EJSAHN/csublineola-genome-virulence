"""Input parsing, genotype symbol auditing, and haploid panel filtering."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

HAPMAP_META_COLUMNS = [
    "rs", "alleles", "chrom", "pos", "strand", "assembly", "center",
    "protLSID", "assayLSID", "panelLSID", "QCcode",
]


@dataclass(frozen=True)
class AuditedHapMap:
    markers: pd.DataFrame
    sample_ids: list[str]
    haploid: np.ndarray
    dosage: np.ndarray
    locus_qc: pd.DataFrame
    mixed_ab_order: int
    mixed_ba_order: int


@dataclass(frozen=True)
class VirulenceData:
    frame: pd.DataFrame
    isolate_ids: list[str]
    host_names: list[str]
    response: np.ndarray
    pathotypes: np.ndarray


def read_and_audit_hapmap(path: str | Path) -> AuditedHapMap:
    """Read a HapMap table, strip any trailing non-marker summary row, verify NN counts,
    and parse both strict haploid (0/1, mixed=NaN) and legacy diploid (0/1/2) arrays.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"HapMap file not found: {path}")

    df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    missing_cols = [c for c in HAPMAP_META_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"HapMap missing required metadata columns: {missing_cols}")
    if "No. of NN" not in df.columns:
        raise ValueError("HapMap missing 'No. of NN' QC column.")

    df = df.loc[df["rs"].notna() & df["pos"].notna()].copy().reset_index(drop=True)
    df["pos"] = pd.to_numeric(df["pos"], errors="raise").astype(int)
    df["No. of NN"] = pd.to_numeric(df["No. of NN"], errors="raise").astype(int)

    start = df.columns.get_loc("QCcode") + 1
    stop = df.columns.get_loc("No. of NN")
    sample_ids = list(df.columns[start:stop])
    if len(sample_ids) != len(set(sample_ids)) or not sample_ids:
        raise ValueError("Invalid or duplicate sample columns in HapMap.")

    calls = df[sample_ids].to_numpy(dtype=object)
    n_loci, n_samp = calls.shape
    dosage = np.full((n_samp, n_loci), np.nan, dtype=np.float64)
    haploid = np.full((n_samp, n_loci), np.nan, dtype=np.float64)

    n_hom = np.zeros(n_loci, dtype=np.int32)
    n_mix = np.zeros(n_loci, dtype=np.int32)
    n_nn = np.zeros(n_loci, dtype=np.int32)
    n_inv = np.zeros(n_loci, dtype=np.int32)
    hap_n0 = np.zeros(n_loci, dtype=np.int32)
    hap_n1 = np.zeros(n_loci, dtype=np.int32)
    legacy_maf = np.full(n_loci, np.nan, dtype=np.float64)
    hap_maf = np.full(n_loci, np.nan, dtype=np.float64)
    n_ab = 0
    n_ba = 0

    for m, (allele_str, row) in enumerate(zip(df["alleles"].astype(str), calls, strict=True)):
        parts = allele_str.upper().split("/")
        if len(parts) != 2 or any(len(p) != 1 for p in parts):
            raise ValueError(f"Unsupported allele definition at locus {df['rs'].iloc[m]}: {allele_str}")
        a, b = parts
        aa, bb, ab, ba = a + a, b + b, a + b, b + a
        c0 = c1 = cmix = cnn = cinv = 0
        for s_idx, raw in enumerate(row):
            c = "" if raw is None else str(raw).strip().upper()
            if c == "NN":
                cnn += 1
            elif c == aa:
                dosage[s_idx, m] = 0.0
                haploid[s_idx, m] = 0.0
                c0 += 1
            elif c == bb:
                dosage[s_idx, m] = 2.0
                haploid[s_idx, m] = 1.0
                c1 += 1
            elif c == ab:
                dosage[s_idx, m] = 1.0
                cmix += 1
                n_ab += 1
            elif c == ba:
                dosage[s_idx, m] = 1.0
                cmix += 1
                n_ba += 1
            else:
                cinv += 1
        n_hom[m] = c0 + c1
        n_mix[m] = cmix
        n_nn[m] = cnn
        n_inv[m] = cinv
        hap_n0[m] = c0
        hap_n1[m] = c1
        if (c0 + c1 + cmix) > 0:
            p_alt = (2 * c1 + cmix) / (2.0 * (c0 + c1 + cmix))
            legacy_maf[m] = min(p_alt, 1.0 - p_alt)
        if (c0 + c1) > 0:
            p_hap = c1 / float(c0 + c1)
            hap_maf[m] = min(p_hap, 1.0 - p_hap)

    if int(n_inv.sum()) > 0:
        raise ValueError(f"Encountered {int(n_inv.sum())} invalid genotype symbols; refusing silent conversion.")
    if not np.array_equal(n_nn, df["No. of NN"].to_numpy()):
        raise ValueError("Recorded 'No. of NN' column does not match independently counted NN calls.")

    locus_qc = pd.DataFrame({
        "marker_id": df["rs"].values,
        "scaffold": df["chrom"].values,
        "position": df["pos"].values,
        "alleles": df["alleles"].values,
        "n_hom": n_hom,
        "n_mix": n_mix,
        "n_nn": n_nn,
        "n_called_legacy": n_hom + n_mix,
        "nn_frac": n_nn / float(n_samp),
        "mixed_frac_all": n_mix / float(n_samp),
        "mixed_frac_called": np.where((n_hom + n_mix) > 0, n_mix / (n_hom + n_mix), np.nan),
        "postmask_missing_count": n_nn + n_mix,
        "postmask_missing_frac": (n_nn + n_mix) / float(n_samp),
        "legacy_maf": legacy_maf,
        "haploid_n0": hap_n0,
        "haploid_n1": hap_n1,
        "haploid_maf": hap_maf,
        "haploid_maf_gt_005": (np.minimum(hap_n0, hap_n1) * 20 > (hap_n0 + hap_n1)),
    })

    return AuditedHapMap(
        markers=df,
        sample_ids=sample_ids,
        haploid=haploid,
        dosage=dosage,
        locus_qc=locus_qc,
        mixed_ab_order=n_ab,
        mixed_ba_order=n_ba,
    )


def thin_radtags(locus_qc: pd.DataFrame, mask: np.ndarray, window_bp: int = 120) -> np.ndarray:
    """Retain one SNP per <=window_bp cluster on each scaffold (lowest post-mask missingness)."""
    idx_all = np.flatnonzero(mask)
    sub = locus_qc.iloc[idx_all].copy()
    sub["orig_idx"] = idx_all
    sub = sub.sort_values(["scaffold", "position"]).reset_index(drop=True)
    kept = []
    for _, grp in sub.groupby("scaffold", sort=False):
        rows = grp.to_dict("records")
        cluster: list[dict] = []
        start_pos = None
        for r in rows:
            if start_pos is None:
                cluster = [r]
                start_pos = r["position"]
            elif r["position"] - start_pos <= window_bp:
                cluster.append(r)
            else:
                best = min(cluster, key=lambda x: (x["postmask_missing_count"], x["mixed_frac_called"], x["position"]))
                kept.append(best["orig_idx"])
                cluster = [r]
                start_pos = r["position"]
        if cluster:
            best = min(cluster, key=lambda x: (x["postmask_missing_count"], x["mixed_frac_called"], x["position"]))
            kept.append(best["orig_idx"])
    out = np.zeros(len(locus_qc), dtype=bool)
    out[kept] = True
    return out


def read_virulence(path: str | Path) -> VirulenceData:
    frame = pd.read_csv(path)
    required = {"isolate_id", "pathotype"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Virulence table must contain columns {sorted(required)}")
    hosts = [c for c in frame.columns if c not in required]
    norm = frame[hosts].apply(lambda col: col.astype(str).str.strip().str.upper().map({"R": 0, "S": 1}))
    if norm.isna().any().any():
        raise ValueError("Virulence table contains values outside {R, S}.")
    return VirulenceData(
        frame=frame,
        isolate_ids=frame["isolate_id"].astype(str).tolist(),
        host_names=hosts,
        response=norm.to_numpy(dtype=np.int8),
        pathotypes=frame["pathotype"].to_numpy(),
    )


def read_isolate_metadata(path: str | Path, expected_ids: Iterable[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"isolate_id": str, "geographic_origin": str, "source_host": str, "site": str})
    expected = list(expected_ids)
    if frame["isolate_id"].duplicated().any():
        raise ValueError("Duplicate isolate IDs in metadata.")
    if set(frame["isolate_id"]) != set(expected):
        raise ValueError("Isolate metadata IDs do not match HapMap sample IDs.")
    return frame.set_index("isolate_id").loc[expected].reset_index()

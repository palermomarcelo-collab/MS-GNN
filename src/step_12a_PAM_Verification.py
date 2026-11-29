"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
STEP 12A — PAM50 Verification Only
MS-GNN Post-Doctoral Pipeline | Marcelo Benedeti Palermo | UNISINOS
================================================================================

TASKS:
  A. Verify PAM50 surrogate genes in Visium HD count matrix
  D. Detect PAM50 labels in TCGA clinical matrix

Run this FIRST before step_12_pam50_integration.py to confirm data availability.

REFERENCE:
  Guiu et al. (IMPAKT 2012), Ann Oncol 2012 — Table 1 IHC surrogates
================================================================================
"""

import warnings
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

# ── Paths ────────────────────────────────────────────────────────────────────
BASE          = Path("/Volumes/PostDoc")
VISIUM_H5     = BASE / "scanpy_8um_dataset/filtered_feature_bc_matrix.h5"
TCGA_CLINICAL = BASE / "tcga_data/TCGA.BRCA.sampleMap-BRCA_clinicalMatrix"
TCGA_EXPR     = BASE / "tcga_data/TCGA.BRCA.sampleMap-HiSeqV2"

# PAM50 IHC surrogate genes (Guiu et al. 2012, Table 1)
PAM50_GENES = ["ESR1", "ERBB2", "MKI67", "PGR"]

SEP = "=" * 72

# ══════════════════════════════════════════════════════════════════════════════
# TASK A — Visium HD Gene Verification
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  TASK A — PAM50 Gene Verification in Visium HD Matrix")
print(SEP)

print(f"\nLoading: {VISIUM_H5}")
adata = sc.read_10x_h5(str(VISIUM_H5))
print(f"Matrix: {adata.n_obs} spots × {adata.n_vars} genes")

found   = [g for g in PAM50_GENES if g in adata.var_names]
missing = [g for g in PAM50_GENES if g not in adata.var_names]

print(f"\nPAM50 surrogate genes FOUND   : {found}")
print(f"PAM50 surrogate genes MISSING : {missing if missing else 'None — all present ✓'}")

# Expression statistics for found genes
if found:
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    print("\nExpression statistics (log-normalized counts):")
    print(f"  {'Gene':<10} {'% spots > 0':>12} {'Median (non-zero)':>18} {'Max':>10}")
    print(f"  {'-'*10} {'-'*12} {'-'*18} {'-'*10}")
    for gene in found:
        vals     = adata[:, gene].X.toarray().flatten()
        nonzero  = vals[vals > 0]
        pct      = 100 * len(nonzero) / len(vals)
        med      = np.median(nonzero) if len(nonzero) > 0 else 0.0
        print(f"  {gene:<10} {pct:>11.1f}% {med:>18.4f} {vals.max():>10.4f}")

if missing:
    print(f"\n[WARNING] Missing genes: {missing}")
    print("  These will be treated as zero expression during subtype assignment.")
    print("  Consider checking alternative gene symbols:")
    alternatives = {"ERBB2": "HER2", "ESR1": "ER", "PGR": "PR", "MKI67": "KI67"}
    for g in missing:
        alt = alternatives.get(g)
        if alt and alt in adata.var_names:
            print(f"  → '{alt}' found as alternative for '{g}'")
        else:
            print(f"  → No alternative found for '{g}'")

# ══════════════════════════════════════════════════════════════════════════════
# TASK D — TCGA Clinical Matrix PAM50 Detection
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  TASK D — TCGA Clinical Matrix PAM50 Label Detection")
print(SEP)

# ── D1: Clinical matrix ──────────────────────────────────────────────────────
print(f"\nLoading: {TCGA_CLINICAL}")
try:
    clin = pd.read_csv(str(TCGA_CLINICAL), sep="\t", index_col=0, low_memory=False)
    print(f"Shape: {clin.shape[0]} patients × {clin.shape[1]} variables")

    # PAM50 / subtype columns
    pam50_cols = [c for c in clin.columns
                  if any(k in c.lower() for k in
                         ["pam50", "subtype", "molecular", "intrinsic",
                          "luminal", "basal", "her2", "claudin"])]

    print(f"\nPAM50-related columns ({len(pam50_cols)} found):")
    if pam50_cols:
        for col in pam50_cols:
            vc = clin[col].value_counts(dropna=False)
            print(f"\n  [{col}]")
            for val, cnt in vc.items():
                print(f"    {str(val):<35} n={cnt}")
    else:
        print("  None found — subtype may need to be inferred from expression.")

    # Survival columns
    surv_cols = [c for c in clin.columns
                 if any(k in c.lower() for k in
                        ["survival", "os_", "_os", "vital", "days_to_death",
                         "days_to_last", "death", "event", "status"])]
    print(f"\nSurvival-related columns ({len(surv_cols)} found):")
    for col in surv_cols:
        dtype = clin[col].dtype
        sample = clin[col].dropna().unique()[:5]
        print(f"  {col:<45} dtype={dtype}  sample={list(sample)}")

except FileNotFoundError:
    print(f"[ERROR] File not found: {TCGA_CLINICAL}")
except Exception as e:
    print(f"[ERROR] {e}")

# ── D2: HiSeqV2 expression matrix ───────────────────────────────────────────
print(f"\nLoading: {TCGA_EXPR}")
try:
    expr_header = pd.read_csv(str(TCGA_EXPR), sep="\t", index_col=0, nrows=5)
    n_genes     = sum(1 for _ in open(TCGA_EXPR)) - 1
    n_samples   = expr_header.shape[1]

    print(f"Shape  : ~{n_genes} genes × {n_samples} samples")
    print(f"Samples: {list(expr_header.columns[:3])} ...")

    # Check PAM50 surrogate genes in TCGA expression
    tcga_genes = pd.read_csv(str(TCGA_EXPR), sep="\t", index_col=0,
                              usecols=[0]).index.tolist()
    tcga_found   = [g for g in PAM50_GENES if g in tcga_genes]
    tcga_missing = [g for g in PAM50_GENES if g not in tcga_genes]
    print(f"\nPAM50 genes in HiSeqV2 FOUND   : {tcga_found}")
    print(f"PAM50 genes in HiSeqV2 MISSING : {tcga_missing if tcga_missing else 'None ✓'}")

except FileNotFoundError:
    print(f"[ERROR] File not found: {TCGA_EXPR}")
except Exception as e:
    print(f"[ERROR] {e}")

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  VERIFICATION SUMMARY")
print(SEP)
print(f"\n  Visium HD PAM50 genes available : {len(found)}/4  {found}")
print(f"  Visium HD PAM50 genes missing   : {len(missing)}/4  {missing if missing else 'None'}")
print(f"\n  → Ready for step_12_pam50_integration.py: {'YES ✓' if not missing else 'PARTIAL — check missing genes'}")
print(f"\n[STEP 12A COMPLETE]\n")
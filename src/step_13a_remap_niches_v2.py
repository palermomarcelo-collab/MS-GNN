"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
STEP 13A v2 — Per-Bin Signature-Based Niche Remapping
MS-GNN Post-Doctoral Pipeline | Marcelo Benedeti Palermo | UNISINOS
================================================================================

WHY V2:
   The previous cluster-based remapping (v1) failed because Leiden produced
   very different cluster boundaries across runs. All three target Phase G
   niches mapped to the same tiny current cluster, causing label conflicts.

NEW APPROACH:
   Skip clustering entirely. Use the Phase G signatures DIRECTLY to assign
   niche identity to each RNA bin via gene-set enrichment scoring, then
   propagate labels to cells via nearest-neighbor.

ALGORITHM:
   1. Load Visium HD RNA, normalize, log-transform
   2. For each Phase G niche signature, score every RNA bin using sc.tl.score_genes
      (controls for background expression — produces standardized scores)
   3. For each bin: identify its highest-scoring niche
   4. Threshold: only assign if (a) it's one of the target niches {4, 7, 19}
      AND (b) the score is positive (above random expectation)
   5. Map labeled bins back to cells via cKDTree
   6. Save the new niche column

OUTPUTS:
   cellular_nodes_with_niches.parquet (updated)
      - niche_leiden_raw : original Leiden labels (preserved)
      - niche            : assignments from signature scoring
   bin_signature_scores.csv          : per-bin scores for QC
   bin_assignment_diagnostics.txt    : score distributions and counts
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE          = Path("/Volumes/PostDoc")
NODES_CACHED  = BASE / "phase_colocalization_outputs/cellular_nodes_with_niches.parquet"
SIGNATURES    = BASE / "phase_g_outputs/niche_gene_signatures.csv"
RNA_H5        = BASE / "scanpy_8um_dataset/filtered_feature_bc_matrix.h5"
POSITIONS     = BASE / "scanpy_8um_dataset/spatial/tissue_positions.parquet"
OUT_DIR       = BASE / "phase_colocalization_outputs"
OUT_DIR.mkdir(exist_ok=True)

# Target Phase G niches
TARGET_NICHES   = [4, 7, 19]
SIGNATURE_SIZE  = 50
MIN_SCORE       = 0.0   # only assign if signature is enriched above random

REPORT = []
def log(msg=""):
    print(msg)
    REPORT.append(str(msg))

def section(title):
    bar = "=" * 72
    log(f"\n{bar}\n  {title}\n{bar}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load Cached Cell Data and Phase G Signatures
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 1 — Load Data")

if not NODES_CACHED.exists():
    raise FileNotFoundError(
        f"Cache missing: {NODES_CACHED}\n"
        "Run step_13_colocalization.py first to create the initial cache."
    )

nodes_df = pd.read_parquet(str(NODES_CACHED))

# Reset niche column from previous v1 attempt — work from raw Leiden labels
if "niche_leiden_raw" in nodes_df.columns:
    log("Resetting from preserved 'niche_leiden_raw' column")
    nodes_df["niche"] = nodes_df["niche_leiden_raw"].copy()
else:
    log("Preserving current 'niche' column as 'niche_leiden_raw'")
    nodes_df["niche_leiden_raw"] = nodes_df["niche"].copy()

log(f"Loaded: {len(nodes_df):,} cells")

# Phase G signatures
df_sig = pd.read_csv(str(SIGNATURES))
niche_sig_cols = [c for c in df_sig.columns if c.endswith("_n")]
all_signatures = {}
for col in niche_sig_cols:
    pg_id = int(col.split("_")[0])
    genes = df_sig[col].head(SIGNATURE_SIZE).dropna().tolist()
    all_signatures[pg_id] = genes
log(f"Phase G niches with signatures: {sorted(all_signatures.keys())}")

for n in TARGET_NICHES:
    log(f"  Niche {n:>2}: top 5 markers = {all_signatures[n][:5]}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Load and Normalize RNA
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 2 — Load and Normalize Visium HD RNA")

log(f"Loading: {RNA_H5}")
adata = sc.read_10x_h5(str(RNA_H5))
adata.var_names_make_unique()
log(f"Shape: {adata.n_obs:,} bins × {adata.n_vars:,} genes")

sc.pp.normalize_total(adata, inplace=True)
sc.pp.log1p(adata)
log("Normalized (normalize_total + log1p)")

# Align to in-tissue bins
positions = pd.read_parquet(str(POSITIONS))
positions.set_index("barcode", inplace=True)
positions = positions[positions["in_tissue"] == 1]
common = adata.obs_names.intersection(positions.index)
adata = adata[common].copy()
positions = positions.loc[common].copy()
log(f"In-tissue bins after alignment: {adata.n_obs:,}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Score Each Bin Against Each Phase G Signature
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 3 — Compute Signature Scores Per Bin")

# Score against ALL Phase G niches — not just our targets — so we can detect
# when a bin actually belongs to a non-target niche
log("Computing scores via scanpy sc.tl.score_genes for ALL Phase G niches...")
log("(This may take 2-3 minutes for ~25 signatures × ~470k bins)\n")

score_columns = []
for pg_niche, genes in sorted(all_signatures.items()):
    genes_in_data = [g for g in genes if g in adata.var_names]
    if len(genes_in_data) < 10:
        log(f"  Niche {pg_niche:>2}: only {len(genes_in_data)} genes in data — skipping")
        continue
    score_name = f"score_niche_{pg_niche}"
    sc.tl.score_genes(adata, gene_list=genes_in_data,
                      score_name=score_name, use_raw=False)
    score_columns.append((pg_niche, score_name))

log(f"\nScored {len(score_columns)} Phase G niches against {adata.n_obs:,} bins")

# Build per-bin score matrix as a DataFrame for clarity
score_df = pd.DataFrame(
    {f"niche_{nid}": adata.obs[col].values for nid, col in score_columns},
    index=adata.obs_names
)
log(f"\nScore distribution summary (only target niches):")
for n in TARGET_NICHES:
    col = f"niche_{n}"
    if col in score_df.columns:
        s = score_df[col]
        log(f"  Niche {n:>2}: mean={s.mean():.3f}  std={s.std():.3f}  "
            f"min={s.min():.3f}  max={s.max():.3f}  "
            f"n_pos={int((s > 0).sum()):,}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Assign Each Bin to its Top-Scoring Phase G Niche
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 4 — Per-Bin Niche Assignment")

# Build full score matrix for argmax across ALL Phase G niches
all_niche_ids = [nid for nid, _ in score_columns]
score_matrix = np.column_stack([adata.obs[col].values for _, col in score_columns])
# score_matrix.shape = (n_bins, n_phase_g_niches)

# For each bin, find Phase G niche with highest score
best_niche_idx = score_matrix.argmax(axis=1)
best_niche_id  = np.array([all_niche_ids[i] for i in best_niche_idx])
best_score     = score_matrix[np.arange(len(score_matrix)), best_niche_idx]

# Assign label: ONLY if top niche is in target set AND score > MIN_SCORE
bin_labels = np.full(adata.n_obs, -1, dtype=int)
for target in TARGET_NICHES:
    mask = (best_niche_id == target) & (best_score > MIN_SCORE)
    bin_labels[mask] = target

log("\nBin-level assignments:")
for nid in TARGET_NICHES + [-1]:
    cnt = int((bin_labels == nid).sum())
    label = f"Niche {nid}" if nid >= 0 else "Unassigned (other niche or no enrichment)"
    log(f"  {label:<55} n={cnt:>7,}  ({100*cnt/len(bin_labels):.2f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Propagate Bin Labels to Cells
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 5 — Propagate Bin Labels to Cells via cKDTree")

bin_coords  = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
cell_coords = nodes_df[["x_coord", "y_coord"]].to_numpy()

# For each cell, find its nearest bin
tree = cKDTree(bin_coords)
distances, nearest_bin_idx = tree.query(cell_coords, k=1)
log(f"Cell-to-nearest-bin distances: median={np.median(distances):.1f}, "
    f"max={distances.max():.1f} (pixels)")

# Each cell inherits the label of its nearest bin
cell_niche = bin_labels[nearest_bin_idx]
nodes_df["niche"] = cell_niche

log("\nCell-level assignments (final):")
for nid in TARGET_NICHES + [-1]:
    cnt = int((nodes_df["niche"] == nid).sum())
    label = f"Niche {nid}" if nid >= 0 else "Unassigned"
    log(f"  {label:<12} n={cnt:>7,} cells  ({100*cnt/len(nodes_df):.2f}%)")

# Validate sizes are biologically reasonable
small_niches = [nid for nid in TARGET_NICHES if (nodes_df["niche"] == nid).sum() < 100]
if small_niches:
    log(f"\n[WARNING] Some target niches have <100 cells: {small_niches}")
    log("This could indicate the signature is poorly differentiated in this sample.")
    log("Inspect bin_signature_scores.csv to investigate.")
else:
    log("\n[SUCCESS] All target niches have substantial cell counts.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Save Updated Parquet + Diagnostics
# ══════════════════════════════════════════════════════════════════════════════
section("STEP 6 — Save Outputs")

nodes_df.to_parquet(str(NODES_CACHED))
log(f"Updated cache saved → {NODES_CACHED.name}")
log("Columns:")
for c in nodes_df.columns:
    log(f"  - {c}")

# Save score diagnostics
score_df.to_csv(OUT_DIR / "bin_signature_scores.csv")
log(f"\nPer-bin scores saved → bin_signature_scores.csv")

# Score distribution histogram
fig, axes = plt.subplots(1, len(TARGET_NICHES), figsize=(15, 4.5), sharey=True)
for ax, n in zip(axes, TARGET_NICHES):
    col = f"niche_{n}"
    if col not in score_df.columns:
        continue
    s = score_df[col].values
    ax.hist(s, bins=80, color="#1976D2", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="#212121", linestyle="--", linewidth=1.2,
               label="Score = 0 (random)")
    threshold_count = int((bin_labels == n).sum())
    ax.set_title(f"Niche {n} signature scores\n"
                 f"{threshold_count:,} bins assigned (score > 0 AND top niche)",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Signature score")
    ax.set_ylabel("# bins")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

fig.suptitle("Phase G Niche Signature Score Distributions per Bin\n"
             "(scanpy sc.tl.score_genes, normalized vs random reference set)",
             fontsize=11, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "signature_score_distributions.pdf",
            dpi=150, bbox_inches="tight")
plt.close()
log("Score distribution plot saved → signature_score_distributions.pdf")

# Final report
report_path = OUT_DIR / "remap_v2_summary_report.txt"
with open(report_path, "w") as fh:
    fh.write("\n".join(REPORT))
log(f"\nReport saved → {report_path.name}")

log("\n[STEP 13A v2 COMPLETE]")
log("Next step: re-run step_13_colocalization.py to generate the actual co-localization analysis")
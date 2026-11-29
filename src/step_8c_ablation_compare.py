"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
ABLATION COMPARISON — MS-GNN vs Transcriptomics-Only Baseline
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Comprehensive quantitative comparison between the full MS-GNN model and
    the transcriptomics-only ablation baseline trained by
    step_8b_ablation_transcriptomics_only.py.

    Answers the reviewer's fundamental question:
        "Does the multimodal GNN architecture actually add information beyond
         simply clustering the genes?"

Key design decisions (reflecting file-schema realities discovered during
prototyping):
    - MS-GNN's manuscript niche numbering is not preserved in any single parquet
      on disk (phase_g_niche_labels.parquet has 38 raw Leiden clusters with a
      different numbering; the co-localization parquet has only Niches 4/7/19
      populated). Rather than depend on files with unclear provenance, we
      RECONSTRUCT the MS-GNN clustering by re-running Leiden on the saved
      MS-GNN embeddings (cellular_embeddings.npy) with the parameters
      documented in step_9 (resolution=0.5, k=15, seed=42). This gives us an
      apples-to-apples comparison: both models processed by identical Leiden.
    - The co-localization parquet's Niche 4/7/19 assignments are still used as
      a cross-check: after Leiden re-run on MS-GNN embeddings, we verify that
      the resulting clusters recapitulate these three known prognostic niches
      by cell-level Jaccard overlap.
    - MS-GNN's signatures CSV is in wide format ({niche_id}_n, _l, _p triples
      per niche). We transform it to long format internally for uniform handling.
    - Coordinates come from the step_4 output (cellular_nodes.parquet), which
      has all 95,268 nuclei with y_coord/x_coord columns.

Metrics computed (following reviewer's explicit list):
    1. Reconstruction MSE (already known from Optuna DBs)
    2. Number of clusters found by each model
    3. Silhouette scores
    4. ARI / NMI between reconstructed MS-GNN clusters and baseline clusters
    5. Spatial autocorrelation (Moran's I + Geary's C)
    6. Recovery of the four prognostic niches (4, 6, 7, 19) by signature overlap
    7. Spatial segregation of baseline's Niche-19-analog vs Niche-7-analog
    8. Baseline gene signatures extraction (output CSV used by step_8d)

Inputs:
    /Volumes/PostDoc/cellular_embeddings.npy                                (MS-GNN)
    /Volumes/PostDoc/scanpy_8um_dataset/extracted_features/cellular_nodes.parquet
    /Volumes/PostDoc/phase_colocalization_outputs/cellular_nodes_with_niches.parquet
    /Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv              (wide fmt)
    /Volumes/PostDoc/scanpy_8um_dataset/extracted_features/multimodal_graph.pt
    /Volumes/PostDoc/ablation/transcriptomics_only_embeddings.npy           (baseline)

Outputs:
    /Volumes/PostDoc/ablation/comparison/comparison_metrics.json
    /Volumes/PostDoc/ablation/comparison/comparison_summary.txt
    /Volumes/PostDoc/ablation/comparison/ms_gnn_reconstructed_clusters.parquet
    /Volumes/PostDoc/ablation/comparison/baseline_cluster_assignments.parquet
    /Volumes/PostDoc/ablation/comparison/baseline_gene_signatures.csv

USAGE:
    python3 step_8c_ablation_compare.py

Runtime: ~5-15 minutes.
================================================================================
"""

import os
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import scanpy as sc
import anndata as ad
from scipy.spatial import cKDTree
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = Path("/Volumes/PostDoc")

MS_GNN_EMBEDDINGS_PATH = BASE_DIR / "cellular_embeddings.npy"
MS_GNN_SIGNATURES_PATH = BASE_DIR / "phase_g_outputs" / "niche_gene_signatures.csv"

# Coordinates from step_4 output (clean, no niche column).
NODES_PATH = BASE_DIR / "scanpy_8um_dataset" / "extracted_features" / "cellular_nodes.parquet"

# Cross-check: coloc parquet has verified Niche 4/7/19 for a subset of cells.
COLOC_NICHES_PATH = BASE_DIR / "phase_colocalization_outputs" / "cellular_nodes_with_niches.parquet"

# Multimodal graph (for the 2000-gene expression matrix).
GRAPH_PATH = BASE_DIR / "scanpy_8um_dataset" / "extracted_features" / "multimodal_graph.pt"

# Baseline artifacts.
BASELINE_EMBEDDINGS_PATH = BASE_DIR / "ablation" / "transcriptomics_only_embeddings.npy"

# Outputs.
OUTPUT_DIR = BASE_DIR / "ablation" / "comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_JSON = OUTPUT_DIR / "comparison_metrics.json"
SUMMARY_TXT = OUTPUT_DIR / "comparison_summary.txt"
MS_GNN_RECON_ASSIGNMENTS = OUTPUT_DIR / "ms_gnn_reconstructed_clusters.parquet"
BASELINE_ASSIGNMENTS = OUTPUT_DIR / "baseline_cluster_assignments.parquet"
BASELINE_SIGNATURES = OUTPUT_DIR / "baseline_gene_signatures.csv"

# Optuna best MSEs (known from prior training runs).
MS_GNN_MSE = 0.0186
BASELINE_MSE = 0.0221

# Prognostic niches per the manuscript (as numbered in the MS-GNN signatures CSV).
PROGNOSTIC_NICHES = [4, 6, 7, 19]

# Pixel-to-micron conversion (from scalefactors_json.json).
MICRONS_PER_PIXEL = 0.2738

# Leiden parameters (matching step_9).
LEIDEN_RESOLUTION = 0.5
KNN_K = 15
MIN_CLUSTER_SIZE = 10

# Signature-overlap top-N.
TOP_N_SIGNATURE_GENES = 50

# Spatial segregation test parameters.
NN_K_FOR_SEGREGATION = 1
N_PERMUTATIONS_SEGREGATION = 999

# Reproducibility.
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ==========================================
# 2. Utility helpers
# ==========================================
def print_header(title, char="="):
    print("\n" + char * 78)
    print(title)
    print(char * 78)


def wide_to_long_signatures(sig_wide):
    """Transform MS-GNN's wide-format signatures CSV to long format.
    Wide format: columns like '4_n', '4_l', '4_p' (name, log2fc, pval per niche).
    Long format: columns ['niche', 'rank', 'gene', 'log2fc', 'pval']."""
    records = []
    # Identify niche IDs from the '_n' columns.
    n_cols = [c for c in sig_wide.columns if c.endswith("_n")]
    niche_ids = sorted({int(c.split("_")[0]) for c in n_cols})
    for niche_id in niche_ids:
        n_col = f"{niche_id}_n"
        l_col = f"{niche_id}_l"
        p_col = f"{niche_id}_p"
        for rank_idx in range(len(sig_wide)):
            gene = sig_wide.iloc[rank_idx][n_col]
            if pd.isna(gene) or gene == "":
                continue
            records.append({
                "niche": int(niche_id),
                "rank": rank_idx + 1,
                "gene": str(gene),
                "log2fc": float(sig_wide.iloc[rank_idx][l_col]) if pd.notna(sig_wide.iloc[rank_idx][l_col]) else float("nan"),
                "pval": float(sig_wide.iloc[rank_idx][p_col]) if pd.notna(sig_wide.iloc[rank_idx][p_col]) else float("nan"),
            })
    return pd.DataFrame(records)


# ==========================================
# 3. Load artifacts
# ==========================================
def load_all_artifacts():
    print_header("Loading artifacts")

    print(f"  MS-GNN embeddings: {MS_GNN_EMBEDDINGS_PATH}")
    ms_gnn_emb = np.load(MS_GNN_EMBEDDINGS_PATH)
    print(f"    shape: {ms_gnn_emb.shape}")

    print(f"  Baseline embeddings: {BASELINE_EMBEDDINGS_PATH}")
    baseline_emb = np.load(BASELINE_EMBEDDINGS_PATH)
    print(f"    shape: {baseline_emb.shape}")
    assert ms_gnn_emb.shape[0] == baseline_emb.shape[0], "Cell count mismatch"

    print(f"  Cellular nodes (for coordinates): {NODES_PATH}")
    nodes_df = pd.read_parquet(NODES_PATH)
    print(f"    shape: {nodes_df.shape}")
    assert len(nodes_df) == ms_gnn_emb.shape[0], "Node count doesn't match embeddings"
    assert "y_coord" in nodes_df.columns and "x_coord" in nodes_df.columns, \
        "Expected y_coord and x_coord columns"
    coords = nodes_df[["x_coord", "y_coord"]].values.astype(float)
    print(f"    coordinates loaded (x_coord range: {coords[:,0].min():.0f}-{coords[:,0].max():.0f}, "
          f"y_coord range: {coords[:,1].min():.0f}-{coords[:,1].max():.0f})")

    print(f"  Coloc niches (cross-check): {COLOC_NICHES_PATH}")
    coloc_df = pd.read_parquet(COLOC_NICHES_PATH)
    coloc_niches = coloc_df["niche"].values
    coloc_counts = pd.Series(coloc_niches[coloc_niches >= 0]).value_counts().sort_index()
    print(f"    verified prognostic niches in coloc parquet:")
    for niche_id, count in coloc_counts.items():
        print(f"      Niche {niche_id}: {count} cells")

    print(f"  MS-GNN signatures (wide format): {MS_GNN_SIGNATURES_PATH}")
    ms_gnn_sig_wide = pd.read_csv(MS_GNN_SIGNATURES_PATH)
    ms_gnn_sig_long = wide_to_long_signatures(ms_gnn_sig_wide)
    print(f"    unique niches in signatures: {sorted(ms_gnn_sig_long['niche'].unique())}")
    print(f"    ({ms_gnn_sig_long['niche'].nunique()} niches x up to {TOP_N_SIGNATURE_GENES} genes each)")

    print(f"  Multimodal graph (for gene expression): {GRAPH_PATH}")
    graph_data = torch.load(GRAPH_PATH, weights_only=False)
    gene_x = graph_data.gene_x.numpy()
    print(f"    gene expression matrix shape: {gene_x.shape}")

    # Try to load HVG gene names for readable signatures.
    hvg_path = BASE_DIR / "scanpy_8um_dataset" / "hvg_genes_2000.txt"
    if hvg_path.exists():
        with open(hvg_path) as f:
            gene_names = [line.strip() for line in f if line.strip()]
        print(f"  Loaded {len(gene_names)} gene names from {hvg_path}")
    else:
        gene_names = [f"gene_{i}" for i in range(gene_x.shape[1])]
        print(f"  hvg_genes_2000.txt not found; using generic names")

    return {
        "ms_gnn_emb": ms_gnn_emb,
        "baseline_emb": baseline_emb,
        "coords": coords,
        "coloc_niches": coloc_niches,
        "ms_gnn_sig_long": ms_gnn_sig_long,
        "gene_x": gene_x,
        "gene_names": gene_names,
        "nodes_df": nodes_df,
    }


# ==========================================
# 4. Run Leiden on embeddings
# ==========================================
def run_leiden(embeddings, label):
    """Run scanpy Leiden clustering with parameters matching step_9."""
    print_header(f"Leiden clustering on {label} embeddings")

    adata = ad.AnnData(X=embeddings.astype(np.float32))
    adata.obsm["X_embedding"] = embeddings.astype(np.float32)

    print(f"  Building KNN graph (k={KNN_K})...")
    sc.pp.neighbors(adata, n_neighbors=KNN_K, use_rep="X_embedding", random_state=RANDOM_SEED)

    print(f"  Running Leiden (resolution={LEIDEN_RESOLUTION})...")
    sc.tl.leiden(
        adata,
        resolution=LEIDEN_RESOLUTION,
        random_state=RANDOM_SEED,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    raw_clusters = adata.obs["leiden"].astype(int).values

    # Filter micro-clusters (< MIN_CLUSTER_SIZE cells).
    cluster_sizes = pd.Series(raw_clusters).value_counts()
    small_clusters = cluster_sizes[cluster_sizes < MIN_CLUSTER_SIZE].index.tolist()
    if small_clusters:
        print(f"  Filtering {len(small_clusters)} micro-clusters (< {MIN_CLUSTER_SIZE} cells)")

    clusters = raw_clusters.copy()
    for sc_id in small_clusters:
        clusters[clusters == sc_id] = -1

    kept = np.unique(clusters[clusters >= 0])
    print(f"  Retained {len(kept)} clusters after filtering")
    print(f"    (cells excluded as micro-clusters: {(clusters == -1).sum()})")

    return clusters


# ==========================================
# 5. MS-GNN reconstruction sanity check
# ==========================================
def sanity_check_ms_gnn_reconstruction(ms_gnn_recon, coloc_niches):
    """Verify that our Leiden re-run on MS-GNN embeddings recapitulates the
    manuscript's Niche 4/7/19 assignments (from the coloc parquet).
    We do not assume ID matching — we search for the reconstructed cluster
    with maximum cell-level Jaccard overlap with each manuscript niche."""
    print_header("Sanity check: MS-GNN reconstruction vs coloc parquet")

    sanity = {}
    for prog_niche in [4, 7, 19]:
        manuscript_mask = (coloc_niches == prog_niche)
        n_manuscript = int(manuscript_mask.sum())
        if n_manuscript == 0:
            sanity[str(prog_niche)] = {"warning": f"no cells with coloc niche {prog_niche}"}
            continue

        best_jaccard = -1.0
        best_recon_id = None
        for cl in np.unique(ms_gnn_recon[ms_gnn_recon >= 0]):
            recon_mask = (ms_gnn_recon == cl)
            intersection = int(np.logical_and(manuscript_mask, recon_mask).sum())
            union = int(np.logical_or(manuscript_mask, recon_mask).sum())
            jaccard = intersection / union if union > 0 else 0.0
            if jaccard > best_jaccard:
                best_jaccard = jaccard
                best_recon_id = int(cl)

        sanity[str(prog_niche)] = {
            "manuscript_cells": n_manuscript,
            "best_reconstructed_cluster_id": best_recon_id,
            "reconstructed_cluster_size": int((ms_gnn_recon == best_recon_id).sum()) if best_recon_id is not None else 0,
            "jaccard_overlap": float(best_jaccard),
        }
        print(f"  Manuscript Niche {prog_niche} ({n_manuscript} cells):")
        print(f"    Best match in reconstructed clustering: cluster {best_recon_id}")
        print(f"    Reconstructed cluster size: {sanity[str(prog_niche)]['reconstructed_cluster_size']} cells")
        print(f"    Cell-level Jaccard: {best_jaccard:.3f}")

    return sanity


# ==========================================
# 6. Basic metrics
# ==========================================
def compute_basic_metrics(ms_gnn_emb, baseline_emb, ms_gnn_clusters, baseline_clusters):
    print_header("Computing basic comparison metrics")

    # Cluster size distribution — important for context on fragmentation.
    def size_distribution(clusters, label):
        valid = clusters[clusters >= 0]
        if len(valid) == 0:
            return {"total_clusters": 0}
        counts = pd.Series(valid).value_counts()
        return {
            "total_clusters": int(len(counts)),
            "n_clusters_with_10plus_cells": int((counts >= 10).sum()),
            "n_clusters_with_100plus_cells": int((counts >= 100).sum()),
            "n_clusters_with_1000plus_cells": int((counts >= 1000).sum()),
            "largest_cluster_size": int(counts.max()),
            "median_cluster_size": int(counts.median()),
            "smallest_cluster_size": int(counts.min()),
        }

    metrics = {
        "reconstruction_mse": {
            "ms_gnn": float(MS_GNN_MSE),
            "baseline": float(BASELINE_MSE),
            "baseline_over_ms_gnn_ratio": float(BASELINE_MSE / MS_GNN_MSE),
        },
        "num_clusters": {
            "ms_gnn": int(len(np.unique(ms_gnn_clusters[ms_gnn_clusters >= 0]))),
            "baseline": int(len(np.unique(baseline_clusters[baseline_clusters >= 0]))),
        },
        "cluster_size_distribution": {
            "ms_gnn": size_distribution(ms_gnn_clusters, "MS-GNN"),
            "baseline": size_distribution(baseline_clusters, "Baseline"),
            "interpretation": (
                "A large gap between total_clusters and n_clusters_with_100plus_cells "
                "indicates over-fragmentation: many nominally-distinct clusters are tiny "
                "fragments that likely lack biological meaning."
            ),
        },
    }
    print(f"  Number of clusters:")
    print(f"    MS-GNN (reconstructed): {metrics['num_clusters']['ms_gnn']}")
    print(f"    Baseline: {metrics['num_clusters']['baseline']}")
    print(f"  Cluster size distributions:")
    for label in ["ms_gnn", "baseline"]:
        d = metrics["cluster_size_distribution"][label]
        print(f"    {label}: total={d['total_clusters']}, >=10cells={d['n_clusters_with_10plus_cells']}, "
              f">=100={d['n_clusters_with_100plus_cells']}, >=1000={d['n_clusters_with_1000plus_cells']}, "
              f"largest={d['largest_cluster_size']}")

    # Silhouette (subsample for speed).
    subsample_size = min(20000, len(ms_gnn_clusters))
    subsample_idx = np.random.default_rng(RANDOM_SEED).choice(
        len(ms_gnn_clusters), size=subsample_size, replace=False
    )
    print(f"  Computing silhouette on {subsample_size} sampled cells...")

    ms_gnn_sub = ms_gnn_clusters[subsample_idx]
    ms_gnn_valid = ms_gnn_sub >= 0
    if ms_gnn_valid.sum() > 0 and len(np.unique(ms_gnn_sub[ms_gnn_valid])) > 1:
        sil_ms_gnn = float(silhouette_score(
            ms_gnn_emb[subsample_idx][ms_gnn_valid],
            ms_gnn_sub[ms_gnn_valid],
        ))
    else:
        sil_ms_gnn = float("nan")

    baseline_sub = baseline_clusters[subsample_idx]
    baseline_valid = baseline_sub >= 0
    if baseline_valid.sum() > 0 and len(np.unique(baseline_sub[baseline_valid])) > 1:
        sil_baseline = float(silhouette_score(
            baseline_emb[subsample_idx][baseline_valid],
            baseline_sub[baseline_valid],
        ))
    else:
        sil_baseline = float("nan")

    metrics["silhouette_score"] = {
        "ms_gnn": sil_ms_gnn,
        "baseline": sil_baseline,
        "note": f"Computed on random subsample of {subsample_size} cells (seed {RANDOM_SEED})",
    }
    print(f"    MS-GNN silhouette:   {sil_ms_gnn:.4f}")
    print(f"    Baseline silhouette: {sil_baseline:.4f}")

    # ARI and NMI on cells valid in BOTH clusterings.
    valid_both = (ms_gnn_clusters >= 0) & (baseline_clusters >= 0)
    n_valid = int(valid_both.sum())
    if n_valid > 0:
        ari = float(adjusted_rand_score(ms_gnn_clusters[valid_both], baseline_clusters[valid_both]))
        nmi = float(normalized_mutual_info_score(ms_gnn_clusters[valid_both], baseline_clusters[valid_both]))
    else:
        ari = float("nan")
        nmi = float("nan")

    metrics["cluster_concordance"] = {
        "adjusted_rand_index": ari,
        "normalized_mutual_info": nmi,
        "n_cells_compared": n_valid,
        "interpretation": (
            "ARI=0 means clusters agree only at chance level; ARI=1 means perfect agreement. "
            "NMI is normalized 0-1. Higher values here mean the baseline finds more similar "
            "clusters to MS-GNN."
        ),
    }
    print(f"  Cluster concordance (MS-GNN vs baseline):")
    print(f"    ARI: {ari:.4f}")
    print(f"    NMI: {nmi:.4f}")
    print(f"    (on {n_valid} cells valid in both clusterings)")

    return metrics


# ==========================================
# 7. Spatial autocorrelation
# ==========================================
def compute_spatial_autocorrelation(coords, ms_gnn_clusters, baseline_clusters):
    print_header("Spatial autocorrelation (Moran's I, Geary's C)")

    print(f"  Building KNN spatial graph (k={KNN_K})...")
    tree = cKDTree(coords)
    _, knn_idx = tree.query(coords, k=KNN_K + 1)
    knn_idx = knn_idx[:, 1:]

    def compute_for(assignments, name):
        n = len(assignments)
        unique = np.unique(assignments[assignments >= 0])
        morans, gearys = [], []
        for cl in tqdm(unique, desc=f"  {name}", leave=False):
            x = (assignments == cl).astype(float)
            xbar = x.mean()
            if x.std() < 1e-10:
                continue
            neighbor_vals = x[knn_idx]
            # Moran's I
            num = ((x - xbar).reshape(-1, 1) * (neighbor_vals - xbar)).sum()
            denom = ((x - xbar) ** 2).sum() * KNN_K
            if denom > 0:
                morans.append(float((n / (n * KNN_K)) * num / denom))
            # Geary's C
            diff_sq = ((x.reshape(-1, 1) - neighbor_vals) ** 2).sum()
            var_sum = ((x - xbar) ** 2).sum() * (2 * KNN_K)
            if var_sum > 0:
                gearys.append(float(((n - 1) / (2 * n * KNN_K)) * diff_sq / (var_sum / (2 * KNN_K))))
        return {
            "moran_mean": float(np.mean(morans)) if morans else float("nan"),
            "geary_mean": float(np.mean(gearys)) if gearys else float("nan"),
            "n_clusters_evaluated": len(unique),
        }

    ms_gnn_sp = compute_for(ms_gnn_clusters, "MS-GNN")
    baseline_sp = compute_for(baseline_clusters, "Baseline")

    metrics = {
        "ms_gnn": ms_gnn_sp,
        "baseline": baseline_sp,
        "interpretation": (
            "Higher Moran's I (closer to 1) = stronger spatial clustering. "
            "Lower Geary's C (closer to 0) = stronger spatial clustering. "
            "If MS-GNN and baseline have similar values, morphology+graph may "
            "not add spatial-structuring information beyond gene expression."
        ),
    }
    print(f"  MS-GNN  mean Moran's I:  {ms_gnn_sp['moran_mean']:.4f}")
    print(f"  Baseline mean Moran's I: {baseline_sp['moran_mean']:.4f}")
    print(f"  MS-GNN  mean Geary's C:  {ms_gnn_sp['geary_mean']:.4f}")
    print(f"  Baseline mean Geary's C: {baseline_sp['geary_mean']:.4f}")

    return metrics


# ==========================================
# 8. Baseline signature extraction
# ==========================================
def extract_signatures(gene_x, clusters, gene_names, label):
    """Wilcoxon rank-sum per cluster vs all others. Returns long-format DataFrame."""
    print_header(f"Extracting {label} gene signatures (Wilcoxon rank-sum)")

    valid_mask = clusters >= 0
    print(f"  Excluding {(~valid_mask).sum()} cells in micro-clusters")

    adata = ad.AnnData(X=gene_x[valid_mask].astype(np.float32))
    adata.var_names = pd.Index(gene_names[: adata.shape[1]])
    adata.obs["cluster"] = pd.Categorical(clusters[valid_mask].astype(str))

    print(f"  Running rank_genes_groups (Wilcoxon)...")
    sc.tl.rank_genes_groups(adata, groupby="cluster", method="wilcoxon", n_genes=TOP_N_SIGNATURE_GENES)

    records = []
    for group in adata.uns["rank_genes_groups"]["names"].dtype.names:
        for rank_idx in range(TOP_N_SIGNATURE_GENES):
            records.append({
                "cluster": int(group),
                "rank": rank_idx + 1,
                "gene": str(adata.uns["rank_genes_groups"]["names"][group][rank_idx]),
                "log2fc": float(adata.uns["rank_genes_groups"]["logfoldchanges"][group][rank_idx]),
                "pval": float(adata.uns["rank_genes_groups"]["pvals"][group][rank_idx]),
                "pval_adj": float(adata.uns["rank_genes_groups"]["pvals_adj"][group][rank_idx]),
            })
    return pd.DataFrame(records)


# ==========================================
# 9. Prognostic niche recovery (by signature overlap)
# ==========================================
def compute_prognostic_recovery(ms_gnn_sig_long, baseline_sigs, ms_gnn_recon_sigs, ms_gnn_recon_clusters, baseline_clusters):
    """For each prognostic niche in the MANUSCRIPT (4, 6, 7, 19), find its
    reconstructed MS-GNN counterpart by signature overlap, then find the
    baseline cluster best matching that same signature."""
    print_header("Prognostic niche recovery via signature overlap")

    recovery = {}
    for prog in PROGNOSTIC_NICHES:
        entry = {"manuscript_niche": prog}

        manuscript_genes = set(
            ms_gnn_sig_long[ms_gnn_sig_long["niche"] == prog]["gene"]
            .head(TOP_N_SIGNATURE_GENES).tolist()
        )
        if len(manuscript_genes) == 0:
            entry["warning"] = f"No manuscript signature for niche {prog}"
            recovery[str(prog)] = entry
            continue
        entry["manuscript_signature_size"] = len(manuscript_genes)

        # Find best-matching reconstructed MS-GNN cluster.
        best_ms_gnn_overlap = -1
        best_ms_gnn_cluster = None
        for cl in ms_gnn_recon_sigs["cluster"].unique():
            recon_genes = set(
                ms_gnn_recon_sigs[ms_gnn_recon_sigs["cluster"] == cl]["gene"]
                .head(TOP_N_SIGNATURE_GENES).tolist()
            )
            overlap = len(manuscript_genes & recon_genes)
            if overlap > best_ms_gnn_overlap:
                best_ms_gnn_overlap = overlap
                best_ms_gnn_cluster = int(cl)
        entry["ms_gnn_reconstructed_match"] = {
            "cluster": best_ms_gnn_cluster,
            "genes_overlap": int(best_ms_gnn_overlap),
            "jaccard": float(best_ms_gnn_overlap / (2 * TOP_N_SIGNATURE_GENES - best_ms_gnn_overlap)),
            "cluster_cell_count": int((ms_gnn_recon_clusters == best_ms_gnn_cluster).sum()) if best_ms_gnn_cluster is not None else 0,
        }

        # Find best-matching baseline cluster.
        best_baseline_overlap = -1
        best_baseline_cluster = None
        for cl in baseline_sigs["cluster"].unique():
            baseline_genes = set(
                baseline_sigs[baseline_sigs["cluster"] == cl]["gene"]
                .head(TOP_N_SIGNATURE_GENES).tolist()
            )
            overlap = len(manuscript_genes & baseline_genes)
            if overlap > best_baseline_overlap:
                best_baseline_overlap = overlap
                best_baseline_cluster = int(cl)
        entry["baseline_match"] = {
            "cluster": best_baseline_cluster,
            "genes_overlap": int(best_baseline_overlap),
            "jaccard": float(best_baseline_overlap / (2 * TOP_N_SIGNATURE_GENES - best_baseline_overlap)),
            "cluster_cell_count": int((baseline_clusters == best_baseline_cluster).sum()) if best_baseline_cluster is not None else 0,
        }

        recovery[str(prog)] = entry
        print(f"  Manuscript Niche {prog}:")
        print(f"    Reconstructed MS-GNN match: cluster {best_ms_gnn_cluster}  "
              f"({best_ms_gnn_overlap}/{TOP_N_SIGNATURE_GENES} genes, "
              f"Jaccard={entry['ms_gnn_reconstructed_match']['jaccard']:.3f})")
        print(f"    Baseline match:              cluster {best_baseline_cluster}  "
              f"({best_baseline_overlap}/{TOP_N_SIGNATURE_GENES} genes, "
              f"Jaccard={entry['baseline_match']['jaccard']:.3f})")

    return recovery


# ==========================================
# 10. Signature-based spatial segregation test
# ==========================================
def score_cells_by_signature(gene_x, gene_names, signature_genes, top_n=50):
    """Score each cell by mean z-scored expression of the top signature genes.
    Returns per-cell scores. Higher score = better match to the signature."""
    gene_name_to_idx = {name: i for i, name in enumerate(gene_names)}
    sig_indices = [gene_name_to_idx[g] for g in signature_genes[:top_n] if g in gene_name_to_idx]
    if len(sig_indices) == 0:
        return None
    # Z-score each signature gene, then average across genes per cell.
    sig_expr = gene_x[:, sig_indices]
    means = sig_expr.mean(axis=0)
    stds = sig_expr.std(axis=0)
    stds[stds < 1e-10] = 1.0
    z_scored = (sig_expr - means) / stds
    return z_scored.mean(axis=1)


def test_signature_based_segregation(
    coords, gene_x, gene_names, ms_gnn_sig_long, coloc_niches
):
    """Signature-based spatial segregation test.

    Rationale: The best-match-Leiden-cluster approach is problematic because
    a large Leiden cluster (thousands of cells) may partially match a small
    manuscript niche (hundreds of cells) by signature — testing segregation
    of the large cluster is not a true analog of testing the manuscript niche.

    Instead, this function:
    1. For MS-GNN Niches 19 and 7, gets the top 50 signature genes from the
       manuscript signatures CSV.
    2. Scores every cell by expression of those genes (z-scored, averaged).
    3. Selects the top-N cells by score (N chosen to match manuscript cell
       counts: 315 for Niche 19, 295 for Niche 7).
    4. Runs the same NN distance segregation test as the manuscript.

    This gives a direct comparison: how well can gene expression alone
    (without MS-GNN's morphology+graph) recover the segregation pattern?

    Note: this is a DATA-LEVEL test, not a MODEL-LEVEL test. It tells us
    whether the geometric segregation pattern is inherent to the gene
    expression signal itself, or whether it emerges only through
    multimodal integration.
    """
    print_header("Signature-based spatial segregation test")
    print("  Method: select top-N cells by signature score, then run NN distance test.")
    print("  This tests whether the segregation pattern is present in gene expression")
    print("  alone (independent of any clustering algorithm).")

    # Target cell counts from the manuscript coloc parquet.
    n_target_19 = int((coloc_niches == 19).sum())  # ~315
    n_target_7 = int((coloc_niches == 7).sum())   # ~295
    print(f"  Target cell counts (matching manuscript): Niche 19 = {n_target_19}, Niche 7 = {n_target_7}")

    # Get manuscript signatures.
    sig_19_genes = ms_gnn_sig_long[ms_gnn_sig_long["niche"] == 19].sort_values("rank")["gene"].tolist()
    sig_7_genes = ms_gnn_sig_long[ms_gnn_sig_long["niche"] == 7].sort_values("rank")["gene"].tolist()

    if len(sig_19_genes) == 0 or len(sig_7_genes) == 0:
        return {"error": "Missing manuscript signatures for Niche 19 or Niche 7"}

    # Score all cells.
    print(f"  Scoring 95,268 cells by signature match...")
    scores_19 = score_cells_by_signature(gene_x, gene_names, sig_19_genes, top_n=TOP_N_SIGNATURE_GENES)
    scores_7 = score_cells_by_signature(gene_x, gene_names, sig_7_genes, top_n=TOP_N_SIGNATURE_GENES)

    if scores_19 is None or scores_7 is None:
        return {"error": "Could not score cells (gene name mismatch?)"}

    # Select top-N cells by score.
    idx_19 = np.argsort(-scores_19)[:n_target_19]
    idx_7 = np.argsort(-scores_7)[:n_target_7]

    # Check overlap — if cells match both signatures well, they will be double-counted.
    overlap = len(set(idx_19) & set(idx_7))
    print(f"  Cell overlap between signature selections: {overlap} cells "
          f"({100 * overlap / min(n_target_19, n_target_7):.1f}% of smaller set)")

    # Remove overlap: assign each overlap cell to whichever signature it matches better.
    if overlap > 0:
        overlap_cells = set(idx_19) & set(idx_7)
        for c in overlap_cells:
            if scores_19[c] >= scores_7[c]:
                idx_7 = idx_7[idx_7 != c]
            else:
                idx_19 = idx_19[idx_19 != c]
        print(f"  After deduplication: Niche 19 = {len(idx_19)} cells, Niche 7 = {len(idx_7)} cells")

    coords_19 = coords[idx_19]
    coords_7 = coords[idx_7]

    if len(coords_19) < 5 or len(coords_7) < 5:
        return {"error": f"Too few cells after selection (19: {len(coords_19)}, 7: {len(coords_7)})"}

    # Observed median NN distance.
    tree7 = cKDTree(coords_7)
    dists, _ = tree7.query(coords_19, k=NN_K_FOR_SEGREGATION)
    observed_median = float(np.median(dists))

    # Permutation null.
    print(f"  Running {N_PERMUTATIONS_SEGREGATION} permutations...")
    combined = np.vstack([coords_19, coords_7])
    n19, n7 = len(coords_19), len(coords_7)
    total = n19 + n7
    rng = np.random.default_rng(RANDOM_SEED)
    perm_medians = []
    for _ in tqdm(range(N_PERMUTATIONS_SEGREGATION), desc="  permuting", leave=False):
        shuffle = rng.permutation(total)
        p19 = combined[shuffle[:n19]]
        p7 = combined[shuffle[n19:]]
        ptree = cKDTree(p7)
        pd_, _ = ptree.query(p19, k=NN_K_FOR_SEGREGATION)
        perm_medians.append(np.median(pd_))
    perm_medians = np.array(perm_medians)
    null_median = float(np.median(perm_medians))
    p_val = float((perm_medians >= observed_median).sum() / N_PERMUTATIONS_SEGREGATION)

    results = {
        "method": "signature-score-based cell selection (no clustering involved)",
        "n_niche_19_cells": int(len(coords_19)),
        "n_niche_7_cells": int(len(coords_7)),
        "signature_top_n_genes": TOP_N_SIGNATURE_GENES,
        "cell_overlap_before_dedup": int(overlap),
        "observed_median_nn_distance_pixels": observed_median,
        "observed_median_nn_distance_microns": observed_median * MICRONS_PER_PIXEL,
        "null_median_nn_distance_pixels": null_median,
        "null_median_nn_distance_microns": null_median * MICRONS_PER_PIXEL,
        "ratio_observed_over_null": float(observed_median / null_median) if null_median > 0 else float("inf"),
        "p_value": p_val,
        "n_permutations": N_PERMUTATIONS_SEGREGATION,
        "manuscript_reference": {
            "note": "Main manuscript (MS-GNN) observed 264 microns vs 120 microns null (2.2x, p<0.001)",
            "ms_gnn_observed_um": 264.0,
            "ms_gnn_null_um": 120.0,
            "ms_gnn_ratio": 2.2,
        },
        "interpretation": (
            "If the signature-based test recovers strong segregation, the geometric "
            "pattern is present in the gene expression signal itself. If it fails to "
            "recover segregation, the pattern only emerges through multimodal integration."
        ),
    }
    print(f"  Observed median NN distance: {results['observed_median_nn_distance_microns']:.1f} um "
          f"({observed_median:.0f} pixels)")
    print(f"  Null median NN distance:      {results['null_median_nn_distance_microns']:.1f} um "
          f"({null_median:.0f} pixels)")
    print(f"  Ratio (observed/null):        {results['ratio_observed_over_null']:.2f}x")
    print(f"  Permutation p-value:          {p_val:.4f}")

    return results


# ==========================================
# 11. Write reports
# ==========================================
def write_reports(all_metrics, ms_gnn_recon_clusters, baseline_clusters, baseline_sigs):
    print_header("Writing reports")

    pd.DataFrame({"ms_gnn_reconstructed_cluster": ms_gnn_recon_clusters}).to_parquet(MS_GNN_RECON_ASSIGNMENTS)
    print(f"  MS-GNN reconstructed cluster assignments: {MS_GNN_RECON_ASSIGNMENTS}")

    pd.DataFrame({"baseline_cluster": baseline_clusters}).to_parquet(BASELINE_ASSIGNMENTS)
    print(f"  Baseline cluster assignments: {BASELINE_ASSIGNMENTS}")

    baseline_sigs.to_csv(BASELINE_SIGNATURES, index=False)
    print(f"  Baseline gene signatures: {BASELINE_SIGNATURES}")

    with open(METRICS_JSON, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"  Metrics JSON: {METRICS_JSON}")

    lines = []
    lines.append("=" * 78)
    lines.append("ABLATION COMPARISON: MS-GNN vs Transcriptomics-Only Baseline")
    lines.append("=" * 78)
    lines.append("")
    lines.append("NOTE ON MS-GNN REFERENCE CLUSTERING")
    lines.append("  The MS-GNN clustering used for this comparison was RECONSTRUCTED by")
    lines.append("  re-running Leiden (resolution=0.5, k=15, seed=42) on the saved MS-GNN")
    lines.append("  embeddings, because the manuscript's exact 18-niche assignment file")
    lines.append("  was not directly available on disk. Sanity check below verifies that")
    lines.append("  the reconstructed clustering recapitulates Niches 4/7/19 from the")
    lines.append("  co-localization parquet (used as ground truth for those niches).")
    lines.append("")

    lines.append("SANITY CHECK — MS-GNN reconstruction vs co-localization parquet")
    sanity = all_metrics.get("sanity", {})
    for k, v in sanity.items():
        if "warning" in v:
            lines.append(f"  Niche {k}: WARNING - {v['warning']}")
        else:
            lines.append(f"  Niche {k}: reconstructed cluster {v['best_reconstructed_cluster_id']} "
                         f"({v['reconstructed_cluster_size']} cells vs {v['manuscript_cells']} manuscript cells), "
                         f"Jaccard={v['jaccard_overlap']:.3f}")
    lines.append("")

    lines.append("1. RECONSTRUCTION MSE")
    lines.append(f"   MS-GNN (full model):    {MS_GNN_MSE:.4f}")
    lines.append(f"   Transcriptomics-only:   {BASELINE_MSE:.4f}")
    lines.append(f"   Baseline is {(BASELINE_MSE/MS_GNN_MSE - 1)*100:.1f}% higher than MS-GNN")
    lines.append("")

    lines.append("2. NUMBER OF CLUSTERS FOUND")
    lines.append(f"   MS-GNN (reconstructed): {all_metrics['basic']['num_clusters']['ms_gnn']}")
    lines.append(f"   Baseline:               {all_metrics['basic']['num_clusters']['baseline']}")
    lines.append("")

    lines.append("3. SILHOUETTE SCORES")
    lines.append(f"   MS-GNN:   {all_metrics['basic']['silhouette_score']['ms_gnn']:.4f}")
    lines.append(f"   Baseline: {all_metrics['basic']['silhouette_score']['baseline']:.4f}")
    lines.append("")

    lines.append("4. CLUSTER CONCORDANCE (MS-GNN vs baseline)")
    lines.append(f"   ARI: {all_metrics['basic']['cluster_concordance']['adjusted_rand_index']:.4f}")
    lines.append(f"   NMI: {all_metrics['basic']['cluster_concordance']['normalized_mutual_info']:.4f}")
    lines.append(f"   Cells compared: {all_metrics['basic']['cluster_concordance']['n_cells_compared']}")
    lines.append("")

    lines.append("5. SPATIAL AUTOCORRELATION")
    lines.append(f"   MS-GNN mean Moran's I:  {all_metrics['spatial']['ms_gnn']['moran_mean']:.4f}")
    lines.append(f"   Baseline mean Moran's I: {all_metrics['spatial']['baseline']['moran_mean']:.4f}")
    lines.append(f"   MS-GNN mean Geary's C:  {all_metrics['spatial']['ms_gnn']['geary_mean']:.4f}")
    lines.append(f"   Baseline mean Geary's C: {all_metrics['spatial']['baseline']['geary_mean']:.4f}")
    lines.append("")

    lines.append("6. PROGNOSTIC NICHE RECOVERY (by signature overlap)")
    for k, v in all_metrics["recovery"].items():
        if "warning" in v:
            lines.append(f"   Niche {k}: WARNING - {v['warning']}")
            continue
        lines.append(f"   Manuscript Niche {k}:")
        m = v["ms_gnn_reconstructed_match"]
        lines.append(f"      Reconstructed MS-GNN match: cluster {m['cluster']}  "
                     f"{m['genes_overlap']}/{TOP_N_SIGNATURE_GENES} genes, "
                     f"Jaccard={m['jaccard']:.3f}, {m['cluster_cell_count']} cells")
        b = v["baseline_match"]
        lines.append(f"      Baseline match:             cluster {b['cluster']}  "
                     f"{b['genes_overlap']}/{TOP_N_SIGNATURE_GENES} genes, "
                     f"Jaccard={b['jaccard']:.3f}, {b['cluster_cell_count']} cells")
    lines.append("")

    lines.append("7. SPATIAL SEGREGATION — signature-based cell selection")
    lines.append("   (Selects cells by manuscript signature score, not by any clustering.")
    lines.append("    Tests whether the geometric pattern is present in the gene expression")
    lines.append("    signal itself, independent of the clustering algorithm.)")
    seg = all_metrics["segregation"]
    if "error" in seg:
        lines.append(f"   {seg['error']}")
    else:
        lines.append(f"   Niche 19 cells selected: {seg['n_niche_19_cells']}")
        lines.append(f"   Niche 7 cells selected:  {seg['n_niche_7_cells']}")
        lines.append(f"   Cell overlap (before dedup): {seg['cell_overlap_before_dedup']}")
        lines.append(f"   Observed median NN distance: {seg['observed_median_nn_distance_microns']:.1f} um")
        lines.append(f"   Null median NN distance:      {seg['null_median_nn_distance_microns']:.1f} um")
        lines.append(f"   Ratio (observed/null):        {seg['ratio_observed_over_null']:.2f}x")
        lines.append(f"   Permutation p-value:          {seg['p_value']:.4f}")
        ref = seg["manuscript_reference"]
        lines.append(f"   ---")
        lines.append(f"   MS-GNN manuscript reference:")
        lines.append(f"      {ref['ms_gnn_observed_um']:.0f} um observed vs {ref['ms_gnn_null_um']:.0f} um null "
                     f"({ref['ms_gnn_ratio']:.1f}x, p<0.001)")
    lines.append("")

    lines.append("8. CLUSTER SIZE DISTRIBUTIONS (context for over-fragmentation)")
    for label in ["ms_gnn", "baseline"]:
        d = all_metrics["basic"]["cluster_size_distribution"][label]
        lines.append(f"   {label}:")
        lines.append(f"      Total clusters:           {d['total_clusters']}")
        lines.append(f"      With >= 10 cells:         {d['n_clusters_with_10plus_cells']}")
        lines.append(f"      With >= 100 cells:        {d['n_clusters_with_100plus_cells']}")
        lines.append(f"      With >= 1000 cells:       {d['n_clusters_with_1000plus_cells']}")
        lines.append(f"      Largest cluster size:     {d['largest_cluster_size']} cells")
        lines.append(f"      Median cluster size:      {d['median_cluster_size']} cells")
    lines.append("")

    lines.append("=" * 78)
    lines.append("Next step: Run step_8d_ablation_tcga_baseline.py for TCGA prognostic")
    lines.append("comparison using the baseline_gene_signatures.csv output above.")
    lines.append("=" * 78)

    summary_text = "\n".join(lines)
    with open(SUMMARY_TXT, "w") as f:
        f.write(summary_text)
    print(f"  Summary text: {SUMMARY_TXT}")
    print()
    print(summary_text)


# ==========================================
# 12. Main
# ==========================================
def main():
    artifacts = load_all_artifacts()

    # Reconstruct MS-GNN clustering + run baseline clustering.
    ms_gnn_recon_clusters = run_leiden(artifacts["ms_gnn_emb"], "MS-GNN")
    baseline_clusters = run_leiden(artifacts["baseline_emb"], "Baseline")

    # Sanity check that the reconstruction captures the manuscript's Niche 4/7/19.
    sanity = sanity_check_ms_gnn_reconstruction(ms_gnn_recon_clusters, artifacts["coloc_niches"])

    # Basic metrics.
    basic = compute_basic_metrics(
        artifacts["ms_gnn_emb"],
        artifacts["baseline_emb"],
        ms_gnn_recon_clusters,
        baseline_clusters,
    )

    # Spatial autocorrelation.
    spatial = compute_spatial_autocorrelation(
        artifacts["coords"],
        ms_gnn_recon_clusters,
        baseline_clusters,
    )

    # Extract signatures for BOTH clusterings so we can compare on equal footing.
    ms_gnn_recon_sigs = extract_signatures(
        artifacts["gene_x"], ms_gnn_recon_clusters, artifacts["gene_names"], "MS-GNN reconstructed"
    )
    baseline_sigs = extract_signatures(
        artifacts["gene_x"], baseline_clusters, artifacts["gene_names"], "Baseline"
    )

    # Prognostic recovery: match manuscript signatures to both clusterings.
    recovery = compute_prognostic_recovery(
        artifacts["ms_gnn_sig_long"],
        baseline_sigs,
        ms_gnn_recon_sigs,
        ms_gnn_recon_clusters,
        baseline_clusters,
    )

    # Spatial segregation test — signature-based (not cluster-based).
    segregation = test_signature_based_segregation(
        artifacts["coords"],
        artifacts["gene_x"],
        artifacts["gene_names"],
        artifacts["ms_gnn_sig_long"],
        artifacts["coloc_niches"],
    )

    all_metrics = {
        "sanity": sanity,
        "basic": basic,
        "spatial": spatial,
        "recovery": recovery,
        "segregation": segregation,
    }

    write_reports(all_metrics, ms_gnn_recon_clusters, baseline_clusters, baseline_sigs)


if __name__ == "__main__":
    main()

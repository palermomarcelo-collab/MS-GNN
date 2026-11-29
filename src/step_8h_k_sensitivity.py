"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
K sensitivity analysis for MS-GNN Leiden clustering
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Addresses reviewer / supervisor request #9: test whether the manuscript's
    prognostic niches (Niche 19 harmful, Niche 7 protective) are robustly
    recovered across different values of the k-nearest-neighbors parameter
    used by Leiden clustering, or whether they emerge only at the current
    K = 15 setting.

Methodology:
    For each K in {3, 5, 8, 10, 15, 20, 30}:
      1. Build k-NN graph on the MS-GNN embeddings using scanpy with
         n_neighbors = K, same random_state = 42.
      2. Run Leiden clustering with resolution = 0.5 (matching the current
         pipeline).
      3. Filter micro-clusters (< 10 cells) to label -1.
      4. For each resulting cluster, extract the top 50 marker genes via
         scanpy's rank_genes_groups (Wilcoxon rank-sum, same as pipeline).
      5. For each cluster, compute Jaccard overlap of its top-50 markers
         against (a) the manuscript's Niche 19 signature, (b) Niche 7
         signature. Record the best-matching cluster per manuscript niche.
      6. Compute Moran's I across clusters as a spatial-coherence summary,
         using each cell's k = 15 nearest spatial neighbors (independent
         of the clustering K).

Interpretation framework:
    - If best-match Jaccard is STABLE across K (even if absolute value is
      modest), the parameter is robust: the paper's findings don't depend
      on a specific K choice.
    - If best-match Jaccard PEAKS at K = 15 and drops substantially at
      other K's, the finding is K-specific and needs honest reporting.
    - If best-match Jaccard is low at ALL K's, this is consistent with
      what we already observed in step_8c: the manuscript's 18-niche
      assignment uses filtering beyond vanilla Leiden, so direct re-
      clustering under-recovers specific niches regardless of K.

Reference baselines (from earlier analyses):
    - step_8c Leiden re-run at K = 15 gave 36 clusters, best Niche 19
      Jaccard = 0.149, best Niche 7 Jaccard = 0.022.
    - The manuscript's 18 niches include additional filtering not present
      in vanilla Leiden.

Inputs:
    /Volumes/PostDoc/cellular_embeddings.npy
    /Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv
    /Volumes/PostDoc/scanpy_8um_dataset/extracted_features/multimodal_graph.pt
    /Volumes/PostDoc/scanpy_8um_dataset/extracted_features/cellular_nodes.parquet
    /Volumes/PostDoc/scanpy_8um_dataset/hvg_genes_2000.txt

Outputs:
    /Volumes/PostDoc/ablation/comparison/k_sensitivity/k_sensitivity_results.csv
    /Volumes/PostDoc/ablation/comparison/k_sensitivity/k_sensitivity_summary.txt

USAGE:
    python3 step_8h_k_sensitivity.py

Runtime: ~15-25 minutes (dominated by scanpy neighbors + rank_genes_groups
at each K).
================================================================================
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
sc.settings.verbosity = 0


# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = Path("/Volumes/PostDoc")

EMBEDDINGS_PATH = BASE_DIR / "cellular_embeddings.npy"
SIGNATURES_PATH = BASE_DIR / "phase_g_outputs" / "niche_gene_signatures.csv"
GRAPH_PATH = BASE_DIR / "scanpy_8um_dataset" / "extracted_features" / "multimodal_graph.pt"
NODES_PATH = BASE_DIR / "scanpy_8um_dataset" / "extracted_features" / "cellular_nodes.parquet"
GENES_PATH = BASE_DIR / "scanpy_8um_dataset" / "hvg_genes_2000.txt"

OUTPUT_DIR = BASE_DIR / "ablation" / "comparison" / "k_sensitivity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = OUTPUT_DIR / "k_sensitivity_results.csv"
SUMMARY_TXT = OUTPUT_DIR / "k_sensitivity_summary.txt"

# K values to test (current pipeline uses K = 15).
K_VALUES = [3, 5, 8, 10, 15, 20, 30]
LEIDEN_RESOLUTION = 0.5
RANDOM_SEED = 42
MIN_CLUSTER_SIZE = 10
SIGNATURE_SIZE = 50
PROGNOSTIC_NICHES = [19, 7]        # Focus niches for recovery
SPATIAL_K_FOR_MORAN = 15           # Fixed; measures spatial coherence of labels


# ==========================================
# 2. Helpers
# ==========================================
def print_header(title, char="="):
    print("\n" + char * 78)
    print(title)
    print(char * 78)


def jaccard(set_a, set_b):
    """Standard Jaccard index."""
    sa, sb = set(set_a), set(set_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ==========================================
# 3. Load everything
# ==========================================
def load_all():
    print("Loading MS-GNN embeddings, genes, coordinates, signatures...")
    embeddings = np.load(EMBEDDINGS_PATH)
    print(f"  embeddings: {embeddings.shape}")

    graph_data = torch.load(GRAPH_PATH, weights_only=False, map_location='cpu')
    # The multimodal graph stores:
    #   .x        -> morphology features (shape [N, 9])
    #   .gene_x   -> gene expression (shape [N, 2000])  <-- what we want
    #   .pos      -> spatial coordinates
    #   .edge_index -> spatial adjacency graph
    if hasattr(graph_data, 'gene_x') and graph_data.gene_x is not None:
        gene_x = graph_data.gene_x.cpu().numpy()
    elif isinstance(graph_data, dict) and 'gene_x' in graph_data:
        gene_x = graph_data['gene_x'].cpu().numpy()
    else:
        raise KeyError(
            "Could not find gene expression matrix (expected attribute 'gene_x' on the "
            f"loaded graph). Found attributes: {[a for a in dir(graph_data) if not a.startswith('_')][:20]}"
        )
    print(f"  gene expression: {gene_x.shape}")

    gene_names = Path(GENES_PATH).read_text().strip().split("\n")
    print(f"  gene names: {len(gene_names)}")

    # Defensive shape check to catch loader mistakes immediately rather than failing
    # deep inside scanpy with a cryptic error.
    if gene_x.shape[1] != len(gene_names):
        raise ValueError(
            f"Gene matrix has {gene_x.shape[1]} features but {len(gene_names)} gene names loaded. "
            "This almost certainly means the wrong attribute was pulled from the graph file."
        )

    nodes_df = pd.read_parquet(NODES_PATH)
    coords = nodes_df[['y_coord', 'x_coord']].values
    print(f"  coordinates: {coords.shape}")

    sigs_wide = pd.read_csv(SIGNATURES_PATH)
    # Convert to long format: columns are {niche}_n (name), {niche}_l (log2fc), {niche}_p (pval)
    sig_dict = {}
    niche_cols = [c for c in sigs_wide.columns if c.endswith("_n")]
    niche_ids = sorted({int(c.split("_")[0]) for c in niche_cols})
    for n in niche_ids:
        col = f"{n}_n"
        if col in sigs_wide.columns:
            genes = sigs_wide[col].dropna().astype(str).tolist()
            sig_dict[n] = [g for g in genes[:SIGNATURE_SIZE] if g.strip() != ""]
    print(f"  manuscript signatures loaded for niches: {sorted(sig_dict.keys())}")

    # Verify prognostic niches present
    for pn in PROGNOSTIC_NICHES:
        if pn not in sig_dict:
            raise KeyError(f"Prognostic niche {pn} not in signatures file")

    return {
        'embeddings': embeddings,
        'gene_x': gene_x,
        'gene_names': gene_names,
        'coords': coords,
        'manuscript_signatures': sig_dict,
    }


# ==========================================
# 4. Per-K clustering + signature extraction
# ==========================================
def cluster_at_k(embeddings, k):
    """Run scanpy neighbors + leiden at specified K."""
    adata = sc.AnnData(embeddings)
    sc.pp.neighbors(adata, n_neighbors=k, use_rep='X', random_state=RANDOM_SEED)
    sc.tl.leiden(adata, resolution=LEIDEN_RESOLUTION, random_state=RANDOM_SEED)
    clusters = adata.obs['leiden'].astype(int).values.copy()

    # Filter micro-clusters (same as pipeline).
    counts = pd.Series(clusters).value_counts()
    small_clusters = counts[counts < MIN_CLUSTER_SIZE].index.tolist()
    clusters[np.isin(clusters, small_clusters)] = -1
    return clusters


def extract_cluster_signatures(gene_x, gene_names, clusters, top_n=50):
    """Extract top-N marker genes per cluster via scanpy rank_genes_groups."""
    valid = clusters >= 0
    if valid.sum() == 0 or len(np.unique(clusters[valid])) < 2:
        return {}

    adata = sc.AnnData(gene_x[valid])
    adata.var_names = gene_names
    adata.obs['cluster'] = pd.Categorical(clusters[valid].astype(str))

    sc.tl.rank_genes_groups(adata, 'cluster', method='wilcoxon', n_genes=top_n)
    sigs = {}
    for cluster_id in adata.obs['cluster'].cat.categories:
        try:
            genes = adata.uns['rank_genes_groups']['names'][cluster_id][:top_n]
            sigs[int(cluster_id)] = [str(g) for g in genes]
        except (KeyError, IndexError):
            sigs[int(cluster_id)] = []
    return sigs


def best_jaccard_match(target_signature, cluster_signatures):
    """Find the cluster whose signature has highest Jaccard overlap with target."""
    best_cluster = None
    best_j = 0.0
    for cl, sig in cluster_signatures.items():
        j = jaccard(target_signature, sig)
        if j > best_j:
            best_j = j
            best_cluster = cl
    return best_cluster, best_j


# ==========================================
# 5. Moran's I spatial autocorrelation
# ==========================================
def compute_morans_i(coords, cluster_labels, k=15):
    """Compute Moran's I for cluster membership using k nearest spatial neighbors.
    One-hot encodes clusters and averages Moran's I across clusters."""
    valid = cluster_labels >= 0
    if valid.sum() < 20:
        return float("nan")

    coords_v = coords[valid]
    labels_v = cluster_labels[valid]

    # Spatial neighbors graph.
    tree = cKDTree(coords_v)
    _, neighbor_idx = tree.query(coords_v, k=k + 1)
    neighbor_idx = neighbor_idx[:, 1:]  # drop self

    n = len(labels_v)
    row = np.repeat(np.arange(n), k)
    col = neighbor_idx.ravel()
    W = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    W = (W + W.T) / 2  # symmetrize
    W_sum = W.sum()

    morans = []
    for cluster_id in np.unique(labels_v):
        x = (labels_v == cluster_id).astype(float)
        x_mean = x.mean()
        x_dev = x - x_mean
        num = (W @ x_dev).dot(x_dev)
        den = (x_dev ** 2).sum()
        if den > 0 and W_sum > 0:
            morans.append((n / W_sum) * (num / den))
    return float(np.mean(morans)) if morans else float("nan")


# ==========================================
# 6. Main
# ==========================================
def main():
    print_header("K sensitivity analysis for MS-GNN clustering")
    print(f"Testing K values: {K_VALUES}")
    print(f"Leiden resolution: {LEIDEN_RESOLUTION}, seed: {RANDOM_SEED}")
    print(f"Minimum cluster size: {MIN_CLUSTER_SIZE}")
    print(f"Target niches: Niche 19 (harmful) and Niche 7 (protective)")

    artifacts = load_all()

    results = []
    for k in tqdm(K_VALUES, desc="K values"):
        print_header(f"K = {k}", char="-")

        # Cluster
        print(f"  Running neighbors + Leiden at K={k}...")
        clusters = cluster_at_k(artifacts['embeddings'], k)

        valid_mask = clusters >= 0
        n_valid_cells = int(valid_mask.sum())
        n_clusters_total = int(len(np.unique(clusters[valid_mask])))
        print(f"  Clusters found: {n_clusters_total} (n={n_valid_cells} cells after micro-cluster filtering)")

        # Signatures
        print(f"  Extracting signatures (top {SIGNATURE_SIZE} genes per cluster)...")
        cluster_sigs = extract_cluster_signatures(
            artifacts['gene_x'], artifacts['gene_names'], clusters, top_n=SIGNATURE_SIZE
        )

        # Best Jaccard match per manuscript prognostic niche
        best_matches = {}
        for n_id in PROGNOSTIC_NICHES:
            target = artifacts['manuscript_signatures'][n_id]
            best_cluster, best_j = best_jaccard_match(target, cluster_sigs)
            best_matches[n_id] = {'cluster': best_cluster, 'jaccard': best_j}
            print(f"  Best match for Niche {n_id}: cluster {best_cluster}, Jaccard = {best_j:.3f}")

        # Moran's I
        print(f"  Computing Moran's I (spatial coherence)...")
        morans_i = compute_morans_i(artifacts['coords'], clusters, k=SPATIAL_K_FOR_MORAN)
        print(f"  Mean Moran's I across clusters: {morans_i:.4f}")

        row = {
            'k': k,
            'n_clusters_total': n_clusters_total,
            'n_valid_cells': n_valid_cells,
            'morans_i_mean': morans_i,
        }
        for n_id in PROGNOSTIC_NICHES:
            row[f'niche_{n_id}_best_cluster'] = best_matches[n_id]['cluster']
            row[f'niche_{n_id}_best_jaccard'] = best_matches[n_id]['jaccard']
        results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nResults saved: {RESULTS_CSV}")

    # ==========================================
    # 7. Human-readable summary
    # ==========================================
    lines = []
    lines.append("=" * 78)
    lines.append("K SENSITIVITY ANALYSIS -- MS-GNN clustering")
    lines.append("Reviewer / supervisor request #9")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"K values tested: {K_VALUES}")
    lines.append(f"Current pipeline uses K = 15 (highlighted below)")
    lines.append(f"Leiden resolution = {LEIDEN_RESOLUTION}, random seed = {RANDOM_SEED}")
    lines.append(f"Micro-cluster filter: < {MIN_CLUSTER_SIZE} cells labelled -1")
    lines.append("")

    lines.append("RESULTS TABLE:")
    lines.append(f"  {'K':>4}  {'n_clust':>7}  {'n_valid':>8}  "
                 f"{'Niche 19 J':>11}  {'Niche 7 J':>10}  {'Moran I':>10}")
    lines.append("  " + "-" * 70)
    for _, r in df.iterrows():
        marker = " *" if r['k'] == 15 else "  "
        lines.append(f"  {int(r['k']):>4}  {int(r['n_clusters_total']):>7}  "
                     f"{int(r['n_valid_cells']):>8}  "
                     f"{r['niche_19_best_jaccard']:>11.3f}  "
                     f"{r['niche_7_best_jaccard']:>10.3f}  "
                     f"{r['morans_i_mean']:>10.4f}{marker}")
    lines.append("")
    lines.append("  (* = current K used in the manuscript's pipeline)")
    lines.append("")

    # Stability metrics
    j19_values = df['niche_19_best_jaccard'].values
    j7_values = df['niche_7_best_jaccard'].values
    morans_values = df['morans_i_mean'].values

    lines.append("STABILITY SUMMARY:")
    lines.append(f"  Niche 19 Jaccard across K: min = {j19_values.min():.3f}, "
                 f"max = {j19_values.max():.3f}, "
                 f"mean = {j19_values.mean():.3f}, "
                 f"CV = {j19_values.std() / (j19_values.mean() + 1e-9) * 100:.1f}%")
    lines.append(f"  Niche 7 Jaccard across K:  min = {j7_values.min():.3f}, "
                 f"max = {j7_values.max():.3f}, "
                 f"mean = {j7_values.mean():.3f}, "
                 f"CV = {j7_values.std() / (j7_values.mean() + 1e-9) * 100:.1f}%")
    lines.append(f"  Moran's I across K:        min = {morans_values.min():.4f}, "
                 f"max = {morans_values.max():.4f}, "
                 f"mean = {morans_values.mean():.4f}")
    lines.append("")

    # Interpretation
    lines.append("INTERPRETATION:")
    lines.append("")

    # Check if K=15 is peak or stable
    j19_at_15 = df.loc[df['k'] == 15, 'niche_19_best_jaccard'].iloc[0]
    j7_at_15 = df.loc[df['k'] == 15, 'niche_7_best_jaccard'].iloc[0]
    is_peak_19 = j19_at_15 >= 0.95 * j19_values.max()
    is_peak_7 = j7_at_15 >= 0.95 * j7_values.max()

    # Stability: coefficient of variation
    cv_19 = j19_values.std() / (j19_values.mean() + 1e-9)
    cv_7 = j7_values.std() / (j7_values.mean() + 1e-9)
    stable_19 = cv_19 < 0.3
    stable_7 = cv_7 < 0.3

    if stable_19 and stable_7:
        lines.append("  RESULT: STABLE across K.")
        lines.append("  Best-match Jaccard for both prognostic niches is consistent across")
        lines.append("  all K values tested (coefficient of variation < 30%). This indicates")
        lines.append("  the manuscript's niches are robust to the choice of K and do not")
        lines.append("  depend on a specific neighborhood size.")
    elif is_peak_19 and is_peak_7 and (cv_19 > 0.3 or cv_7 > 0.3):
        lines.append("  RESULT: K-SPECIFIC PEAK at K = 15.")
        lines.append("  Best-match Jaccard for the prognostic niches peaks at K = 15 and")
        lines.append("  drops substantially at other K values. This suggests the specific")
        lines.append("  niches are most clearly resolved at K ~ 15 and would need to be")
        lines.append("  reported honestly as an optimal-K finding rather than K-robust.")
    else:
        lines.append("  RESULT: MIXED stability.")
        lines.append("  See per-niche stability metrics above. Honest reporting of the K")
        lines.append("  range in which each prognostic niche is best recovered may be needed.")
    lines.append("")

    # Note about absolute Jaccard magnitudes
    if max(j19_values.max(), j7_values.max()) < 0.3:
        lines.append("  NOTE on absolute magnitudes: all best-match Jaccard values are")
        lines.append("  modest (< 0.3). This is consistent with the step_8c sanity check")
        lines.append("  showing that direct Leiden re-clustering of the current MS-GNN")
        lines.append("  embeddings does not exactly reproduce the manuscript's 18-niche")
        lines.append("  assignment (which includes additional filtering beyond vanilla")
        lines.append("  Leiden). The sensitivity analysis therefore measures RELATIVE")
        lines.append("  robustness of niche recovery across K, not absolute reproduction.")
    lines.append("")
    lines.append("=" * 78)

    summary_text = "\n".join(lines)
    with open(SUMMARY_TXT, 'w') as f:
        f.write(summary_text)
    print(f"Summary saved: {SUMMARY_TXT}")
    print()
    print(summary_text)


if __name__ == "__main__":
    main()

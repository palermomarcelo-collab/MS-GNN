"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
STEP 13 — Spatial Co-localization Analysis (Niches 4, 7, 19)
MS-GNN Post-Doctoral Pipeline | Marcelo Benedeti Palermo | UNISINOS
================================================================================

SCIENTIFIC QUESTION:
   How are the prognostic niches spatially organized in the HER2-enriched
   Visium HD tumor?

   • Niche 19 ("Immune-excluded stromal frontier"") — harmful in HER2 (p=0.033)
   • Niche  7 (protective immune niche)            — protective in HER2 (p=0.049)
   • Niche  4 (subtype-dependent)                  — trend in Luminal A (p=0.074)

METRICS:
   1. KNN nearest-neighbor distance distributions (with permutation null)
   2. Ripley's L cross-function with Monte Carlo confidence envelopes
   3. Edge enrichment from cellular_graph.pt (permutation test)
   4. Spatial visualization (3-niche highlight maps)

INTERPRETATION KEY:
   • L(r) > envelope upper bound  → ATTRACTION   (niches co-cluster)
   • L(r) < envelope lower bound  → REPULSION    (niches avoid each other)
   • L(r) inside envelope         → INDEPENDENT  (random co-occurrence)

OUTPUTS (saved to /Volumes/PostDoc/phase_colocalization_outputs/):
   - cellular_nodes_with_niches.parquet     (cached niche assignments)
   - fig_1_spatial_overview.pdf             (all niches in tissue)
   - fig_2_knn_distance_distributions.pdf
   - fig_3_ripleys_L_cross_functions.pdf
   - fig_4_edge_enrichment_heatmap.pdf
   - colocalization_results.csv             (all stats for supplementary)
   - colocalization_summary_report.txt
================================================================================
"""

import os
import warnings
import time
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1
sns.set_style("whitegrid")
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE          = Path("/Volumes/PostDoc")
EMBEDDINGS    = BASE / "cellular_embeddings.npy"
NODES_PARQUET = BASE / "scanpy_8um_dataset/extracted_features/cellular_nodes.parquet"
GRAPH_PT      = BASE / "scanpy_8um_dataset/extracted_features/cellular_graph.pt"
OUT_DIR       = BASE / "phase_colocalization_outputs"
OUT_DIR.mkdir(exist_ok=True)
CACHED_NODES  = OUT_DIR / "cellular_nodes_with_niches.parquet"

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_NICHES = [4, 7, 19]
N_PERMUTATIONS_RIPLEY = 999
N_PERMUTATIONS_EDGE   = 1000
N_PERMUTATIONS_KNN    = 999

# Consistent niche colors (Niche 19 = harmful/pink, Niche 7 = protective/blue, Niche 4 = trend/orange)
NICHE_COLORS = {
    19: "#E91E63",   # pink — harmful/suppressive
    7:  "#1976D2",   # blue — protective
    4:  "#FF9800",   # orange — trend
}
NICHE_LABELS = {
    19: "Niche 19 (Immunosuppressive)",
    7:  "Niche 7 (Protective)",
    4:  "Niche 4 (Trend)",
}

REPORT = []
def log(msg=""):
    print(msg)
    REPORT.append(str(msg))

def section(title):
    bar = "=" * 72
    log(f"\n{bar}\n  {title}\n{bar}")

def tic():
    return time.time()
def toc(t0, label):
    log(f"  ⏱  {label}: {time.time() - t0:.1f}s")

# ══════════════════════════════════════════════════════════════════════════════
# TASK A — Load/Compute Niche Labels
# ══════════════════════════════════════════════════════════════════════════════
section("TASK A — Niche Labels (replicating Phase G Leiden clustering)")

if CACHED_NODES.exists():
    log(f"Loading cached niche assignments: {CACHED_NODES.name}")
    nodes_df = pd.read_parquet(str(CACHED_NODES))
else:
    log("No cache found — re-running Phase G Leiden clustering...")
    log(f"  Embeddings: {EMBEDDINGS}")
    log(f"  Nodes     : {NODES_PARQUET}")

    embeddings = np.load(str(EMBEDDINGS))
    nodes_df   = pd.read_parquet(str(NODES_PARQUET))
    log(f"  Embeddings shape: {embeddings.shape}")
    log(f"  Nodes shape     : {nodes_df.shape}")

    # Replicate Phase G clustering EXACTLY
    t0 = tic()
    adata = sc.AnnData(X=embeddings)
    adata.obs_names = nodes_df.index.astype(str)
    adata.obsm["spatial"] = nodes_df[["x_coord", "y_coord"]].to_numpy()

    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X")
    sc.tl.leiden(adata, resolution=0.5, key_added="spatial_niche",
                 flavor="igraph", n_iterations=2, directed=False)
    toc(t0, "Leiden clustering")

    nodes_df["niche"] = pd.to_numeric(adata.obs["spatial_niche"].values)
    nodes_df.to_parquet(str(CACHED_NODES))
    log(f"  Cached → {CACHED_NODES.name}")

# Verify niche composition
log(f"\nTotal nodes: {len(nodes_df):,}")
niche_counts = nodes_df["niche"].value_counts().sort_index()
log("\nNiche cell counts:")
for nid, cnt in niche_counts.items():
    marker = "  ★" if nid in TARGET_NICHES else "   "
    log(f"  {marker} Niche {nid:>2}: {cnt:>7,} cells  ({100*cnt/len(nodes_df):.2f}%)")

# Verify target niches are present
missing_niches = [n for n in TARGET_NICHES if n not in niche_counts.index]
if missing_niches:
    log(f"\n[ERROR] Target niches missing: {missing_niches}")
    log("Cannot continue — Leiden clustering produced different niche IDs.")
    raise SystemExit(1)

# Coordinates
coords = nodes_df[["x_coord", "y_coord"]].to_numpy()
log(f"\nCoordinate range: X=[{coords[:,0].min():.0f}, {coords[:,0].max():.0f}], "
    f"Y=[{coords[:,1].min():.0f}, {coords[:,1].max():.0f}]")

# Subsets for target niches
niche_indices = {n: np.where(nodes_df["niche"].values == n)[0]
                 for n in TARGET_NICHES}
for n in TARGET_NICHES:
    log(f"  Target Niche {n}: {len(niche_indices[n]):,} cells")

# ══════════════════════════════════════════════════════════════════════════════
# TASK B — Spatial Visualization
# ══════════════════════════════════════════════════════════════════════════════
section("TASK B — Spatial Overview")

log("Generating fig_1_spatial_overview.pdf ...")

# Single clean panel: all three prognostic niches overlaid on the tissue.
# (Previous version had a 6-sub-panel grid that became cramped and had an
# overlapping legend when composited into manuscript Figure 5. This single
# overlay is cleaner and more legible at journal print size.)
fig, ax_main = plt.subplots(figsize=(11, 8), facecolor="white")

# Background: all cells in light grey
ax_main.scatter(coords[:, 0], coords[:, 1], c="#E0E0E0", s=0.3,
                alpha=0.4, rasterized=True, zorder=1)

# Overlay the three prognostic niches
for nid in TARGET_NICHES:
    idx = niche_indices[nid]
    ax_main.scatter(coords[idx, 0], coords[idx, 1],
                    c=NICHE_COLORS[nid], s=6, alpha=0.8,
                    rasterized=True, zorder=3,
                    label=f"{NICHE_LABELS[nid]}  (n={len(idx):,})")

ax_main.set_aspect("equal")
ax_main.invert_yaxis()
ax_main.set_xticks([]); ax_main.set_yticks([])
for spine in ["top", "right", "bottom", "left"]:
    ax_main.spines[spine].set_visible(False)

# Legend moved to LOWER-LEFT (out of the tissue, which fills the upper-right),
# with larger fonts for visibility at composite size.
ax_main.legend(markerscale=3, fontsize=14, loc="lower left",
               framealpha=0.95, title="Prognostic niche", title_fontsize=15,
               edgecolor="#9E9E9E")

plt.savefig(OUT_DIR / "fig_1_spatial_overview.pdf", dpi=600, bbox_inches="tight",
            pad_inches=0.05, facecolor="white")
plt.close()
log(f"  Saved → fig_1_spatial_overview.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# TASK C — KNN Nearest-Neighbor Distance Analysis
# ══════════════════════════════════════════════════════════════════════════════
section("TASK C — KNN Nearest-Neighbor Distance Analysis")

# Build global KDTree once
log("Building global KDTree...")
t0 = tic()
global_tree = cKDTree(coords)
toc(t0, "KDTree build")

knn_results = []
pairs       = [(19, 7), (19, 4), (7, 4)]   # directed: A→nearest B

fig, axes = plt.subplots(1, len(pairs), figsize=(15, 5), sharey=False)

for ax, (a, b) in zip(axes, pairs):
    log(f"\n--- Pair: Niche {a} → nearest Niche {b} ---")
    coords_a = coords[niche_indices[a]]
    coords_b = coords[niche_indices[b]]

    # Observed: nearest-B distance for each A cell
    t0 = tic()
    tree_b = cKDTree(coords_b)
    obs_dist, _ = tree_b.query(coords_a, k=1)
    toc(t0, "observed distances")

    # Null: permute labels among A+B cells, recompute distances
    log(f"  Running {N_PERMUTATIONS_KNN} permutations for null distribution...")
    null_medians = []
    combined_idx = np.concatenate([niche_indices[a], niche_indices[b]])
    n_a = len(niche_indices[a])

    t0 = tic()
    for perm in range(N_PERMUTATIONS_KNN):
        shuffled = np.random.permutation(combined_idx)
        fake_a = coords[shuffled[:n_a]]
        fake_b = coords[shuffled[n_a:]]
        tree_fake_b = cKDTree(fake_b)
        d, _ = tree_fake_b.query(fake_a, k=1)
        null_medians.append(np.median(d))
    toc(t0, "permutation null")

    obs_median = np.median(obs_dist)
    null_median_mean = np.mean(null_medians)
    null_p = (np.sum(np.array(null_medians) <= obs_median) + 1) / (N_PERMUTATIONS_KNN + 1)

    # If observed median is LESS than null → attraction (closer than random)
    # If observed median is GREATER than null → repulsion
    direction = "attraction" if obs_median < null_median_mean else "repulsion"
    p_two_tail = 2 * min(null_p, 1 - null_p)

    log(f"  Observed median distance : {obs_median:.1f} px")
    log(f"  Null median (mean)       : {null_median_mean:.1f} px")
    log(f"  Direction                : {direction}")
    log(f"  Empirical p-value (2-tail): {p_two_tail:.4f}")

    knn_results.append({
        "pair_A": a, "pair_B": b,
        "n_A": n_a, "n_B": len(niche_indices[b]),
        "observed_median_px": float(obs_median),
        "null_median_mean_px": float(null_median_mean),
        "direction": direction,
        "p_value": float(p_two_tail),
    })

    # Plot: observed distribution + null median line
    ax.hist(obs_dist, bins=60, color=NICHE_COLORS[a], alpha=0.7,
            edgecolor="white", density=True, label=f"Observed (median={obs_median:.0f})")
    ax.axvline(obs_median, color=NICHE_COLORS[a], linestyle="-", linewidth=2.2)
    ax.axvline(null_median_mean, color="#212121", linestyle="--", linewidth=1.5,
               label=f"Null median (mean={null_median_mean:.0f})")
    p_str = f"p={p_two_tail:.3f}"
    if p_two_tail < 0.001:
        p_str = "p<0.001"
    sig = " *" if p_two_tail < 0.05 else ""
    ax.set_title(f"Niche {a} → nearest Niche {b}\n{direction.capitalize()}  ({p_str}{sig})",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Nearest-neighbor distance (pixels)", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

fig.suptitle("KNN Nearest-Neighbor Distance Distributions\n"
             "Observed vs Permutation Null  |  99 random permutations",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_2_knn_distance_distributions.pdf",
            dpi=200, bbox_inches="tight")
plt.close()
log(f"\n  Saved → fig_2_knn_distance_distributions.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# TASK D — Ripley's L Cross-Function with Monte Carlo Envelopes
# ══════════════════════════════════════════════════════════════════════════════
section("TASK D — Ripley's L Cross-Function")

# Define study area (bounding box)
x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
area = (x_max - x_min) * (y_max - y_min)
log(f"Study area: {area:.0f} px² ({(x_max-x_min):.0f} × {(y_max-y_min):.0f})")

# Define radii (10 values spanning small-to-medium spatial scales)
radii = np.linspace(50, 500, 10)
log(f"Test radii (px): {radii.astype(int).tolist()}")

def ripleys_L_cross(coords_a, coords_b, radii, area):
    """Compute L_AB(r) - r at given radii. Positive = attraction."""
    n_a = len(coords_a)
    n_b = len(coords_b)
    lambda_b = n_b / area
    tree_b = cKDTree(coords_b)
    L_minus_r = np.zeros(len(radii))
    for i, r in enumerate(radii):
        # For each A cell, count B cells within r
        counts = tree_b.query_ball_point(coords_a, r=r, return_length=True)
        K_AB = np.sum(counts) / (n_a * lambda_b)
        L_AB = np.sqrt(K_AB / np.pi)
        L_minus_r[i] = L_AB - r
    return L_minus_r

ripley_results = []
fig, axes = plt.subplots(1, len(pairs), figsize=(15, 5), sharey=True)

for ax, (a, b) in zip(axes, pairs):
    log(f"\n--- Pair: Niche {a} vs Niche {b} ---")
    coords_a = coords[niche_indices[a]]
    coords_b = coords[niche_indices[b]]
    n_a = len(coords_a)

    # Observed L(r)-r
    t0 = tic()
    obs_L = ripleys_L_cross(coords_a, coords_b, radii, area)
    toc(t0, "observed L(r)")

    # Monte Carlo envelopes (permute labels)
    log(f"  Running {N_PERMUTATIONS_RIPLEY} permutations for envelope...")
    combined_idx = np.concatenate([niche_indices[a], niche_indices[b]])
    null_L_matrix = np.zeros((N_PERMUTATIONS_RIPLEY, len(radii)))

    t0 = tic()
    for perm in range(N_PERMUTATIONS_RIPLEY):
        shuffled = np.random.permutation(combined_idx)
        fake_a_coords = coords[shuffled[:n_a]]
        fake_b_coords = coords[shuffled[n_a:]]
        null_L_matrix[perm] = ripleys_L_cross(fake_a_coords, fake_b_coords, radii, area)
    toc(t0, f"{N_PERMUTATIONS_RIPLEY} permutations")

    env_lower = np.percentile(null_L_matrix, 2.5, axis=0)
    env_upper = np.percentile(null_L_matrix, 97.5, axis=0)
    env_mean  = np.mean(null_L_matrix, axis=0)

    # Classify each radius: attraction, repulsion, or independent
    above = obs_L > env_upper
    below = obs_L < env_lower
    inside = ~above & ~below

    n_above = int(above.sum())
    n_below = int(below.sum())
    n_inside = int(inside.sum())

    if n_above > n_below:
        overall = f"ATTRACTION at {n_above}/{len(radii)} scales"
    elif n_below > n_above:
        overall = f"REPULSION at {n_below}/{len(radii)} scales"
    else:
        overall = "INDEPENDENT"

    log(f"  {overall} (above envelope: {n_above}, below: {n_below}, inside: {n_inside})")

    ripley_results.append({
        "pair_A": a, "pair_B": b,
        "n_A": n_a, "n_B": len(coords_b),
        "n_radii_attraction": n_above,
        "n_radii_repulsion": n_below,
        "n_radii_independent": n_inside,
        "overall_pattern": overall,
        "obs_L_mean": float(np.mean(obs_L)),
    })

    # Plot
    ax.fill_between(radii, env_lower, env_upper, color="#BDBDBD", alpha=0.5,
                    label="95% CI envelope (null)")
    ax.plot(radii, env_mean, "--", color="#616161", linewidth=1.0, alpha=0.7,
            label="Null mean (CSR)")
    ax.plot(radii, obs_L, "o-", color=NICHE_COLORS[a],
            linewidth=2.2, markersize=6, label=f"Observed L(r) - r")
    ax.axhline(0, color="#212121", linewidth=0.6, alpha=0.5)

    # Shade significant points
    for i, r in enumerate(radii):
        if above[i]:
            ax.scatter(r, obs_L[i], s=120, facecolor="none",
                       edgecolor=NICHE_COLORS[a], linewidth=2.5, zorder=10)
        elif below[i]:
            ax.scatter(r, obs_L[i], s=120, facecolor="none",
                       edgecolor=NICHE_COLORS[a], linewidth=2.5, linestyle="--", zorder=10)

    ax.set_title(f"Niche {a} ↔ Niche {b}\n{overall}", fontsize=15, fontweight="bold")
    ax.set_xlabel("Radius r (pixels)", fontsize=14)
    ax.legend(fontsize=12, loc="best")
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(alpha=0.3)

axes[0].set_ylabel("L(r) − r   (>0 = attraction, <0 = repulsion)", fontsize=14)
fig.suptitle("Ripley's L Cross-Function — Spatial Co-localization Test\n"
             f"{N_PERMUTATIONS_RIPLEY} Monte Carlo permutations | 95% CI envelope",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_3_ripleys_L_cross_functions.pdf",
            dpi=600, bbox_inches="tight")
plt.close()
log(f"\n  Saved → fig_3_ripleys_L_cross_functions.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# TASK E — Edge Enrichment from cellular_graph.pt
# ══════════════════════════════════════════════════════════════════════════════
section("TASK E — Edge Enrichment (cell-cell adjacency)")

log(f"Loading PyG graph: {GRAPH_PT}")
try:
    graph_data = torch.load(str(GRAPH_PT), weights_only=False)
except TypeError:
    graph_data = torch.load(str(GRAPH_PT))   # older PyTorch
edge_index = graph_data.edge_index.numpy()
log(f"Edge index shape: {edge_index.shape}")
log(f"Total directed edges: {edge_index.shape[1]:,}")

# For each edge, get niche labels of source and target
niche_array = nodes_df["niche"].values
src_niches = niche_array[edge_index[0]]
dst_niches = niche_array[edge_index[1]]

# Build observed co-occurrence matrix (target niches only)
n_target = len(TARGET_NICHES)
obs_matrix = np.zeros((n_target, n_target), dtype=int)
for i, a in enumerate(TARGET_NICHES):
    for j, b in enumerate(TARGET_NICHES):
        obs_matrix[i, j] = np.sum((src_niches == a) & (dst_niches == b))

log("\nObserved edge counts (source → target):")
log(pd.DataFrame(obs_matrix,
                  index=[f"N{n}" for n in TARGET_NICHES],
                  columns=[f"N{n}" for n in TARGET_NICHES]).to_string())

# Permutation test: shuffle niche labels among target-niche cells
log(f"\nRunning {N_PERMUTATIONS_EDGE} permutations for edge enrichment...")
target_mask = np.isin(niche_array, TARGET_NICHES)
target_cell_idx = np.where(target_mask)[0]
target_niche_subset = niche_array[target_cell_idx]

null_matrices = np.zeros((N_PERMUTATIONS_EDGE, n_target, n_target), dtype=int)

t0 = tic()
for perm in range(N_PERMUTATIONS_EDGE):
    shuffled_subset = np.random.permutation(target_niche_subset)
    fake_niche_array = niche_array.copy()
    fake_niche_array[target_cell_idx] = shuffled_subset
    fake_src = fake_niche_array[edge_index[0]]
    fake_dst = fake_niche_array[edge_index[1]]
    for i, a in enumerate(TARGET_NICHES):
        for j, b in enumerate(TARGET_NICHES):
            null_matrices[perm, i, j] = np.sum((fake_src == a) & (fake_dst == b))
toc(t0, f"{N_PERMUTATIONS_EDGE} permutations")

null_mean = null_matrices.mean(axis=0)
enrichment = obs_matrix / np.maximum(null_mean, 1)   # avoid /0

# Empirical 2-tail p-values
p_matrix = np.zeros((n_target, n_target))
for i in range(n_target):
    for j in range(n_target):
        obs = obs_matrix[i, j]
        null_dist = null_matrices[:, i, j]
        p_upper = (np.sum(null_dist >= obs) + 1) / (N_PERMUTATIONS_EDGE + 1)
        p_lower = (np.sum(null_dist <= obs) + 1) / (N_PERMUTATIONS_EDGE + 1)
        p_matrix[i, j] = 2 * min(p_upper, p_lower)

log("\nEnrichment ratios (observed / null_mean):")
log(pd.DataFrame(enrichment.round(2),
                  index=[f"N{n}" for n in TARGET_NICHES],
                  columns=[f"N{n}" for n in TARGET_NICHES]).to_string())
log("\nP-values:")
log(pd.DataFrame(p_matrix.round(4),
                  index=[f"N{n}" for n in TARGET_NICHES],
                  columns=[f"N{n}" for n in TARGET_NICHES]).to_string())

# Save edge enrichment results
edge_results = []
for i, a in enumerate(TARGET_NICHES):
    for j, b in enumerate(TARGET_NICHES):
        edge_results.append({
            "pair_A": a, "pair_B": b,
            "observed_edges": int(obs_matrix[i, j]),
            "null_mean_edges": float(null_mean[i, j]),
            "enrichment_ratio": float(enrichment[i, j]),
            "p_value": float(p_matrix[i, j]),
            "direction": "enriched" if enrichment[i, j] > 1 else "depleted",
        })

# Plot: heatmap of enrichment with p-value annotations
fig, ax = plt.subplots(figsize=(8, 7))
# Use log2 of enrichment for symmetric colormap
log2_enrich = np.log2(np.maximum(enrichment, 1e-3))
vmax = max(abs(log2_enrich.min()), abs(log2_enrich.max()), 1)

im = ax.imshow(log2_enrich, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")

# Annotate each cell
for i in range(n_target):
    for j in range(n_target):
        ratio_txt = f"{enrichment[i,j]:.2f}×"
        p_val = p_matrix[i, j]
        if p_val < 0.001:
            p_txt = "p<0.001"
        else:
            p_txt = f"p={p_val:.3f}"
        sig_marker = " *" if p_val < 0.05 else ""
        txt_color = "white" if abs(log2_enrich[i, j]) > 0.7 * vmax else "#212121"
        ax.text(j, i, f"{ratio_txt}{sig_marker}\n{p_txt}",
                ha="center", va="center",
                color=txt_color, fontsize=14, fontweight="bold")

ax.set_xticks(range(n_target))
ax.set_yticks(range(n_target))
ax.set_xticklabels([f"Niche {n}" for n in TARGET_NICHES], fontsize=14)
ax.set_yticklabels([f"Niche {n}" for n in TARGET_NICHES], fontsize=14)
ax.set_xlabel("Target Niche (edge endpoint)", fontsize=14, fontweight="bold")
ax.set_ylabel("Source Niche (edge start)", fontsize=14, fontweight="bold")
ax.set_title("Cell-Cell Edge Enrichment\n"
             f"Observed / Permutation-null  |  {N_PERMUTATIONS_EDGE} perms  |  $\log_2$ scale",
             fontsize=15, fontweight="bold")
cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
cbar.set_label("$\log_2$ enrichment ratio", fontsize=13)
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(OUT_DIR / "fig_4_edge_enrichment_heatmap.pdf",
            dpi=600, bbox_inches="tight")
plt.close()
log(f"\n  Saved → fig_4_edge_enrichment_heatmap.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# TASK F — Master Results CSV + Summary
# ══════════════════════════════════════════════════════════════════════════════
section("TASK F — Master Results CSV")

# Combine all results into one comprehensive table
all_results = []

for r in knn_results:
    all_results.append({
        "metric": "KNN_distance",
        "pair_A": r["pair_A"], "pair_B": r["pair_B"],
        "statistic_name": "median_distance_px",
        "observed": r["observed_median_px"],
        "null_mean": r["null_median_mean_px"],
        "direction": r["direction"],
        "p_value": r["p_value"],
    })

for r in ripley_results:
    all_results.append({
        "metric": "Ripleys_L_cross",
        "pair_A": r["pair_A"], "pair_B": r["pair_B"],
        "statistic_name": "L_minus_r_mean",
        "observed": r["obs_L_mean"],
        "null_mean": 0.0,
        "direction": r["overall_pattern"],
        "p_value": None,   # multi-radius — see fig 3
    })

for r in edge_results:
    if r["pair_A"] != r["pair_B"]:  # skip diagonal (self-edges)
        all_results.append({
            "metric": "edge_enrichment",
            "pair_A": r["pair_A"], "pair_B": r["pair_B"],
            "statistic_name": "enrichment_ratio",
            "observed": r["enrichment_ratio"],
            "null_mean": 1.0,
            "direction": r["direction"],
            "p_value": r["p_value"],
        })

results_df = pd.DataFrame(all_results)
results_df.to_csv(OUT_DIR / "colocalization_results.csv", index=False)
log(f"Saved → colocalization_results.csv")
log("\nResults preview:")
log(results_df.to_string(index=False))

# Save summary report
report_path = OUT_DIR / "colocalization_summary_report.txt"
with open(report_path, "w") as fh:
    fh.write("\n".join(REPORT))
log(f"\nReport saved → {report_path.name}")
log("\n[STEP 13 COMPLETE]")
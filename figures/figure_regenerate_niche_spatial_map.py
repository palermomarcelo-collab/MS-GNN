"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
PHASE G - Niche Spatial Map (single-panel, true 18 niches)
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Regenerates the Phase G niche spatial map as a single-panel figure using the
SAME Leiden clustering as the published Phase G pipeline:

  sc.pp.neighbors(adata, n_neighbors=15, use_rep="X")
  sc.tl.leiden(adata, resolution=0.5, key_added="spatial_niche",
               flavor="igraph", n_iterations=2, directed=False)

Then applies the <10-cell micro-cluster filter to retain the canonical
18 niches with IDs: [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 17, 18, 19,
                     21, 29, 31, 33]

Styling matches step_13's fig_1_spatial_overview.pdf:
  - light grey background for unassigned/excluded cells
  - clean spines (none), equal aspect, inverted Y
  - prognostic niches (4, 6, 7, 19) get step_13-consistent colors
  - other niches get a tab20 categorical palette
  - legend on the right with niche IDs and cell counts

Inputs:
  /Volumes/PostDoc/cellular_embeddings.npy
  /Volumes/PostDoc/scanpy_8um_dataset/extracted_features/cellular_nodes.parquet

Outputs:
  /Volumes/PostDoc/phase_g_outputs/niche_spatial_map_18niches.pdf
  /Volumes/PostDoc/phase_g_outputs/niche_spatial_map_18niches.png
  /Volumes/PostDoc/phase_g_outputs/phase_g_niche_labels.parquet   (cached)

Dependencies:
  pip install scanpy pandas pyarrow matplotlib python-igraph leidenalg \
              --break-system-packages

Runtime: ~3-8 minutes (Leiden clustering on ~95k cells, 64-dim embeddings)
================================================================================
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Paths
BASE          = Path("/Volumes/PostDoc")
EMBEDDINGS    = BASE / "cellular_embeddings.npy"
NODES_PARQUET = BASE / "scanpy_8um_dataset/extracted_features/cellular_nodes.parquet"
OUT_DIR       = BASE / "phase_g_outputs"
OUT_DIR.mkdir(exist_ok=True)
CACHED_LABELS = OUT_DIR / "phase_g_niche_labels.parquet"

# Constants
MIN_CELLS_PER_NICHE = 10   # micro-cluster filter - matches published Phase G

# step_13-consistent prognostic colors (override tab20 for these)
PROGNOSTIC_COLORS = {
    19: "#E91E63",   # pink   - harmful
    7:  "#1976D2",   # blue   - protective
    4:  "#FF9800",   # orange - trend (Luminal A)
    6:  "#9C27B0",   # purple - null/non-prognostic
}
BG_COLOR = "#E0E0E0"

sc.settings.verbosity = 1
np.random.seed(42)


# ============================================================================
# Step 1: Compute (or load cached) Phase G niche labels
# ============================================================================
if CACHED_LABELS.exists():
    print(f"Loading cached Phase G labels: {CACHED_LABELS.name}")
    nodes_df = pd.read_parquet(str(CACHED_LABELS))
else:
    print("No cache found - reproducing Phase G Leiden clustering...")
    print(f"  Loading embeddings: {EMBEDDINGS.name}")
    embeddings = np.load(str(EMBEDDINGS))
    print(f"    shape: {embeddings.shape}")

    print(f"  Loading nodes:      {NODES_PARQUET.name}")
    nodes_df = pd.read_parquet(str(NODES_PARQUET))
    print(f"    shape: {nodes_df.shape}")

    print("  Building AnnData + neighbor graph (k=15)...")
    t0 = time.time()
    adata = sc.AnnData(X=embeddings)
    adata.obs_names = nodes_df.index.astype(str)
    adata.obsm["spatial"] = nodes_df[["x_coord", "y_coord"]].to_numpy()
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X")
    print(f"    neighbors built ({time.time() - t0:.1f}s)")

    print("  Running Leiden (resolution=0.5, n_iterations=2, igraph)...")
    t0 = time.time()
    sc.tl.leiden(
        adata,
        resolution=0.5,
        key_added="spatial_niche",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    print(f"    Leiden complete ({time.time() - t0:.1f}s)")

    nodes_df["niche"] = pd.to_numeric(adata.obs["spatial_niche"].values)
    nodes_df.to_parquet(str(CACHED_LABELS))
    print(f"  Cached -> {CACHED_LABELS.name}")


# ============================================================================
# Step 2: Apply micro-cluster filter (>= 10 cells per niche)
# ============================================================================
total_cells   = len(nodes_df)
niche_counts  = nodes_df["niche"].value_counts().sort_index()
valid_niches  = sorted(niche_counts[niche_counts >= MIN_CELLS_PER_NICHE]
                       .index.tolist())
small_niches  = sorted(niche_counts[niche_counts < MIN_CELLS_PER_NICHE]
                       .index.tolist())

print(f"\nTotal niches from Leiden: {len(niche_counts)}")
print(f"Valid niches (>= {MIN_CELLS_PER_NICHE} cells): "
      f"{len(valid_niches)} -> {valid_niches}")
if small_niches:
    print(f"Filtered micro-clusters: {len(small_niches)} -> {small_niches}")

# Verify the canonical 18-niche set
expected_18 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 17, 18, 19, 21, 29, 31, 33]
if valid_niches != expected_18:
    print(f"\n[NOTE] Filtered niche IDs do not match the canonical published "
          f"set: expected {expected_18}, got {valid_niches}")
    print("       Continuing with the actual labels from your Leiden run.")


# ============================================================================
# Step 3: Color assignment (prognostic niches keep step_13 colors)
# ============================================================================
cmap_full = cm.get_cmap("tab20", 20)
niche_color = {}
non_prognostic = [n for n in valid_niches if n not in PROGNOSTIC_COLORS]
for i, n in enumerate(non_prognostic):
    niche_color[n] = cmap_full(i % 20)
niche_color.update(PROGNOSTIC_COLORS)


# ============================================================================
# Step 4: Render single-panel figure
# ============================================================================
print("\nRendering single-panel spatial map...")
coords_all   = nodes_df[["x_coord", "y_coord"]].to_numpy()
valid_mask   = nodes_df["niche"].isin(valid_niches).values
excluded_mask = ~valid_mask

fig, ax = plt.subplots(figsize=(10, 8), facecolor="white")

# Light-grey backdrop: filtered micro-clusters and any unassigned cells
ax.scatter(coords_all[excluded_mask, 0], coords_all[excluded_mask, 1],
           c=BG_COLOR, s=0.3, alpha=0.4, rasterized=True, zorder=1,
           label=None)

# Overlay each valid niche on top
for n in valid_niches:
    idx = np.where(nodes_df["niche"].values == n)[0]
    ax.scatter(coords_all[idx, 0], coords_all[idx, 1],
               c=[niche_color[n]], s=3, alpha=0.75,
               rasterized=True, zorder=3,
               label=f"Niche {n}")

# Style: match step_13's clean look
ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_xticks([])
ax.set_yticks([])
for spine in ["top", "right", "bottom", "left"]:
    ax.spines[spine].set_visible(False)

# Legend on the right, multi-column to fit 18 entries compactly
ax.legend(
    markerscale=4, fontsize=11, loc="center left",
    bbox_to_anchor=(1.0, 0.5),
    framealpha=0.95, frameon=True, edgecolor="#9E9E9E",
    title="Niche", title_fontsize=12,
    ncol=2, columnspacing=0.8, handletextpad=0.4,
)

plt.subplots_adjust(left=0.02, right=0.78, top=0.98, bottom=0.04)

out_pdf = OUT_DIR / "niche_spatial_map_18niches.pdf"
out_png = OUT_DIR / "niche_spatial_map_18niches.png"
plt.savefig(out_pdf, dpi=300, bbox_inches="tight",
            pad_inches=0.1, facecolor="white")
plt.savefig(out_png, dpi=300, bbox_inches="tight",
            pad_inches=0.1, facecolor="white")
plt.close()

print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
print("Done.")
"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
FIGURE 2 PANELS — Regenerate UMAP and Spatial Map with 18 Filtered Niches
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Regenerates the source PDFs for Figure 2 panels (a) UMAP and (b) spatial map,
filtered to show ONLY the 18 retained niches (the same set that appears in the
biomarker dotplot, panel c). This addresses the previous mismatch where
`niche_umap.pdf` and `niche_spatial_map_light.pdf` showed all ~38 raw Leiden
clusters in the legend, contradicting the manuscript text.

NICHE FILTER LOGIC (matches the manuscript and dotplot):
  The 18 retained niches are defined as: [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15,
  17, 18, 19, 21, 29, 31, 33]. These are the niches that survived the >=10
  RNA bin filter applied in step_9_niche_discovery_high_contrast.py.
  Note: the filter is applied at the BIN level (not the cell level), so some
  niches with very few cells (e.g., Niche 19 has only 11 cells) are retained
  because they correspond to many RNA bins after cKDTree assignment.

INPUTS:
  /Volumes/PostDoc/cellular_embeddings.npy
  /Volumes/PostDoc/phase_g_outputs/phase_g_niche_labels.parquet

OUTPUTS:
  /Volumes/PostDoc/phase_g_outputs/niche_umap_18niches.pdf
  /Volumes/PostDoc/phase_g_outputs/niche_spatial_map_18niches_fig2.pdf

  (The "_fig2" suffix on the spatial map distinguishes it from the existing
  niche_spatial_map_18niches.pdf which has incorrect filtering despite the
  filename.)

DEPENDENCIES:
  pip install scanpy umap-learn pandas numpy matplotlib --break-system-packages

USAGE:
  python3 figure_regenerate_niche_panels_18niches.py
================================================================================
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = Path("/Volumes/PostDoc")
EMBEDDINGS_PATH = BASE_DIR / "cellular_embeddings.npy"
LABELS_PATH     = BASE_DIR / "phase_g_outputs/phase_g_niche_labels.parquet"
OUT_DIR         = BASE_DIR / "phase_g_outputs"
OUT_DIR.mkdir(exist_ok=True)

OUT_UMAP_PDF        = OUT_DIR / "niche_umap_18niches.pdf"
OUT_SPATIAL_PDF     = OUT_DIR / "niche_spatial_map_18niches_fig2.pdf"

# The 18 retained niches (post >=10 bin filter, matches dotplot)
RETAINED_NICHES = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 17, 18, 19, 21, 29, 31, 33]

# Prognostic niches — highlight these by drawing last (top z-order) and using
# distinctive colours that pop against the bulk-niche background.
PROGNOSTIC_NICHES = [4, 6, 7, 19]


# ── Colour palette ─────────────────────────────────────────────────────────────
# Distinct colours for the 18 niches. Prognostic niches get vivid colours
# (red, blue, green, magenta); bulk niches get muted complementary tones so
# the prognostic ones pop. This mirrors the matplotlib tab20 palette but
# remaps so the four prognostic niches don't accidentally get washed-out tones.
NICHE_COLOURS = {
    0:  "#FFCC00",  # mustard
    1:  "#1F77B4",  # blue
    2:  "#FF7F0E",  # orange
    3:  "#9467BD",  # purple
    4:  "#D62728",  # crimson red (prognostic)
    5:  "#2CA02C",  # green
    6:  "#8C564B",  # brown (prognostic)
    7:  "#1AB7CC",  # cyan (prognostic)
    9:  "#7F7F7F",  # grey
    10: "#BCBD22",  # olive
    15: "#17BECF",  # teal
    17: "#E377C2",  # pink
    18: "#9EDAE5",  # light cyan
    19: "#6A1B9A",  # deep purple (prognostic)
    21: "#AEC7E8",  # light blue
    29: "#FFBB78",  # peach
    31: "#98DF8A",  # light green
    33: "#C5B0D5",  # lavender
}


def load_inputs():
    """Load cell embeddings and niche labels."""
    if not EMBEDDINGS_PATH.exists():
        print(f"  ✗ ERROR: cellular_embeddings.npy not found at {EMBEDDINGS_PATH}")
        sys.exit(1)
    if not LABELS_PATH.exists():
        print(f"  ✗ ERROR: phase_g_niche_labels.parquet not found at {LABELS_PATH}")
        sys.exit(1)

    print(f"  Loading: cellular_embeddings.npy")
    embeddings = np.load(EMBEDDINGS_PATH)
    print(f"    shape: {embeddings.shape}")

    print(f"  Loading: phase_g_niche_labels.parquet")
    labels_df = pd.read_parquet(str(LABELS_PATH))
    print(f"    shape: {labels_df.shape}")

    if embeddings.shape[0] != len(labels_df):
        print(f"  ✗ ERROR: row count mismatch — embeddings={embeddings.shape[0]:,} "
              f"vs labels={len(labels_df):,}")
        sys.exit(1)

    return embeddings, labels_df


def filter_to_retained_niches(embeddings, labels_df):
    """Return embeddings, labels, and coordinates restricted to the 18 retained niches."""
    mask = labels_df["niche"].isin(RETAINED_NICHES).values
    n_kept = int(mask.sum())
    n_dropped = len(labels_df) - n_kept
    print(f"  Filter (>=10 bin niches, IDs in retained set):")
    print(f"    kept cells:    {n_kept:>7,} ({100*n_kept/len(labels_df):.1f}%)")
    print(f"    dropped cells: {n_dropped:>7,} ({100*n_dropped/len(labels_df):.1f}%)")

    emb_filt = embeddings[mask]
    labels_filt = labels_df.loc[mask, "niche"].values
    coords_filt = labels_df.loc[mask, ["x_coord", "y_coord"]].values

    return emb_filt, labels_filt, coords_filt


def compute_umap(embeddings):
    """Recompute UMAP from filtered embeddings using scanpy's defaults."""
    print(f"  Computing UMAP from {embeddings.shape[0]:,} cells x "
          f"{embeddings.shape[1]} features...")
    try:
        import scanpy as sc
        import anndata as ad
    except ImportError:
        print("  ✗ ERROR: scanpy/anndata not installed.")
        print("    pip install scanpy --break-system-packages")
        sys.exit(1)

    adata = ad.AnnData(X=embeddings)
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X", random_state=42)
    sc.tl.umap(adata, random_state=42)
    umap_coords = adata.obsm["X_umap"]
    print(f"    UMAP shape: {umap_coords.shape}")
    return umap_coords


def render_panel(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path: Path,
    invert_y: bool = False,
    xlabel: str = "",
    ylabel: str = "",
    point_size_bulk: float = 1.0,
    point_size_prog: float = 4.0,
    fig_size: tuple = (10, 8),
):
    """
    Render a 2D scatter plot of cells coloured by niche, with prognostic
    niches drawn LAST so they sit on top of the visually-dominant bulk
    niches (they have very few cells and would otherwise be invisible).
    """
    fig, ax = plt.subplots(figsize=fig_size, facecolor="white")
    ax.set_facecolor("white")

    # Draw bulk niches first (low z-order, small markers)
    bulk_niches = [n for n in RETAINED_NICHES if n not in PROGNOSTIC_NICHES]
    for nid in bulk_niches:
        mask = labels == nid
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=NICHE_COLOURS.get(nid, "#888888"),
            s=point_size_bulk,
            alpha=0.65,
            rasterized=True,
            linewidths=0,
            zorder=1,
        )

    # Draw prognostic niches last with larger markers and full opacity
    for nid in PROGNOSTIC_NICHES:
        if nid not in RETAINED_NICHES:
            continue
        mask = labels == nid
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=NICHE_COLOURS.get(nid, "#000000"),
            s=point_size_prog,
            alpha=0.95,
            rasterized=True,
            linewidths=0.2,
            edgecolors="black",
            zorder=10,
        )

    # Compact legend — single column, with prognostic niches marked
    legend_handles = []
    for nid in RETAINED_NICHES:
        is_prog = nid in PROGNOSTIC_NICHES
        label = f"Niche {nid}" + (" *" if is_prog else "")
        handle = Line2D(
            [0], [0], marker="o", color="white",
            markerfacecolor=NICHE_COLOURS.get(nid, "#888888"),
            markeredgecolor="black" if is_prog else "none",
            markeredgewidth=0.5 if is_prog else 0,
            markersize=8, label=label, linestyle="",
        )
        legend_handles.append(handle)

    ax.legend(
        handles=legend_handles,
        title="Niche",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=18,
        title_fontsize=13,
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    if invert_y:
        ax.invert_yaxis()

    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    if title:
        ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#999")

    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close()
    print(f"    saved → {out_path}")


def main():
    print("=" * 70)
    print("Figure 2 panels regeneration — filtered to 18 retained niches")
    print("=" * 70)
    print()

    embeddings, labels_df = load_inputs()
    print()

    emb_filt, labels_filt, coords_filt = filter_to_retained_niches(
        embeddings, labels_df
    )
    print()

    # Sanity-check the niche distribution in the filtered set
    print("  Cell counts per retained niche:")
    for nid in RETAINED_NICHES:
        cnt = int((labels_filt == nid).sum())
        flag = "  ← prognostic" if nid in PROGNOSTIC_NICHES else ""
        print(f"    Niche {nid:>2}: {cnt:>6,} cells{flag}")
    print()

    # ── Panel (a): UMAP ─────────────────────────────────────────────────────
    print("  Rendering Panel (a) — UMAP")
    umap_coords = compute_umap(emb_filt)
    render_panel(
        coords=umap_coords,
        labels=labels_filt,
        title="",
        out_path=OUT_UMAP_PDF,
        invert_y=False,
        xlabel="UMAP1",
        ylabel="UMAP2",
        point_size_bulk=0.8,
        point_size_prog=3.5,
        fig_size=(13, 7),
    )
    print()

    # ── Panel (b): Spatial map ──────────────────────────────────────────────
    print("  Rendering Panel (b) — Spatial map")
    render_panel(
        coords=coords_filt,
        labels=labels_filt,
        title="",
        out_path=OUT_SPATIAL_PDF,
        invert_y=True,  # standard image convention: y increases downward
        xlabel="",
        ylabel="",
        point_size_bulk=1.0,
        point_size_prog=16.0,
        fig_size=(13, 7),
    )
    print()

    print("  ✓ Done.")
    print()
    print("  Next steps:")
    print(f"  1. Update figure_2_compose.py to source from:")
    print(f"     - {OUT_UMAP_PDF.name}")
    print(f"     - {OUT_SPATIAL_PDF.name}")
    print(f"  2. Re-run figure_2_compose.py to assemble the final Figure 2.")
    print()


if __name__ == "__main__":
    main()
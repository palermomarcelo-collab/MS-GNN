"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
SUPPLEMENTARY FIGURE S1 — PAM50 IHC-Surrogate Classification
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Generates the PAM50 immunohistochemistry-surrogate classification figure for
the Visium HD training breast cancer sample. The figure visualizes expression
of the four PAM50 IHC-surrogate marker genes (ESR1, ERBB2, MKI67, PGR) and
provides the classification summary that identifies the sample as
HER2-enriched.

The script produces a composite figure with up to three components:
  (a) Spatial maps of the four markers (requires raw Visium HD files)
  (b) A bar chart of bin-fraction expressing each marker
  (c) A classification summary box

If the input Visium HD files are not found, the script falls back to producing
only the bar chart + summary box using the precomputed percentages reported
in the manuscript Methods section.

INPUTS (looks for them in this order, picks first available):
  • Raw Visium HD output (preferred — present in the project tree):
      /Volumes/PostDoc/scanpy_8um_dataset/filtered_feature_bc_matrix.h5
      /Volumes/PostDoc/scanpy_8um_dataset/spatial/tissue_positions.parquet
    Loaded via scanpy + manual coordinate join.

  • Pre-processed AnnData (alternative if you already have one):
      /Volumes/PostDoc/scanpy_8um_dataset/adata_visium_hd_processed.h5ad
    Expected to contain adata.obsm['spatial'] and standard adata.X.

  • Fallback (always works):
      Manuscript-reported percentages are used directly. Produces the
      2-panel bar chart + summary figure without spatial maps.

OUTPUTS:
  /Volumes/PostDoc/manuscript_figures/supp_figure_S1_pam50_ihc.pdf
  /Volumes/PostDoc/manuscript_figures/supp_figure_S1_pam50_ihc.png

DEPENDENCIES:
  pip install scanpy pandas numpy matplotlib pyarrow --break-system-packages

USAGE:
  python3 supp_figure_S1_generate.py
================================================================================
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path("/Volumes/PostDoc/scanpy_8um_dataset")
# Preferred: raw Visium HD output files (these exist in your project tree)
RAW_H5_PATH       = BASE_DIR / "filtered_feature_bc_matrix.h5"
TISSUE_POS_PATH   = BASE_DIR / "spatial" / "tissue_positions.parquet"
# Alternative: a pre-processed AnnData if you happen to have one
PROCESSED_H5AD    = BASE_DIR / "adata_visium_hd_processed.h5ad"

OUT_DIR    = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)
OUT_PDF    = OUT_DIR / "supp_figure_S1_pam50_ihc.pdf"
OUT_PNG    = OUT_DIR / "supp_figure_S1_pam50_ihc.png"

# ── PAM50 IHC-surrogate markers and reported percentages ──────────────────────
# These percentages match the manuscript Methods section (Results subsection 1).
# If we successfully load the AnnData, we will recompute them; otherwise these
# fallback values are used directly.
MARKERS = ["ESR1", "ERBB2", "MKI67", "PGR"]
REPORTED_PCT = {
    "ESR1":   0.7,
    "ERBB2": 70.5,
    "MKI67":  4.6,
    "PGR":    0.0,
}

# Marker meta info for plotting (display name + biological role)
MARKER_META = {
    "ESR1":  {"display": "ESR1",         "role": "Estrogen receptor (ER)",
              "color": "#E91E63"},
    "ERBB2": {"display": "ERBB2 (HER2)", "role": "HER2 receptor",
              "color": "#1976D2"},
    "MKI67": {"display": "MKI67",        "role": "Proliferation marker",
              "color": "#FF9800"},
    "PGR":   {"display": "PGR",          "role": "Progesterone receptor (PR)",
              "color": "#9C27B0"},
}

# Detection threshold — bins with expression above this value are counted as
# "expressing" the marker. The manuscript reports the fraction above zero on
# log-normalized data.
DETECTION_THRESHOLD = 0.0


# ── Try to load expression data; fall back to bar-chart only if missing ──────
def try_load_adata():
    """Try loading expression data from one of three sources, in priority order:

    1. Raw Visium HD output (filtered_feature_bc_matrix.h5 + tissue_positions)
       — this is what your project tree actually contains.
    2. A pre-processed AnnData h5ad file — if you have one.
    3. Return None to trigger fallback (bar-chart only).
    """
    try:
        import scanpy as sc
        import pandas as pd
    except ImportError:
        print("  [WARN] scanpy or pandas not installed; "
              "falling back to bar-chart only mode.")
        return None

    # ── Path 1: raw Visium HD files (preferred — present in your tree) ───────
    if RAW_H5_PATH.exists() and TISSUE_POS_PATH.exists():
        print(f"  Loading raw Visium HD matrix: {RAW_H5_PATH.name}")
        adata = sc.read_10x_h5(str(RAW_H5_PATH))
        adata.var_names_make_unique()
        print(f"    raw shape: {adata.shape}")

        # Join spatial coordinates from tissue_positions.parquet
        # The parquet typically has columns: barcode, in_tissue,
        # array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres
        print(f"  Loading bin coordinates: {TISSUE_POS_PATH.name}")
        positions = pd.read_parquet(str(TISSUE_POS_PATH))
        # The barcode column may be named 'barcode' or be the index
        if "barcode" not in positions.columns:
            if positions.index.name == "barcode" or "barcode" in positions.index.names:
                positions = positions.reset_index()
            else:
                # Assume first column is barcode
                positions = positions.rename(
                    columns={positions.columns[0]: "barcode"}
                )
        positions = positions.set_index("barcode")
        # Align positions to adata
        common = adata.obs_names.intersection(positions.index)
        adata = adata[common].copy()
        positions = positions.loc[adata.obs_names]
        # Pull spatial coordinates (prefer pixel-space; fall back to array)
        if "pxl_col_in_fullres" in positions.columns:
            adata.obsm["spatial"] = positions[
                ["pxl_col_in_fullres", "pxl_row_in_fullres"]
            ].to_numpy()
        elif "array_col" in positions.columns:
            adata.obsm["spatial"] = positions[
                ["array_col", "array_row"]
            ].to_numpy()
        # Carry in_tissue flag if available
        if "in_tissue" in positions.columns:
            adata.obs["in_tissue"] = positions["in_tissue"].astype(int).values
            n_before = adata.n_obs
            adata = adata[adata.obs["in_tissue"] == 1].copy()
            print(f"    filtered to in-tissue bins: "
                  f"{n_before:,} → {adata.n_obs:,}")
        # Log-normalize so the detection threshold matches the manuscript
        # (manuscript reports fraction expressing on log-normalized data)
        print("  Log-normalizing expression (target_sum=1e4, log1p)…")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        return adata

    # ── Path 2: pre-processed h5ad (alternative if you have one) ─────────────
    if PROCESSED_H5AD.exists():
        print(f"  Loading pre-processed AnnData: {PROCESSED_H5AD.name}")
        adata = sc.read_h5ad(str(PROCESSED_H5AD))
        if "in_tissue" in adata.obs.columns:
            n_before = adata.n_obs
            adata = adata[adata.obs["in_tissue"] == 1].copy()
            print(f"    filtered to in-tissue bins: "
                  f"{n_before:,} → {adata.n_obs:,}")
        return adata

    # ── Path 3: nothing available → fallback ─────────────────────────────────
    print(f"  No Visium HD input found at {RAW_H5_PATH} "
          f"or {PROCESSED_H5AD};")
    print("    falling back to bar-chart only mode.")
    return None


def compute_percentages(adata):
    """Compute per-marker fraction of bins expressing above threshold."""
    pcts = {}
    for gene in MARKERS:
        if gene not in adata.var_names:
            print(f"  [WARN] {gene} not found in AnnData; "
                  "using reported value from manuscript.")
            pcts[gene] = REPORTED_PCT[gene]
            continue
        gene_expr = adata[:, gene].X
        # Handle both sparse and dense X
        try:
            vec = np.asarray(gene_expr.todense()).flatten()
        except AttributeError:
            vec = np.asarray(gene_expr).flatten()
        n_expressing = int((vec > DETECTION_THRESHOLD).sum())
        pcts[gene] = 100 * n_expressing / len(vec)
    return pcts


def get_spatial_coords(adata):
    """Extract per-bin spatial coordinates from AnnData."""
    if "spatial" in adata.obsm:
        return np.asarray(adata.obsm["spatial"])
    # Fallback: look for standard column names
    for x_col, y_col in [("x_coord", "y_coord"), ("array_col", "array_row")]:
        if x_col in adata.obs.columns and y_col in adata.obs.columns:
            return adata.obs[[x_col, y_col]].to_numpy()
    return None


def get_expression_vec(adata, gene):
    """Extract per-bin log-normalized expression for a single gene."""
    if gene not in adata.var_names:
        return None
    gene_expr = adata[:, gene].X
    try:
        return np.asarray(gene_expr.todense()).flatten()
    except AttributeError:
        return np.asarray(gene_expr).flatten()


# ══════════════════════════════════════════════════════════════════════════════
# Mode A — Composite figure (spatial maps + bar chart + summary)
# ══════════════════════════════════════════════════════════════════════════════

def render_composite(adata, pcts):
    """Render 2-row figure: 4 spatial maps on top, bar chart + summary below."""
    print("  Rendering composite figure (spatial maps + bar chart + summary).")
    coords = get_spatial_coords(adata)

    fig = plt.figure(figsize=(11.5, 6.5), facecolor="white")
    # Row 1 (spatial maps) gets less relative height so the bounding box of
    # each map shrinks toward the actual tissue's painted area, removing the
    # whitespace-below-tissue. Row 2 (bar + summary) gets a comparatively
    # larger share since it needs the room.
    gs = fig.add_gridspec(2, 4, height_ratios=[0.75, 1.0],
                         hspace=0.0, wspace=0.18,
                         left=0.04, right=0.98, top=0.96, bottom=0.06)

    # ── Top row: 4 spatial maps, one per marker ───────────────────────────────
    for i, gene in enumerate(MARKERS):
        ax = fig.add_subplot(gs[0, i])
        expr = get_expression_vec(adata, gene)
        if expr is None:
            ax.text(0.5, 0.5, f"{gene}\nnot available",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)
            ax.axis("off")
            continue
        # Light grey background for non-expressing bins
        non_expressing = expr <= DETECTION_THRESHOLD
        expressing = ~non_expressing
        ax.scatter(coords[non_expressing, 0], coords[non_expressing, 1],
                   c="#E0E0E0", s=0.5, alpha=0.5, rasterized=True, zorder=1)
        # Colored points for expressing bins, intensity by expression level
        ax.scatter(coords[expressing, 0], coords[expressing, 1],
                   c=expr[expressing], s=1.2, alpha=0.75,
                   cmap="viridis", rasterized=True, zorder=2)
        ax.set_title(
            f"{MARKER_META[gene]['display']}\n"
            f"{pcts[gene]:.1f}% of bins expressing",
            fontsize=11, fontweight="bold", pad=8
        )
        ax.text(0.5, -0.02, MARKER_META[gene]["role"],
                ha="center", va="top", transform=ax.transAxes,
                fontsize=9, fontstyle="italic", color="#555555")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(False)
        # Panel label (a, b, c, d)
        ax.text(-0.04, 1.10, "abcd"[i],
                transform=ax.transAxes, fontsize=14,
                fontweight="bold", ha="left", va="bottom")

    # ── Bottom row: bar chart (left half) + summary box (right half) ──────────
    ax_bar = fig.add_subplot(gs[1, :2])
    render_bar_chart(ax_bar, pcts, panel_letter="e")

    ax_sum = fig.add_subplot(gs[1, 2:])
    render_summary_box(ax_sum, pcts, panel_letter="f")

    plt.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Mode B — Fallback figure (bar chart + summary only)
# ══════════════════════════════════════════════════════════════════════════════

def render_fallback(pcts):
    """Render 2-panel figure: bar chart + summary box (no spatial data)."""
    print("  Rendering fallback figure (bar chart + summary; no spatial maps).")
    fig = plt.figure(figsize=(11, 5), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.20,
                         left=0.06, right=0.98, top=0.92, bottom=0.10)

    ax_bar = fig.add_subplot(gs[0, 0])
    render_bar_chart(ax_bar, pcts, panel_letter="a")

    ax_sum = fig.add_subplot(gs[0, 1])
    render_summary_box(ax_sum, pcts, panel_letter="b")

    plt.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Shared panel renderers — bar chart and summary box
# ══════════════════════════════════════════════════════════════════════════════

def render_bar_chart(ax, pcts, panel_letter):
    """Render the bar chart of marker expression fractions."""
    names = [MARKER_META[g]["display"] for g in MARKERS]
    values = [pcts[g] for g in MARKERS]
    colors = [MARKER_META[g]["color"] for g in MARKERS]

    bars = ax.bar(names, values, color=colors,
                  edgecolor="#1A1A1A", linewidth=1.2, alpha=0.88)
    # Highlight the dominant marker (ERBB2) with a thicker border
    for bar, gene in zip(bars, MARKERS):
        if gene == "ERBB2":
            bar.set_edgecolor("#0A2540")
            bar.set_linewidth(2.5)

    # Annotate each bar with its value
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    ax.set_ylabel("Bins expressing marker (%)", fontsize=11)
    ax.set_ylim(0, max(values) * 1.20)
    ax.set_title("PAM50 IHC-surrogate marker expression",
                 fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    # Panel label
    ax.text(-0.10, 1.08, panel_letter, transform=ax.transAxes,
            fontsize=14, fontweight="bold", ha="left", va="bottom")


def render_summary_box(ax, pcts, panel_letter):
    """Render the classification-summary text box."""
    ax.axis("off")
    # Panel label
    ax.text(-0.05, 1.08, panel_letter, transform=ax.transAxes,
            fontsize=14, fontweight="bold", ha="left", va="bottom")

    # Title
    ax.text(0.5, 0.93, "PAM50 IHC-surrogate classification",
            ha="center", va="top", transform=ax.transAxes,
            fontsize=13, fontweight="bold")

    # Background box
    box = FancyBboxPatch(
        (0.02, 0.05), 0.96, 0.80,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#F5F7FA", edgecolor="#1976D2", linewidth=2,
        zorder=1,
    )
    ax.add_patch(box)

    # Classification verdict (prominent)
    ax.text(0.5, 0.75, "HER2-enriched",
            ha="center", va="top", transform=ax.transAxes,
            fontsize=22, fontweight="bold", color="#0A2540", zorder=2)

    # Decision logic
    logic_lines = [
        ("• Dominant ERBB2 expression",
         f"({pcts['ERBB2']:.1f}% of bins)"),
        ("• Low ESR1 expression",
         f"({pcts['ESR1']:.1f}% of bins)"),
        ("• Absent PGR expression",
         f"({pcts['PGR']:.1f}% of bins)"),
        ("• Proliferative activity",
         f"(MKI67: {pcts['MKI67']:.1f}% of bins)"),
    ]
    y0 = 0.55
    dy = 0.10
    for i, (left, right) in enumerate(logic_lines):
        ax.text(0.10, y0 - i * dy, left,
                ha="left", va="top", transform=ax.transAxes,
                fontsize=11, color="#1A1A1A", zorder=2)
        ax.text(0.90, y0 - i * dy, right,
                ha="right", va="top", transform=ax.transAxes,
                fontsize=11, color="#555555", fontstyle="italic", zorder=2)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("Supplementary Figure S1 — PAM50 IHC-surrogate classification")
    print("=" * 70)

    adata = try_load_adata()

    if adata is None:
        print("  Using manuscript-reported percentages as fallback.")
        pcts = dict(REPORTED_PCT)
        render_fallback(pcts)
    else:
        print("  Computing percentages from AnnData…")
        pcts = compute_percentages(adata)
        # Sanity check: if computed values differ wildly from reported,
        # warn but still use the computed ones
        for gene, val in pcts.items():
            if abs(val - REPORTED_PCT[gene]) > 5.0:
                print(f"  [WARN] Computed {gene}: {val:.1f}% differs "
                      f"from reported {REPORTED_PCT[gene]:.1f}%; "
                      "verify your AnnData matches the training sample.")
        print(f"  Per-marker percentages: {pcts}")
        render_composite(adata, pcts)

    print()
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")
    print()


if __name__ == "__main__":
    main()
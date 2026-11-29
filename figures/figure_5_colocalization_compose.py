"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br


================================================================================
FIGURE 5 — Spatial Co-localization Analysis (Composition Script)
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Composes the main co-localization figure (manuscript Figure 5) from three
panels produced by step_13b_PAM50_Colocalization.py:

  (a) Spatial overview — the three prognostic niches (4, 7, 19) highlighted
      in the HER2-enriched Visium HD tissue
      (source: fig_1_spatial_overview.pdf)
  (b) Ripley's L cross-function — multi-scale spatial attraction/segregation
      with Monte Carlo confidence envelopes
      (source: fig_3_ripleys_L_cross_functions.pdf)
  (c) Edge enrichment heatmap — observed/expected direct contacts between
      niches in the cellular adjacency graph
      (source: fig_4_edge_enrichment_heatmap.pdf)

The KNN nearest-neighbor distance panel (fig_2) is reserved for the
Supplementary Information as a corroborating distance metric.

LAYOUT RATIONALE (v2 — improved readability):
  The three source panels have very different aspect ratios:
    - spatial overview:  ~1.45:1 (wide landscape)
    - Ripley's L:        ~3:1    (ultra-wide strip — 3 niche pairs side by side)
    - edge enrichment:   ~1.14:1 (near-square heatmap)

  The revised layout uses a 2x2 asymmetric grid that matches each panel's
  natural aspect ratio and gives statistical panels (b, c) more display area:
    - Row 1:  Panel (a) left  (~60% width) + Panel (c) right (~40% width)
              Both scaled to roughly equal display height.
    - Row 2:  Panel (b) full width (natural home for its 3:1 strip aspect)

  This design:
    * Gives Ripley's L its full deserved width (bottom row)
    * Preserves the heatmap's near-square aspect (top-right, square-ish)
    * Reduces panel (a) from full-width to left-half, freeing space for (c)
    * Panels (b) and (c) — the statistical evidence — become the visual anchor

Inputs:
  /Volumes/PostDoc/phase_colocalization_outputs/fig_1_spatial_overview.pdf
  /Volumes/PostDoc/phase_colocalization_outputs/fig_3_ripleys_L_cross_functions.pdf
  /Volumes/PostDoc/phase_colocalization_outputs/fig_4_edge_enrichment_heatmap.pdf

Output:
  /Volumes/PostDoc/manuscript_figures/figure_5_colocalization.pdf
  /Volumes/PostDoc/manuscript_figures/figure_5_colocalization.png

Dependencies:
  pip install pdf2image pillow matplotlib --break-system-packages
  brew install poppler

USAGE:
  python3 figure_5_compose.py
================================================================================
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pdf2image import convert_from_path

# ── Paths ─────────────────────────────────────────────────────────────────────
COLOC_DIR = Path("/Volumes/PostDoc/phase_colocalization_outputs")
OUT_DIR   = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)

PANEL_A_FILE = COLOC_DIR / "fig_1_spatial_overview.pdf"           # spatial overview
PANEL_B_FILE = COLOC_DIR / "fig_3_ripleys_L_cross_functions.pdf"  # Ripley's L
PANEL_C_FILE = COLOC_DIR / "fig_4_edge_enrichment_heatmap.pdf"    # edge enrichment

# Render resolution for the source PDFs
DPI = 600


def pdf_to_image(pdf_path):
    """Convert first page of a PDF to a PIL image, with a helpful error."""
    if not pdf_path.exists():
        available = sorted([p.name for p in pdf_path.parent.glob("*.pdf")
                            if not p.name.startswith("._")])
        raise FileNotFoundError(
            f"Expected co-localization panel not found: {pdf_path}\n"
            f"Available files in {pdf_path.parent}:\n  {available}\n"
            f"(Run step_13b_PAM50_Colocalization.py first to generate the panels.)"
        )
    return convert_from_path(str(pdf_path), dpi=DPI)[0]


def main():
    print("=" * 70)
    print("Figure 5 — Spatial co-localization composition (v2 layout)")
    print("=" * 70)
    print()

    print("Loading panels...")
    img_a = pdf_to_image(PANEL_A_FILE)
    print(f"  (a) spatial overview : {PANEL_A_FILE.name}  [{img_a.width}x{img_a.height}]")
    img_b = pdf_to_image(PANEL_B_FILE)
    print(f"  (b) Ripley's L       : {PANEL_B_FILE.name}  [{img_b.width}x{img_b.height}]")
    img_c = pdf_to_image(PANEL_C_FILE)
    print(f"  (c) edge enrichment  : {PANEL_C_FILE.name}  [{img_c.width}x{img_c.height}]")
    print()

    # ── Compose figure ──────────────────────────────────────────────────────
    # Layout v2 — 2x2 asymmetric grid:
    #   Row 1: Panel (a) left (~58% width) + Panel (c) right (~42% width)
    #   Row 2: Panel (b) full width (Ripley's L 3:1 strip)
    #
    # Tuned dimensions:
    #   figsize=(8.0, 7.0): wider and shorter than v1's (7.2, 6.2). The
    #     extra width accommodates the two-column top row; the reduced
    #     height keeps the figure from becoming page-tall.
    #   height_ratios=[1.10, 0.75]: gives panel (b) proportionally more
    #     vertical room than v1, since it is now the primary evidence panel.
    fig = plt.figure(figsize=(8.0, 7.0), facecolor="white")
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[1.10, 0.75],
        hspace=0.08,
        left=0.02, right=0.98, top=0.985, bottom=0.015,
    )

    # ── Row 1: Spatial overview (a) + Edge enrichment heatmap (c) ────────
    # Sub-gridspec splits the top row. Panel (a) is landscape (1.45:1) so it
    # gets more width; panel (c) is near-square and takes the remainder.
    gs_top = gs[0, 0].subgridspec(1, 2, width_ratios=[0.58, 0.42],
                                  wspace=0.05)

    # Panel (a): spatial overview (top-left)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.imshow(img_a)  # default aspect — preserves the tissue proportions
    ax_a.axis("off")
    ax_a.text(0.005, 1.0, "a", transform=ax_a.transAxes,
              fontsize=22, fontweight="bold", family="sans-serif",
              ha="left", va="top")

    # Panel (c): edge enrichment heatmap (top-right)
    ax_c = fig.add_subplot(gs_top[0, 1])
    ax_c.imshow(img_c)  # default aspect — square heatmap stays square
    ax_c.axis("off")
    ax_c.text(0.02, 1.0, "c", transform=ax_c.transAxes,
              fontsize=22, fontweight="bold", family="sans-serif",
              ha="left", va="top")

    # ── Row 2: Ripley's L cross-functions (b, full width) ────────────────
    # Ripley's L is a 3:1 ultra-wide strip, so full-width placement is its
    # natural home. Panel (b) is the primary evidence for the segregation
    # claim and now gets the full page width for readable curves and labels.
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.imshow(img_b)  # default aspect — keeps the curves undistorted
    ax_b.axis("off")
    ax_b.text(0.005, 1.0, "b", transform=ax_b.transAxes,
              fontsize=22, fontweight="bold", family="sans-serif",
              ha="left", va="top")

    # ── Save ────────────────────────────────────────────────────────────────
    out_pdf = OUT_DIR / "figure_5_colocalization.pdf"
    out_png = OUT_DIR / "figure_5_colocalization.png"
    plt.savefig(out_pdf, dpi=600, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close()

    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    print()
    print("Note: the KNN distance panel (fig_2_knn_distance_distributions.pdf)")
    print("is reserved for Supplementary Information as a corroborating metric.")


if __name__ == "__main__":
    main()
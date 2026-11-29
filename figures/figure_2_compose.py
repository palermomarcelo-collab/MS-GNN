"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br

================================================================================
FIGURE 2 — Niche Discovery (Composition Script)
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Composes a 3-panel figure from existing Phase G outputs:
  (a) UMAP projection of MS-GNN embeddings colored by Leiden niche
  (b) Spatial map of niches on the Visium HD tissue
  (c) Top-marker dotplot showing distinguishing genes per niche

Inputs (existing PDFs from your pipeline):
  /Volumes/PostDoc/phase_g_outputs/niche_umap.pdf
  /Volumes/PostDoc/phase_g_outputs/niche_spatial_map_light.pdf
  /Volumes/PostDoc/phase_g_outputs/niche_biomarkers_dotplot.pdf

Output:
  /Volumes/PostDoc/manuscript_figures/figure_2_niche_discovery.pdf
  /Volumes/PostDoc/manuscript_figures/figure_2_niche_discovery.png

Dependencies:
  pip install pdf2image pillow matplotlib   --break-system-packages
  brew install poppler   # required by pdf2image for PDF rendering

Run from anywhere; paths are absolute.
================================================================================
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pdf2image import convert_from_path

# ── Paths ─────────────────────────────────────────────────────────────────────
PHASE_G = Path("/Volumes/PostDoc/phase_g_outputs")
OUT_DIR = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)

# PANEL_A = PHASE_G / "niche_umap.pdf"
# PANEL_B = PHASE_G / "niche_spatial_map_light.pdf"
# PANEL_C = PHASE_G / "niche_biomarkers_dotplot.pdf"

PANEL_A = PHASE_G / "niche_umap_18niches.pdf"
PANEL_B = PHASE_G / "niche_spatial_map_18niches_fig2.pdf"
PANEL_C = PHASE_G / "niche_biomarkers_dotplot.pdf"  # already correct

# Convert PDFs to PIL images at high resolution
DPI = 600

def pdf_to_image(pdf_path):
    """Convert first page of PDF to PIL image."""
    images = convert_from_path(str(pdf_path), dpi=DPI)
    return images[0]

print("Loading panels...")
img_a = pdf_to_image(PANEL_A)
img_b = pdf_to_image(PANEL_B)
img_c = pdf_to_image(PANEL_C)

# ── Compose figure ────────────────────────────────────────────────────────────
# Layout: a + b side-by-side on top row; c spans full width on bottom row
# Aggressive gap reduction: negative hspace + manual subplots_adjust
fig = plt.figure(figsize=(7.2, 5.5), facecolor="white")
gs = fig.add_gridspec(2, 2, hspace=-0.4, wspace=0.02,
                     height_ratios=[1.0, 0.6])

# Panel a — UMAP (top-left)
ax_a = fig.add_subplot(gs[0, 0])
ax_a.imshow(img_a)
ax_a.axis("off")
ax_a.text(-0.05, 1.02, "a", transform=ax_a.transAxes,
          fontsize=12, fontweight="bold", family="sans-serif",
          ha="left", va="bottom")

# Panel b — Spatial map (top-right)
ax_b = fig.add_subplot(gs[0, 1])
ax_b.imshow(img_b)
ax_b.axis("off")
ax_b.text(-0.05, 1.02, "b", transform=ax_b.transAxes,
          fontsize=12, fontweight="bold", family="sans-serif",
          ha="left", va="bottom")

# Panel c — Dotplot (bottom, full width)
ax_c = fig.add_subplot(gs[1, :])
ax_c.imshow(img_c)
ax_c.axis("off")
ax_c.text(-0.025, 1.02, "c", transform=ax_c.transAxes,
          fontsize=12, fontweight="bold", family="sans-serif",
          ha="left", va="bottom")

# Force aggressive vertical compression — overrides any default padding
plt.subplots_adjust(hspace=-0.4, wspace=0.02, top=0.96, bottom=0.04)

# Save
out_pdf = OUT_DIR / "figure_2_niche_discovery.pdf"
out_png = OUT_DIR / "figure_2_niche_discovery.png"
plt.savefig(out_pdf, dpi=1200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
plt.savefig(out_png, dpi=1200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
plt.close()

print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
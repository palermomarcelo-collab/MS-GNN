"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br


================================================================================
FIGURE 4 — PAM50 Forest Plot + Niche 19 Spatial Location (Composition Script)
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Composes the updated Figure 4 with two panels side-by-side:

  (a) Forest plot of niche × PAM50 subtype prognostic effects
      (existing PDF: forest_pam50_niche_survival.pdf)
  (b) Niche 19 spatial location in the Visium HD HER2-enriched tumor
      (generated fresh here from cellular_nodes_with_niches.parquet)

This makes the visual connection between the statistical headline result
(Niche 19 × HER2-enriched, p=0.033) and the underlying biology
(where Niche 19 actually lives in the trained tumor).

Inputs:
  /Volumes/PostDoc/phase_pam50_outputs/forest_pam50_niche_survival.pdf
  /Volumes/PostDoc/phase_colocalization_outputs/cellular_nodes_with_niches.parquet

Output:
  /Volumes/PostDoc/manuscript_figures/figure_4_pam50_with_spatial.pdf
  /Volumes/PostDoc/manuscript_figures/figure_4_pam50_with_spatial.png

Dependencies:
  pip install pdf2image pillow matplotlib pandas pyarrow --break-system-packages
  brew install poppler

================================================================================
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pdf2image import convert_from_path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE         = Path("/Volumes/PostDoc")
FOREST_PDF   = BASE / "phase_pam50_outputs" / "forest_pam50_niche_survival.pdf"
NICHES_PQ    = BASE / "phase_colocalization_outputs" / "cellular_nodes_with_niches.parquet"
OUT_DIR      = BASE / "manuscript_figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
NICHE19_COLOR = "#E91E63"   # pink — matches step_13's harmful niche color
BG_COLOR      = "#E0E0E0"   # light grey for non-Niche-19 cells


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Generate clean Niche 19 spatial plot
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading cached niche assignments...")
nodes_df = pd.read_parquet(str(NICHES_PQ))
print(f"  Total cells: {len(nodes_df):,}")

# Verify Niche 19 is present
if 19 not in nodes_df["niche"].unique():
    raise ValueError(
        f"Niche 19 not found in {NICHES_PQ}. "
        f"Available niches: {sorted(nodes_df['niche'].unique().tolist())}"
    )

niche19_mask = nodes_df["niche"].values == 19
n_niche19 = int(niche19_mask.sum())
pct_niche19 = 100 * n_niche19 / len(nodes_df)
print(f"  Niche 19 cells: {n_niche19:,} ({pct_niche19:.2f}%)")

# Extract coordinates
coords_all = nodes_df[["x_coord", "y_coord"]].to_numpy()
coords_n19 = coords_all[niche19_mask]

# Generate a standalone spatial plot of Niche 19
# CHANGED: figsize from (7, 7) to (9, 7) so the tissue (which is wider
# than tall) fills the panel without internal whitespace
print("Rendering Niche 19 spatial plot...")
fig_spatial, ax = plt.subplots(figsize=(9, 7), facecolor="white")

# Light-grey background: all cells
ax.scatter(coords_all[:, 0], coords_all[:, 1],
           c=BG_COLOR, s=0.5, alpha=0.4, rasterized=True, zorder=1)

# Highlighted: Niche 19 only
ax.scatter(coords_n19[:, 0], coords_n19[:, 1],
           c=NICHE19_COLOR, s=4, alpha=0.85, rasterized=True, zorder=3,
           label="Niche 19")

# Styling
ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_xticks([])
ax.set_yticks([])
for spine in ["top", "right", "bottom", "left"]:
    ax.spines[spine].set_visible(False)

# FONT BUMP: legend 11 → 16 for visibility at composite size
ax.legend(markerscale=4, fontsize=16, loc="upper right",
          framealpha=0.95, frameon=True, edgecolor="#9E9E9E")

# Save as temp PDF that we'll then embed
tmp_spatial_pdf = OUT_DIR / "_tmp_niche19_spatial.pdf"
plt.savefig(tmp_spatial_pdf, dpi=300, bbox_inches="tight",
            pad_inches=0.05, facecolor="white")
plt.close()
print(f"  Generated: {tmp_spatial_pdf.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: Compose two-panel figure
# ═══════════════════════════════════════════════════════════════════════════════
print("\nComposing two-panel figure...")

# Higher DPI for crisper composite (was 300)
DPI = 600
img_a = convert_from_path(str(FOREST_PDF), dpi=DPI)[0]
img_b = convert_from_path(str(tmp_spatial_pdf), dpi=DPI)[0]

# CHANGED: figsize from (14, 6.5) to (12, 6) — narrower, closer to journal
# double-column proportions
fig = plt.figure(figsize=(12, 6), facecolor="white")

# CHANGED width_ratios from [1.4, 1.0] to [1.2, 1.0] — gives spatial map
# proportionally more room while keeping forest plot dominant
# CHANGED wspace from 0.05 to 0.0 — zero gap (was -0.05 which caused the
# panels to overlap, with the spatial map's "b" label colliding with the
# forest plot's legend)
gs = fig.add_gridspec(1, 2, wspace=0.0, width_ratios=[1.2, 1.0])

# Panel a — Forest plot
ax_a = fig.add_subplot(gs[0, 0])
ax_a.imshow(img_a, aspect="auto")  # aspect="auto" fills the axes box
ax_a.axis("off")
ax_a.text(-0.02, 1.02, "a", transform=ax_a.transAxes,
          fontsize=20, fontweight="bold", family="sans-serif",
          ha="left", va="bottom")

# Panel b — Niche 19 spatial location
# IMPORTANT: do NOT use aspect="auto" here — that would distort the tissue.
# The default aspect="equal" preserves the true tissue proportions, leaving
# some whitespace inside the panel but keeping the biology faithful.
ax_b = fig.add_subplot(gs[0, 1])
ax_b.imshow(img_b)  # default aspect — preserves tissue shape
ax_b.axis("off")
# Panel label positioned slightly inside panel b (was -0.02, now 0.05) to
# avoid colliding with the forest plot's legend in panel a, which extends
# slightly outside its axes box.
ax_b.text(0.05, 1.02, "b", transform=ax_b.transAxes,
          fontsize=20, fontweight="bold", family="sans-serif",
          ha="left", va="bottom")

# Tighter overall margins
plt.subplots_adjust(top=0.96, bottom=0.02, left=0.01, right=0.99)

# Save outputs at higher DPI
out_pdf = OUT_DIR / "figure_4_pam50_with_spatial.pdf"
out_png = OUT_DIR / "figure_4_pam50_with_spatial.png"
plt.savefig(out_pdf, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
plt.close()

# Clean up temp file
tmp_spatial_pdf.unlink()

print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
print("\nDone.")
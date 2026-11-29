"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br

================================================================================
FIGURE 3 — TCGA Survival Validation (Composition Script)
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Composes a 2x2 panel figure of the four prognostic niches from Phase H:
  (a) Niche 4   — Luminal A trend
  (b) Niche 6   — pan-subtype negative-control-style result
  (c) Niche 7   — protective in HER2-enriched
  (d) Niche 19  — harmful in HER2-enriched (headline result)

Inputs:
  Looks for PDF files in /Volumes/PostDoc/phase_h_tcga_results/ matching
  the niche IDs above. If your files use different names, update the
  PANEL_FILES dict below.

Output:
  /Volumes/PostDoc/manuscript_figures/figure_3_tcga_survival.pdf
  /Volumes/PostDoc/manuscript_figures/figure_3_tcga_survival.png

Dependencies:
  pip install pdf2image pillow matplotlib   --break-system-packages
  brew install poppler

================================================================================
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pdf2image import convert_from_path

# ── Paths ─────────────────────────────────────────────────────────────────────
PHASE_H = Path("/Volumes/PostDoc/phase_h_tcga_results")
OUT_DIR = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)

# ⚠ UPDATE THESE PATHS to match your actual file names in phase_h_tcga_results/
# The script will look for files containing these substrings.
PANEL_FILES = {
    "a": ("Niche 4",  "niche_4"),
    "b": ("Niche 6",  "niche_6"),
    "c": ("Niche 7",  "niche_7"),
    "d": ("Niche 19", "niche_19"),
}

def find_panel(substr):
    """Find first PDF in phase_h directory whose filename contains substr."""
    candidates = list(PHASE_H.glob(f"*{substr}*.pdf"))
    if not candidates:
        raise FileNotFoundError(
            f"No PDF found matching *{substr}* in {PHASE_H}\n"
            f"Files in directory: {[p.name for p in PHASE_H.glob('*.pdf')]}"
        )
    return candidates[0]

def pdf_to_image(pdf_path, dpi=600):
    """Convert PDF page to PIL image. Higher DPI = sharper composite, larger
    memory footprint. 600 DPI is a good balance for journal-quality output."""
    images = convert_from_path(str(pdf_path), dpi=dpi)
    return images[0]

print("Locating panels...")
panels = {}
for letter, (title, substr) in PANEL_FILES.items():
    path = find_panel(substr)
    print(f"  ({letter}) {title}: {path.name}")
    panels[letter] = (title, pdf_to_image(path))

# ── Compose figure (2x2 grid) ─────────────────────────────────────────────────
# Figure size matches journal double-column width (7 inches = ~180mm).
# Aspect ratio chosen so each panel sits close to its source aspect (8:7 from
# the updated source script), preventing whitespace inside each panel.
#
# Panel layout math:
#   4 panels in 2x2 grid, each 8:7 source aspect
#   Total width:  2 panels wide = 2 * (panel_w)  → set to 7.2 inches
#   Each panel: 3.6 inches wide × (3.6 * 7/8) = 3.15 inches tall
#   Total height: 2 panels tall ≈ 6.3 inches
fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 6.3),  # tighter than before (was 7.2, 7.2) — removes vertical slack
    facecolor="white",
)

# Tighter spacing between panels. hspace=0.02 leaves just enough room for
# panel labels (a,b,c,d) without creating visible whitespace.
fig.subplots_adjust(
    left=0.02, right=0.98,
    top=0.97, bottom=0.02,
    hspace=0.05,   # was 0.15 — major reduction
    wspace=0.05,   # was 0.10 — slight reduction
)

positions = [
    ("a", axes[0, 0]),
    ("b", axes[0, 1]),
    ("c", axes[1, 0]),
    ("d", axes[1, 1]),
]

for letter, ax in positions:
    title, img = panels[letter]
    # imshow with aspect='auto' lets the image fill the axes box completely
    # (no internal whitespace). The source PDFs already have proper aspect
    # ratios from figsize=(8,7), so this won't distort the curves.
    ax.imshow(img, aspect="auto")
    ax.axis("off")
    # Panel label (a, b, c, d) positioned at top-left of each panel.
    # Larger font (18pt) for visibility at journal print size.
    ax.text(
        -0.02, 1.02, letter,
        transform=ax.transAxes,
        fontsize=18, fontweight="bold", family="sans-serif",
        ha="left", va="bottom",
    )

out_pdf = OUT_DIR / "figure_3_tcga_survival.pdf"
out_png = OUT_DIR / "figure_3_tcga_survival.png"
# Higher DPI on the composite save for sharper text and curves at zoom
plt.savefig(out_pdf, dpi=600, bbox_inches="tight", pad_inches=0.05,
            facecolor="white")
plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.05,
            facecolor="white")
plt.close()

print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
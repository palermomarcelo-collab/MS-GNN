""""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
FIGURE 1 — MS-GNN Architecture Schematic
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Generates a publication-quality architecture diagram showing the complete
MS-GNN pipeline:

   H&E image → StarDist CNN → cellular graph → dual-stream GAT+MLP →
   fusion → 64-dim embedding → linear decoder → reconstructed expression

Designed for Nature Communications submission:
   - Single-column width: 89 mm  (3.5 inches)
   - Double-column width: 183 mm (7.2 inches)  ← used here
   - Output formats: PDF (vector) + PNG (300 dpi)
   - Sans-serif (Helvetica/Arial), 7-9 pt fonts

Run from any directory; outputs land next to the script.
================================================================================
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path

# ── Output paths ──────────────────────────────────────────────────────────────
OUT_DIR = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)
OUT_PDF = OUT_DIR / "figure_1_msgnn_architecture.pdf"
OUT_PNG = OUT_DIR / "figure_1_msgnn_architecture.png"

# ── Color palette (manuscript style) ──────────────────────────────────────────
C_INPUT_MORPH = "#FCE4EC"   # light pink — morphological input
C_INPUT_GENE  = "#E0F2F1"   # light teal — transcriptomic input
C_STREAM_GAT  = "#065A82"   # deep blue — GAT stream
C_STREAM_MLP  = "#1C7293"   # teal — MLP stream
C_FUSION      = "#0A2540"   # dark navy — fusion
C_EMBED       = "#06A77D"   # green — output embedding
C_DECODER     = "#F4A261"   # amber — decoder
C_TEXT        = "#1A1A1A"
C_MUTED       = "#4A5568"
C_BG          = "#FFFFFF"

# ── Setup ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.set_xlim(0, 14.4)
ax.set_ylim(0, 8)
ax.set_aspect("equal")
ax.axis("off")

# Helper: rounded box with text
def add_box(x, y, w, h, color, text, fontsize=8, fontcolor="white",
            text_offset_y=0, bold=False, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor=color, edgecolor=color, linewidth=0, alpha=alpha
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x + w/2, y + h/2 + text_offset_y, text,
            ha="center", va="center", fontsize=fontsize,
            color=fontcolor, weight=weight, family="sans-serif")

# Helper: arrow
def add_arrow(x1, y1, x2, y2, color=C_TEXT, lw=1.2):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=10,
        color=color, linewidth=lw
    )
    ax.add_patch(arrow)

# Helper: stage label above section
def stage_label(x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=8,
            style="italic", color=C_MUTED, family="sans-serif")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — INPUT (left side, vertically stacked)
# ═══════════════════════════════════════════════════════════════════════════════

stage_label(1.5, 7.4, "Inputs (per cell)")

# Morphology input
add_box(0.4, 5.4, 2.2, 1.1, C_INPUT_MORPH,
        "Morphology\n9 features", fontsize=9,
        fontcolor="#6A1B9A", bold=True)
ax.text(1.5, 5.05, "area, eccentricity, solidity,\nRGB intensities",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# Gene expression input
add_box(0.4, 2.4, 2.2, 1.1, C_INPUT_GENE,
        "Gene expression\n2,000 HVGs", fontsize=9,
        fontcolor="#00695C", bold=True)
ax.text(1.5, 2.05, "log-normalised\ntop highly variable",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# Note about cellular graph (above arrows to streams)
ax.text(3.6, 6.7, "+ KNN graph (k=5)", ha="center", va="center",
        fontsize=7, color=C_MUTED, style="italic", family="sans-serif")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — DUAL STREAMS (middle-left)
# ═══════════════════════════════════════════════════════════════════════════════

stage_label(4.8, 7.4, "Encoders")

# GAT stream (top)
add_box(3.6, 5.4, 2.6, 1.1, C_STREAM_GAT,
        "GAT × 2\n4 attention heads", fontsize=8, bold=True)
ax.text(4.9, 5.05, "morphology stream",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# MLP stream (bottom)
add_box(3.6, 2.4, 2.6, 1.1, C_STREAM_MLP,
        "MLP × 2\nBatchNorm + ReLU", fontsize=8, bold=True)
ax.text(4.9, 2.05, "transcriptomics stream",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# Arrows: input → stream
add_arrow(2.65, 5.95, 3.55, 5.95, color=C_TEXT, lw=1.4)
add_arrow(2.65, 2.95, 3.55, 2.95, color=C_TEXT, lw=1.4)

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — FUSION (center)
# ═══════════════════════════════════════════════════════════════════════════════

stage_label(7.4, 7.4, "Multimodal fusion")

# Fusion block
add_box(6.9, 3.8, 2.2, 1.7, C_FUSION,
        "Fusion\nconcat → FC → FC", fontsize=8, bold=True)
ax.text(8.0, 3.6, "→ 64-dim",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# Arrows: streams → fusion (converging)
add_arrow(6.25, 5.65, 6.9, 4.95, color=C_TEXT, lw=1.4)
add_arrow(6.25, 3.25, 6.9, 4.4, color=C_TEXT, lw=1.4)

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — EMBEDDING (right of fusion)
# ═══════════════════════════════════════════════════════════════════════════════

stage_label(10.2, 7.4, "Embedding")

# Embedding block (highlighted as the key output)
add_box(9.7, 3.8, 1.7, 1.7, C_EMBED,
        "z\n64-dim", fontsize=11, bold=True)
ax.text(10.55, 3.6, "per cell",
        ha="center", va="top", fontsize=6.5, color=C_MUTED,
        style="italic", family="sans-serif")

# Arrow: fusion → embedding
add_arrow(9.15, 4.65, 9.65, 4.65, color=C_TEXT, lw=1.4)

# Star marker around embedding to emphasize it as the output
star = mpatches.RegularPolygon(
    (10.55, 4.65), 5, radius=1.4, orientation=0,
    facecolor="none", edgecolor=C_EMBED, linewidth=1, linestyle="--", alpha=0.4
)

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — DECODER + RECONSTRUCTION TARGET (right)
# ═══════════════════════════════════════════════════════════════════════════════

stage_label(13.0, 7.4, "Decoder")

# Decoder block
add_box(11.9, 3.8, 1.2, 1.7, C_DECODER,
        "Linear\ndecoder", fontsize=8.5, bold=True)

# Arrow: embedding → decoder
add_arrow(11.45, 4.65, 11.9, 4.65, color=C_TEXT, lw=1.4)

# Output: reconstructed expression (to right of decoder)
ax.text(13.6, 4.95, "x̂",
        ha="center", va="center", fontsize=16, weight="bold",
        color=C_DECODER, family="serif")
ax.text(13.6, 4.4, "2,000 genes",
        ha="center", va="center", fontsize=7, color=C_MUTED,
        style="italic", family="sans-serif")

# Arrow: decoder → reconstructed
add_arrow(13.15, 4.65, 13.4, 4.65, color=C_TEXT, lw=1.4)

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING SIGNAL (loss feedback loop at bottom)
# ═══════════════════════════════════════════════════════════════════════════════

# MSE loss annotation
ax.text(12.8, 1.5, "MSE loss\n(20% masked cells)",
        ha="center", va="center", fontsize=7,
        color=C_DECODER, weight="bold", family="sans-serif",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=C_DECODER, linewidth=1))

# Dashed feedback arrow from reconstruction back to gene input (highlighting self-supervised loop)
arrow_loss = FancyArrowPatch(
    (13.6, 4.0), (13.6, 1.8),
    arrowstyle="-", linestyle="--", color=C_DECODER, linewidth=1, alpha=0.6
)
ax.add_patch(arrow_loss)
arrow_loss2 = FancyArrowPatch(
    (12.6, 1.5), (1.5, 1.5),
    arrowstyle="-", linestyle="--", color=C_DECODER, linewidth=1, alpha=0.6
)
ax.add_patch(arrow_loss2)
arrow_loss3 = FancyArrowPatch(
    (1.5, 1.7), (1.5, 2.4),
    arrowstyle="-|>", mutation_scale=8, linestyle="--",
    color=C_DECODER, linewidth=1, alpha=0.6
)
ax.add_patch(arrow_loss3)

# Loop annotation
ax.text(7.5, 1.2, "self-supervised reconstruction objective",
        ha="center", va="center", fontsize=7, style="italic",
        color=C_DECODER, family="sans-serif")

# ═══════════════════════════════════════════════════════════════════════════════
# DOWNSTREAM USES (annotated below embedding)
# ═══════════════════════════════════════════════════════════════════════════════

ax.text(10.55, 3.0, "↓ downstream", ha="center", va="center",
        fontsize=7, style="italic", color=C_MUTED, family="sans-serif")
ax.text(10.55, 2.5,
        "Leiden niches  •  TCGA survival\nXAI sub-states  •  co-localization",
        ha="center", va="center", fontsize=6.5, color=C_TEXT,
        family="sans-serif")

# ═══════════════════════════════════════════════════════════════════════════════
# Save outputs
# ═══════════════════════════════════════════════════════════════════════════════

plt.tight_layout()
plt.savefig(OUT_PDF, dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

print(f"Saved: {OUT_PDF}")
print(f"Saved: {OUT_PNG}")
"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
STEP 12B — Forest Plot of PAM50-Stratified Survival Results
MS-GNN Post-Doctoral Pipeline | Marcelo Benedeti Palermo | UNISINOS
================================================================================

Generates a publication-quality forest plot summarizing Niche × PAM50 survival
results. Reads pam50_survival_results.csv from Step 12 Task D.

X-AXIS LOGIC (signed -log10(p)):
   - Left side  (negative): "high_better" — high niche burden predicts better OS
   - Right side (positive): "high_worse"  — high niche burden predicts worse OS
   - Vertical dashed lines at ±log10(0.05) = ±1.30 indicate significance threshold
   - Significant points (|x| > 1.30) get asterisk annotation

OUTPUT:
   forest_pam50_niche_survival.pdf — supplementary figure for manuscript
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_CSV = Path("/Volumes/PostDoc/phase_pam50_outputs/pam50_survival_results.csv")
OUT_DIR     = Path("/Volumes/PostDoc/phase_pam50_outputs")
OUT_DIR.mkdir(exist_ok=True)

# ── Display config ────────────────────────────────────────────────────────────
PAM50_COLORS = {
    "Luminal A":     "#2196F3",
    "Luminal B":     "#FF9800",
    "Basal-like":    "#F44336",
    "HER2-enriched": "#9C27B0",
    "Normal-like":   "#4CAF50",
}

SUBTYPE_ORDER = ["HER2-enriched", "Basal-like", "Luminal A", "Luminal B", "Normal-like"]
NICHE_ORDER   = [19, 7, 6, 4]   # ordered for visual emphasis (19 on top)

SIG_THRESHOLD = 0.05
LOG_SIG       = -np.log10(SIG_THRESHOLD)   # ≈ 1.30

# ── Load and transform ────────────────────────────────────────────────────────
df = pd.read_csv(str(RESULTS_CSV))
df = df.dropna(subset=["p_value"])

# Signed -log10(p) — sign comes from direction
def signed_log_p(row):
    if row["p_value"] is None or pd.isna(row["p_value"]):
        return 0.0
    val = -np.log10(row["p_value"])
    return val if row["direction"] == "high_worse" else -val

df["signed_log_p"] = df.apply(signed_log_p, axis=1)
df["significant"]  = df["p_value"] < SIG_THRESHOLD

# Build y-axis positions: grouped by niche, rows per subtype
rows = []
y = 0
y_labels = []
y_groups = []   # for niche separators
group_y = []

for niche in NICHE_ORDER:
    block = df[df["niche"] == niche]
    block_start = y
    for subtype in SUBTYPE_ORDER:
        rec = block[block["subtype"] == subtype]
        if len(rec) == 0:
            continue
        r = rec.iloc[0].to_dict()
        r["y"] = y
        rows.append(r)
        y_labels.append(subtype)
        y += 1
    group_y.append((niche, block_start, y - 1))
    y += 0.8   # gap between niches

plot_df = pd.DataFrame(rows)

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 9))

# Background bands for each niche group (alternate light/dark)
for i, (niche, y_start, y_end) in enumerate(group_y):
    color = "#F8F9FA" if i % 2 == 0 else "#FFFFFF"
    ax.axhspan(y_start - 0.45, y_end + 0.45, facecolor=color, zorder=0)

# Zero line
ax.axvline(0, color="#212121", linewidth=1.0, linestyle="-", alpha=0.6, zorder=1)

# Significance threshold lines
for x in [-LOG_SIG, LOG_SIG]:
    ax.axvline(x, color="#9E9E9E", linewidth=0.9, linestyle="--",
               alpha=0.7, zorder=1)

# Plot each point with three-tier visual hierarchy:
#   significant (p<0.05)        → filled + solid black thick outline
#   trend       (0.05≤p<0.10)   → filled + dashed black outline
#   null        (p≥0.10)        → faded fill, thin grey outline
for _, r in plot_df.iterrows():
    color   = PAM50_COLORS.get(r["subtype"], "#9E9E9E")
    p       = r["p_value"]
    is_sig   = p < 0.05
    is_trend = (0.05 <= p < 0.10)

    if is_sig:
        marker_s, edge_lw, edge_c, alpha, ls = 220, 2.2, "#212121", 1.0, "solid"
    elif is_trend:
        marker_s, edge_lw, edge_c, alpha, ls = 180, 2.0, "#212121", 1.0, "dashed"
    else:
        marker_s, edge_lw, edge_c, alpha, ls = 90, 1.0, "#616161", 0.55, "solid"

    sc = ax.scatter(r["signed_log_p"], r["y"],
                    s=marker_s, c=color, edgecolors=edge_c,
                    linewidths=edge_lw, alpha=alpha, zorder=3)
    sc.set_linestyle(ls)

    # Annotation: significant gets bold asterisk, trend gets italic "(trend)"
    # FONT BUMP: 9 → 13 for visibility at composite size
    if is_sig or is_trend:
        offset = 0.35 if r["signed_log_p"] > 0 else -0.35
        ha     = "left" if r["signed_log_p"] > 0 else "right"
        if is_sig:
            label_txt   = f"p={p:.3f} *"
            label_style = dict(fontweight="bold", color="#212121", fontstyle="normal")
        else:
            label_txt   = f"p={p:.3f} (trend)"
            label_style = dict(fontweight="normal", color="#5D4037", fontstyle="italic")
        ax.text(r["signed_log_p"] + offset, r["y"], label_txt,
                ha=ha, va="center", fontsize=13, zorder=4, **label_style)

    # Right-side N annotation — FONT BUMP: 8 → 11
    n_txt = f"n={int(r['n_total'])}"
    ax.text(3.4, r["y"], n_txt, ha="left", va="center",
            fontsize=11, color="#616161", zorder=4)

# Niche group labels and dividers — FONT BUMP: 12 → 16
for niche, y_start, y_end in group_y:
    mid = (y_start + y_end) / 2
    ax.text(-3.4, mid, f"Niche\n{niche}",
            ha="center", va="center",
            fontsize=16, fontweight="bold", color="#212121")
    # Subtle divider
    if niche != group_y[-1][0]:
        ax.axhline(y_end + 0.85, color="#E0E0E0", linewidth=0.6, zorder=1)

# Direction annotations at top — FONT BUMP: 9 → 13
ax.text(-LOG_SIG - 0.15, max(plot_df["y"]) + 1.3,
        "← high burden\nbetter survival",
        ha="right", va="bottom", fontsize=13, color="#1f77b4",
        fontweight="bold", style="italic")
ax.text(LOG_SIG + 0.15, max(plot_df["y"]) + 1.3,
        "high burden →\nworse survival",
        ha="left", va="bottom", fontsize=13, color="#d62728",
        fontweight="bold", style="italic")

# Significance line labels — FONT BUMP: 7 → 10
ax.text(-LOG_SIG, -1.2, "p=0.05", ha="center", va="top",
        fontsize=10, color="#9E9E9E", style="italic")
ax.text(LOG_SIG, -1.2, "p=0.05", ha="center", va="top",
        fontsize=10, color="#9E9E9E", style="italic")
ax.text(0, -1.2, "p=1.0", ha="center", va="top",
        fontsize=10, color="#9E9E9E", style="italic")

# Y-axis: subtype labels — FONT BUMP: 10 → 14
ax.set_yticks(plot_df["y"].values)
ax.set_yticklabels(plot_df["subtype"].values, fontsize=14)
ax.invert_yaxis()

# X-axis — FONT BUMPS: label 11 → 15, ticks 9 → 13
ax.set_xlim(-3.9, 3.9)
ax.set_xlabel("Signed −log₁₀(p)   (direction × significance)",
              fontsize=15, fontweight="bold")
ax.set_xticks([-3, -2, -LOG_SIG, 0, LOG_SIG, 2, 3])
ax.set_xticklabels(["−3", "−2", "−1.3", "0", "1.3", "2", "3"], fontsize=13)

# Legend for PAM50 subtypes — FONT BUMPS: 9 → 13, title 10 → 14
legend_patches = [mpatches.Patch(color=PAM50_COLORS[s], label=s)
                  for s in SUBTYPE_ORDER]
legend_patches.append(
    mpatches.Patch(facecolor="white", edgecolor="#212121", linewidth=2,
                   label="significant (p<0.05)")
)
legend_patches.append(
    mpatches.Patch(facecolor="white", edgecolor="#212121", linewidth=2,
                   linestyle="dashed", label="trend (0.05≤p<0.10)")
)
ax.legend(handles=legend_patches, loc="upper left",
          bbox_to_anchor=(1.02, 1.0),
          fontsize=13, title="PAM50 Subtype", title_fontsize=14,
          framealpha=0.95)

# Title
# fig.suptitle(
#    "MS-GNN Niche × PAM50 Stratified Survival in TCGA BRCA\n"
#    "Forest Plot — Within-Subtype Median Split | Signed −log₁₀(p)",
#    fontsize=13, fontweight="bold", y=0.99
# )



# Spines
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#E0E0E0")
ax.spines["bottom"].set_color("#616161")

ax.grid(False)
plt.tight_layout()

# Save
out_path = OUT_DIR / "forest_pam50_niche_survival.pdf"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.savefig(OUT_DIR / "forest_pam50_niche_survival.png",
            dpi=200, bbox_inches="tight")
plt.close()

print(f"Saved → {out_path}")
print(f"Saved → {OUT_DIR / 'forest_pam50_niche_survival.png'}")

# Print summary
print("\nSignificant findings (p<0.05):")
sig_only = plot_df[plot_df["significant"]].sort_values("p_value")
for _, r in sig_only.iterrows():
    arrow = "↑ worse" if r["direction"] == "high_worse" else "↓ better"
    print(f"  Niche {int(r['niche']):>2} × {r['subtype']:<14} "
          f"p={r['p_value']:.4f}  {arrow}  (n={int(r['n_total'])})")

print("\nTrend findings (0.05 ≤ p < 0.10):")
trend_only = plot_df[(plot_df["p_value"] >= 0.05) &
                     (plot_df["p_value"] < 0.10)].sort_values("p_value")
if len(trend_only) > 0:
    for _, r in trend_only.iterrows():
        arrow = "↑ worse" if r["direction"] == "high_worse" else "↓ better"
        print(f"  Niche {int(r['niche']):>2} × {r['subtype']:<14} "
              f"p={r['p_value']:.4f}  {arrow}  (n={int(r['n_total'])})")
else:
    print("  None.")
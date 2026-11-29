"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
STEP 12 — PAM50 Molecular Subtype Integration (Phase-H Aligned)
MS-GNN Post-Doctoral Pipeline | Marcelo Benedeti Palermo | UNISINOS
================================================================================

METHODOLOGY ALIGNMENT WITH PHASE H (step_10_tcga_validation_automated.py):
  * Niche burden = mean expression of top-50 niche signature genes in TCGA
  * Signature source: phase_g_outputs/niche_gene_signatures.csv ({niche}_n columns)
  * Time unit: months (days / 30.44)
  * Statistical test: log-rank, alpha=0.05

PAM50 STRATIFICATION:
  * Compute signature score per patient once (whole cohort)
  * Split high/low at WITHIN-SUBTYPE median (not global) — rigorous biostat
  * Generate one multi-panel KM figure per niche, panels = PAM50 subtypes
  * Export master results CSV for supplementary table

TASKS:
  A. Assign spatial PAM50 subtype to each Visium HD spot
  B. Spatial maps — PAM50 distribution + surrogate gene expression panels
  C. Overlay PAM50 onto MS-GNN niches (heatmap + barplot)
  D. TCGA survival per niche stratified by PAM50 + master results CSV

VERIFIED COLUMN NAMES (from step_12a output):
  PAM50_COL  = "PAM50Call_RNAseq"     [LumA, LumB, Basal, Normal, Her2]
  TIME_COL   = "OS_Time_nature2012"   (days, float64)
  EVENT_COL  = "OS_event_nature2012"  (0/1, float64)

VISIUM HD BIOLOGICAL CONTEXT (from step_12a):
  ESR1: 0.7% spots | ERBB2: 70.5% | MKI67: 4.6% | PGR: 0.0%
  → Sample is HER2-enriched (ER-/PR-/ERBB2+)

OUTPUTS (saved to /Volumes/PostDoc/phase_pam50_outputs/):
  Spatial:
    - pam50_spatial_map.pdf
    - pam50_gene_expression.pdf
    - pam50_niche_overlap_heatmap.pdf
    - pam50_niche_barplot.pdf
  Survival:
    - survival_niche_{N}_by_pam50.pdf   (one per significant niche)
    - pam50_survival_results.csv         (all niche × subtype p-values)
  Diagnostic:
    - pam50_summary_report.txt
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.spatial import cKDTree
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0
sns.set_style("whitegrid")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE          = Path("/Volumes/PostDoc")
VISIUM_H5     = BASE / "scanpy_8um_dataset/filtered_feature_bc_matrix.h5"
NODES_PARQUET = BASE / "scanpy_8um_dataset/extracted_features/cellular_nodes.parquet"
SIGNATURES    = BASE / "phase_g_outputs/niche_gene_signatures.csv"
TCGA_CLINICAL = BASE / "tcga_data/TCGA.BRCA.sampleMap-BRCA_clinicalMatrix"
TCGA_EXPR     = BASE / "tcga_data/TCGA.BRCA.sampleMap-HiSeqV2"
OUT_DIR       = BASE / "phase_pam50_outputs"
OUT_DIR.mkdir(exist_ok=True)

# ── Verified TCGA column names ────────────────────────────────────────────────
PAM50_COL  = "PAM50Call_RNAseq"
TIME_COL   = "OS_Time_nature2012"
EVENT_COL  = "OS_event_nature2012"

# ── Constants ─────────────────────────────────────────────────────────────────
PAM50_GENES     = ["ESR1", "ERBB2", "MKI67", "PGR"]
SIGNATURE_SIZE  = 50         # match Phase H
TARGET_NICHES   = [4, 6, 7, 19]

PAM50_COLORS = {
    "Luminal A":          "#2196F3",
    "Luminal B (HER2-)":  "#FF9800",
    "Luminal B (HER2+)":  "#FF5722",
    "HER2-enriched":      "#9C27B0",
    "Basal-like / TNBC":  "#F44336",
    "Unclassified":       "#9E9E9E",
}

TCGA_PAM50_MAP = {
    "LumA":   "Luminal A",
    "LumB":   "Luminal B",
    "Basal":  "Basal-like",
    "Her2":   "HER2-enriched",
    "Normal": "Normal-like",
}

TCGA_PAM50_COLORS = {
    "Luminal A":     "#2196F3",
    "Luminal B":     "#FF9800",
    "Basal-like":    "#F44336",
    "HER2-enriched": "#9C27B0",
    "Normal-like":   "#4CAF50",
}

GENE_CMAPS = {"ESR1": "Reds", "ERBB2": "Purples", "MKI67": "Oranges", "PGR": "Greens"}

REPORT = []
def log(msg=""):
    print(msg)
    REPORT.append(str(msg))

def section(title):
    bar = "=" * 72
    log(f"\n{bar}\n  {title}\n{bar}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK A — Spatial PAM50 Assignment (Visium HD)
# ══════════════════════════════════════════════════════════════════════════════
section("TASK A — Spatial PAM50 Assignment on Visium HD")

log(f"Loading Visium HD matrix: {VISIUM_H5}")
adata = sc.read_10x_h5(str(VISIUM_H5))
log(f"Matrix: {adata.n_obs:,} spots × {adata.n_vars:,} genes")

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Extract expression
expr_df = pd.DataFrame(index=adata.obs_names)
for gene in PAM50_GENES:
    expr_df[gene] = adata[:, gene].X.toarray().flatten()

# Binarize at median of expressing spots
def binarize_gene(series):
    nonzero = series[series > 0]
    threshold = nonzero.median() if len(nonzero) > 0 else 0.0
    return (series > threshold).astype(int)

for gene in PAM50_GENES:
    expr_df[f"{gene}_bin"] = binarize_gene(expr_df[gene])

# PAM50 IHC surrogate logic (Guiu et al. 2012, Table 1)
def assign_pam50(row):
    e, h, m = row["ESR1_bin"], row["ERBB2_bin"], row["MKI67_bin"]
    if e and h:                    return "Luminal B (HER2+)"
    if e and not h and not m:      return "Luminal A"
    if e and not h and m:          return "Luminal B (HER2-)"
    if not e and h:                return "HER2-enriched"
    if not e and not h:            return "Basal-like / TNBC"
    return "Unclassified"

expr_df["PAM50_subtype"] = expr_df.apply(assign_pam50, axis=1)

# Coordinates
if "spatial" in adata.obsm:
    coords = pd.DataFrame(adata.obsm["spatial"],
                          index=adata.obs_names, columns=["x", "y"])
else:
    coords = pd.DataFrame({"x": 0.0, "y": 0.0}, index=adata.obs_names)
spot_df = pd.concat([expr_df, coords], axis=1)

counts   = spot_df["PAM50_subtype"].value_counts()
dominant = counts.idxmax()
log("\nPAM50 subtype distribution (Visium HD spots):")
for k, v in counts.items():
    log(f"  {k:<22} n={v:>7,}  ({100*v/len(spot_df):5.1f}%)")
log(f"\n>>> DOMINANT SUBTYPE: {dominant} ({100*counts[dominant]/len(spot_df):.1f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK B — Spatial Figures
# ══════════════════════════════════════════════════════════════════════════════
section("TASK B — Spatial Figures")

# Fig 1: PAM50 spatial map
log("Generating pam50_spatial_map.pdf ...")
fig, ax = plt.subplots(figsize=(10, 9))
for subtype in counts.index:
    mask = spot_df["PAM50_subtype"] == subtype
    ax.scatter(spot_df.loc[mask, "x"], spot_df.loc[mask, "y"],
               c=PAM50_COLORS.get(subtype, "#9E9E9E"),
               s=1.5, alpha=0.6, rasterized=True,
               label=f"{subtype} ({counts[subtype]:,})")
ax.set_title("Spatial PAM50 Subtype Map — Visium HD 8µm\n"
             "IHC Surrogate Classification (Guiu et al. 2012)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Spatial X"); ax.set_ylabel("Spatial Y")
ax.invert_yaxis(); ax.set_aspect("equal")
ax.legend(markerscale=6, fontsize=8, title="PAM50 Subtype",
          title_fontsize=9, loc="upper right", framealpha=0.9)
plt.tight_layout()
plt.savefig(OUT_DIR / "pam50_spatial_map.pdf", dpi=150, bbox_inches="tight")
plt.close()
log(f"  Saved → pam50_spatial_map.pdf")

# Fig 2: Surrogate gene expression panels
log("Generating pam50_gene_expression.pdf ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, gene in zip(axes.flatten(), PAM50_GENES):
    vals = spot_df[gene].values
    sc_plot = ax.scatter(spot_df["x"], spot_df["y"], c=vals,
                         cmap=GENE_CMAPS[gene], s=1.2, alpha=0.7,
                         rasterized=True,
                         vmin=np.percentile(vals, 5),
                         vmax=np.percentile(vals, 95))
    plt.colorbar(sc_plot, ax=ax, fraction=0.03, pad=0.04, label="log-norm")
    ax.set_title(f"{gene}  ({100*(vals>0).mean():.1f}% spots express)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.invert_yaxis(); ax.set_aspect("equal")
fig.suptitle("PAM50 IHC Surrogate Genes — Spatial Expression\n"
             "ESR1 · ERBB2 · MKI67 · PGR",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "pam50_gene_expression.pdf", dpi=150, bbox_inches="tight")
plt.close()
log(f"  Saved → pam50_gene_expression.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# TASK C — PAM50 × MS-GNN Niche Overlay
# ══════════════════════════════════════════════════════════════════════════════
section("TASK C — PAM50 × MS-GNN Niche Overlay")

log(f"Loading nodes: {NODES_PARQUET}")
nodes_df = pd.read_parquet(str(NODES_PARQUET))
log(f"Nodes: {len(nodes_df):,} | Columns: {list(nodes_df.columns)}")

# cKDTree spot → node assignment
if {"x", "y"}.issubset(nodes_df.columns):
    tree   = cKDTree(spot_df[["x", "y"]].values)
    _, idx = tree.query(nodes_df[["x", "y"]].values, k=1)
    nodes_df["PAM50_subtype"] = spot_df["PAM50_subtype"].values[idx]
    log("PAM50 assigned to nodes via nearest-spot cKDTree.")
else:
    log("[WARNING] x/y not in nodes_df — skipping spatial alignment.")
    nodes_df["PAM50_subtype"] = "Unclassified"

niche_col = next((c for c in ["niche", "niche_label", "cluster", "leiden"]
                  if c in nodes_df.columns), None)

if niche_col:
    log(f"Niche column: '{niche_col}'")
    overlap = pd.crosstab(nodes_df[niche_col], nodes_df["PAM50_subtype"],
                          normalize="index") * 100
    log(f"\nPAM50 composition per niche (row %, top {len(overlap)} niches):")
    log(overlap.round(1).to_string())

    # Fig 3: heatmap
    log("\nGenerating pam50_niche_overlap_heatmap.pdf ...")
    fig, ax = plt.subplots(figsize=(10, max(6, len(overlap) * 0.4)))
    sns.heatmap(overlap, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.4, linecolor="white",
                cbar_kws={"label": "% of niche nodes"}, ax=ax)
    ax.set_title("PAM50 Composition per MS-GNN Niche (row-normalized %)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("PAM50 Subtype"); ax.set_ylabel("Niche ID")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pam50_niche_overlap_heatmap.pdf",
                dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved → pam50_niche_overlap_heatmap.pdf")

    # Fig 4: target niches barplot
    log("Generating pam50_niche_barplot.pdf ...")
    target_overlap = overlap.loc[overlap.index.isin(TARGET_NICHES)]
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(target_overlap))
    for col in target_overlap.columns:
        color = PAM50_COLORS.get(col, "#9E9E9E")
        ax.bar(target_overlap.index.astype(str), target_overlap[col],
               bottom=bottom, color=color, label=col,
               edgecolor="white", linewidth=0.4)
        bottom += target_overlap[col].values
    ax.set_xlabel("Niche ID", fontsize=11)
    ax.set_ylabel("% of nodes", fontsize=11)
    ax.set_title("PAM50 Composition of Key MS-GNN Niches (4 · 6 · 7 · 19)",
                 fontsize=12, fontweight="bold")
    ax.legend(title="PAM50 Subtype", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=9, title_fontsize=9)
    ax.set_ylim(0, 108)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pam50_niche_barplot.pdf",
                dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved → pam50_niche_barplot.pdf")
else:
    log("[INFO] No niche column in nodes_df — Task C overlay skipped.")

# ══════════════════════════════════════════════════════════════════════════════
# TASK D — TCGA Survival Stratified by PAM50 (Phase-H Aligned)
# ══════════════════════════════════════════════════════════════════════════════
section("TASK D — TCGA Survival Stratified by PAM50")

# 1) Load TCGA clinical (mirrors Phase H load_and_prep_clinical_data + PAM50)
log(f"Loading TCGA clinical: {TCGA_CLINICAL}")
clin = pd.read_csv(str(TCGA_CLINICAL), sep="\t", index_col=0, low_memory=False)
log(f"Clinical: {clin.shape[0]} patients × {clin.shape[1]} variables")

clin = clin[[PAM50_COL, TIME_COL, EVENT_COL]].copy()
clin["PAM50_display"] = clin[PAM50_COL].map(TCGA_PAM50_MAP)
clin[TIME_COL]  = pd.to_numeric(clin[TIME_COL],  errors="coerce")
clin[EVENT_COL] = pd.to_numeric(clin[EVENT_COL], errors="coerce")
clin = clin.dropna(subset=[PAM50_COL, TIME_COL, EVENT_COL])
clin = clin[clin[TIME_COL] > 0]
clin["OS_months"] = clin[TIME_COL] / 30.44   # match Phase H scale

log(f"Patients with survival + PAM50: {len(clin)}")
log("PAM50 distribution:")
for k, v in clin["PAM50_display"].value_counts().items():
    log(f"  {k:<18} n={v}")

# 2) Load TCGA RNA matrix (same as Phase H)
log(f"\nLoading TCGA RNA-seq (this may take a minute): {TCGA_EXPR}")
df_rna = pd.read_csv(str(TCGA_EXPR), sep="\t", index_col=0)
log(f"RNA matrix: {df_rna.shape[0]:,} genes × {df_rna.shape[1]:,} samples")

# 3) Load niche signatures (same as Phase H)
log(f"Loading niche signatures: {SIGNATURES}")
df_sig = pd.read_csv(str(SIGNATURES))
niche_sig_cols = [c for c in df_sig.columns if c.endswith("_n")]
log(f"Signature columns found: {len(niche_sig_cols)} ({niche_sig_cols[:8]} ...)")

# 4) Per-niche analysis
master_results = []

for niche_id in TARGET_NICHES:
    sig_col = f"{niche_id}_n"
    if sig_col not in df_sig.columns:
        log(f"\n[SKIP] Niche {niche_id}: column '{sig_col}' not in signatures file.")
        continue

    target_genes    = df_sig[sig_col].head(SIGNATURE_SIZE).dropna().tolist()
    available_genes = [g for g in target_genes if g in df_rna.index]

    log(f"\n── Niche {niche_id} ──")
    log(f"  Signature genes available in TCGA: {len(available_genes)}/{len(target_genes)}")

    if len(available_genes) < 10:
        log(f"  [SKIP] Too few overlapping genes (<10).")
        continue

    # Signature score = mean expression of top-50 genes (Phase H method)
    scores = df_rna.loc[available_genes].mean(axis=0)
    scores.name = "signature_score"
    score_df = scores.to_frame()
    score_df.index.name = "sample"

    merged = score_df.join(clin, how="inner").dropna(
        subset=["signature_score", "PAM50_display", "OS_months", EVENT_COL]
    )
    log(f"  Merged cohort size: {len(merged)} patients")

    pam50_subtypes_present = sorted(merged["PAM50_display"].dropna().unique())
    log(f"  PAM50 subtypes present: {pam50_subtypes_present}")

    # ── Multi-panel figure ────────────────────────────────────────────────────
    n_subs = len(pam50_subtypes_present)
    fig, axes = plt.subplots(1, n_subs, figsize=(5 * n_subs, 6), sharey=True)
    if n_subs == 1:
        axes = [axes]

    for ax, subtype in zip(axes, pam50_subtypes_present):
        sub = merged[merged["PAM50_display"] == subtype].copy()
        n_total = len(sub)

        if n_total < 15:
            ax.text(0.5, 0.5,
                    f"{subtype}\nn={n_total}\n(too few)",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(subtype, fontsize=9)
            master_results.append({
                "niche": niche_id, "subtype": subtype,
                "n_total": n_total, "n_high": None, "n_low": None,
                "median_score": None, "p_value": None,
                "direction": "skipped"
            })
            continue

        # Within-subtype median split
        within_median = sub["signature_score"].median()
        sub["group"]  = np.where(sub["signature_score"] >= within_median,
                                  "High", "Low")
        high_grp = sub[sub["group"] == "High"]
        low_grp  = sub[sub["group"] == "Low"]

        kmf = KaplanMeierFitter()
        if len(high_grp) >= 5:
            kmf.fit(high_grp["OS_months"], high_grp[EVENT_COL],
                    label=f"High burden (n={len(high_grp)})")
            kmf.plot_survival_function(ax=ax, color="#d62728",
                                        linewidth=2.2, ci_show=True)
        if len(low_grp) >= 5:
            kmf.fit(low_grp["OS_months"], low_grp[EVENT_COL],
                    label=f"Low burden (n={len(low_grp)})")
            kmf.plot_survival_function(ax=ax, color="#1f77b4",
                                        linewidth=2.2, ci_show=True)

        p_val = None
        direction = "n/a"
        if len(high_grp) >= 5 and len(low_grp) >= 5:
            lr = logrank_test(high_grp["OS_months"], low_grp["OS_months"],
                              event_observed_A=high_grp[EVENT_COL],
                              event_observed_B=low_grp[EVENT_COL])
            p_val = lr.p_value

            # Direction: compare median survival or final survival prob
            med_high = high_grp["OS_months"].median()
            med_low  = low_grp["OS_months"].median()
            direction = "high_worse" if med_high < med_low else "high_better"

            p_str = "p < 0.0001" if p_val < 0.0001 else f"p = {p_val:.3f}"
            sig   = " *" if p_val < 0.05 else ""
            ax.set_title(f"{subtype}{sig}\n{p_str}",
                         fontsize=9, fontweight="bold")
        else:
            ax.set_title(subtype, fontsize=9)

        ax.set_xlabel("OS (months)", fontsize=9)
        ax.set_xlim(0, 240)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, loc="lower left")

        master_results.append({
            "niche": niche_id, "subtype": subtype,
            "n_total": n_total,
            "n_high": len(high_grp), "n_low": len(low_grp),
            "median_score": float(within_median),
            "p_value": float(p_val) if p_val is not None else None,
            "direction": direction
        })

    axes[0].set_ylabel("Overall Survival Probability", fontsize=10)
    fig.suptitle(
        f"Niche {niche_id} Burden × PAM50 Subtype — Overall Survival\n"
        f"TCGA BRCA | Within-subtype median split | "
        f"Signature: top-{SIGNATURE_SIZE} genes from phase_g_outputs",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    out_path = OUT_DIR / f"survival_niche_{niche_id}_by_pam50.pdf"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    log(f"  Saved → {out_path.name}")

# ── Master results CSV (for manuscript supplementary table) ──────────────────
results_df = pd.DataFrame(master_results)
results_df.to_csv(OUT_DIR / "pam50_survival_results.csv", index=False)
log(f"\nMaster results CSV saved → pam50_survival_results.csv")
log("\nSummary of significant findings (p<0.05):")
sig = results_df.dropna(subset=["p_value"])
sig = sig[sig["p_value"] < 0.05]
if len(sig) > 0:
    log(sig[["niche", "subtype", "n_total", "p_value", "direction"]]
        .sort_values(["niche", "p_value"]).to_string(index=False))
else:
    log("  No subtype-stratified findings reached p<0.05.")
    log("  (Note: stratification reduces power per subgroup — this can")
    log("   confirm that the original niche signal is subtype-agnostic.)")

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
section("SUMMARY")
log(f"Output directory: {OUT_DIR}")
log("\nFiles generated:")
for f in sorted(OUT_DIR.iterdir()):
    log(f"  {f.name}")

report_path = OUT_DIR / "pam50_summary_report.txt"
with open(report_path, "w") as fh:
    fh.write("\n".join(REPORT))
log(f"\nReport saved → {report_path.name}")
log("\n[STEP 12 COMPLETE]")
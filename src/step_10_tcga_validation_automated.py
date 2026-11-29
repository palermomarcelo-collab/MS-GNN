"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# ==========================================
# 1. Configuration & Paths
# ==========================================
BASE_DIR = "/Volumes/PostDoc"
OUTPUT_DIR = os.path.join(BASE_DIR, "phase_h_tcga_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIGNATURE_SIZE = 50

# File Paths
SIGNATURES_PATH = os.path.join(BASE_DIR, "phase_g_outputs", "niche_gene_signatures.csv")
TCGA_RNA_PATH = os.path.join(BASE_DIR, "tcga_data", "TCGA.BRCA.sampleMap-HiSeqV2")
TCGA_CLINICAL_PATH = os.path.join(BASE_DIR, "tcga_data", "TCGA.BRCA.sampleMap-BRCA_clinicalMatrix")


def load_and_prep_clinical_data():
    print("Loading clinical outcomes...")
    df_clin = pd.read_csv(TCGA_CLINICAL_PATH, sep='\t', index_col=0)

    # Dynamic survival data extractor
    event_col = next(
        (col for col in df_clin.columns if 'vital_status' in col.lower() or col in ['_OS_IND', 'OS_event_nature2012']),
        None)
    if event_col:
        if df_clin[event_col].dtype == object:
            df_clin['OS'] = df_clin[event_col].astype(str).str.lower().apply(
                lambda x: 1 if x in ['dead', 'deceased', '1'] else 0)
        else:
            df_clin['OS'] = df_clin[event_col]

    time_col_os = next((col for col in df_clin.columns if col in ['_OS', 'OS_Time_nature2012']), None)
    time_death = next((col for col in df_clin.columns if 'days_to_death' in col.lower()), None)
    time_follow = next((col for col in df_clin.columns if 'days_to_last_followup' in col.lower()), None)

    if time_col_os:
        df_clin['OS.time'] = df_clin[time_col_os]
    elif time_death and time_follow:
        df_clin['OS.time'] = df_clin[time_death].fillna(df_clin[time_follow])

    if 'OS.time' not in df_clin.columns or 'OS' not in df_clin.columns:
        raise KeyError("Could not dynamically identify survival columns.")

    df_clin = df_clin[['OS.time', 'OS']].dropna()
    df_clin['OS.time'] = pd.to_numeric(df_clin['OS.time'], errors='coerce')
    df_clin = df_clin.dropna(subset=['OS.time'])
    df_clin['OS_months'] = df_clin['OS.time'] / 30.44
    return df_clin


def main():
    print(f"{'=' * 60}\n[Automated Phase H] High-Throughput Survival Scanner\n{'=' * 60}")

    # 1. Load Heavy Data Once
    df_clin = load_and_prep_clinical_data()
    print("Loading massive TCGA RNA-seq matrix (this may take a minute)...")
    df_rna = pd.read_csv(TCGA_RNA_PATH, sep='\t', index_col=0)

    # 2. Load Signatures
    df_sig = pd.read_csv(SIGNATURES_PATH)
    niche_cols = [col for col in df_sig.columns if col.endswith('_n')]
    niche_numbers = [col.split('_')[0] for col in niche_cols]

    print(f"\nFound {len(niche_numbers)} Niches to test. Beginning batch processing...\n")

    significant_niches = []

    # 3. Iterate through all niches
    for niche in niche_numbers:
        target_genes = df_sig[f"{niche}_n"].head(SIGNATURE_SIZE).tolist()
        available_genes = [g for g in target_genes if g in df_rna.index]

        if len(available_genes) < 10:
            print(f"Skipping Niche {niche}: Not enough matching genes in TCGA.")
            continue

        # Score patients
        df_rna_filtered = df_rna.loc[available_genes]
        patient_scores = df_rna_filtered.mean(axis=0)
        df_scores = pd.DataFrame({'signature_score': patient_scores})
        df_scores.index.name = 'sample'

        median_score = df_scores['signature_score'].median()
        df_scores['group'] = np.where(df_scores['signature_score'] >= median_score, 'High Expression', 'Low Expression')

        # Merge and calculate
        df_merged = df_scores.join(df_clin, how='inner').dropna()

        high_mask = df_merged['group'] == 'High Expression'
        low_mask = df_merged['group'] == 'Low Expression'

        T_high, E_high = df_merged.loc[high_mask, 'OS_months'], df_merged.loc[high_mask, 'OS']
        T_low, E_low = df_merged.loc[low_mask, 'OS_months'], df_merged.loc[low_mask, 'OS']

        # Skip if a group is too small
        if len(T_high) < 10 or len(T_low) < 10:
            continue

        results = logrank_test(T_high, T_low, event_observed_A=E_high, event_observed_B=E_low)
        p_value = results.p_value

        # 4. Generate Plot ONLY if Significant
        if p_value < 0.05:
            print(f"[*] Niche {niche} is SIGNIFICANT (p = {p_value:.4f}). Generating plot...")
            significant_niches.append((niche, p_value))

            # ──────────────────────────────────────────────────────────────
            # PLOT — sized and fonted for journal-quality composite figure
            # ──────────────────────────────────────────────────────────────
            # Use a square-ish figsize: when composed into a 2×2 grid, this
            # keeps each panel close to print column width.
            plt.figure(figsize=(8, 7))
            sns.set_style("whitegrid")

            kmf_high = KaplanMeierFitter()
            kmf_low = KaplanMeierFitter()

            kmf_high.fit(T_high, event_observed=E_high, label='High Niche Signature')
            ax = kmf_high.plot_survival_function(color='#d62728', linewidth=2.5, ci_show=True)

            kmf_low.fit(T_low, event_observed=E_low, label='Low Niche Signature')
            kmf_low.plot_survival_function(ax=ax, color='#1f77b4', linewidth=2.5, ci_show=True)

            # SHORT TITLE — was a long 2-line title; let the caption do the
            # explanatory work, panel just identifies the niche.
            plt.title(f'Niche {niche}', fontsize=20, fontweight='bold', pad=10)

            # Larger axis labels (was 12pt → 16pt)
            plt.xlabel('Overall Survival (Months)', fontsize=16)
            plt.ylabel('Probability of Survival', fontsize=16)

            # Larger tick labels (default was ~10pt → explicit 14pt)
            ax.tick_params(axis='both', labelsize=14)

            # Larger legend (was default ~10pt → explicit 14pt)
            ax.legend(fontsize=14, loc='upper right', frameon=True)

            sig_text = "p < 0.0001" if p_value < 0.0001 else f"p = {p_value:.4f}"
            plt.text(0.05, 0.1, f"Log-Rank {sig_text}", transform=ax.transAxes,
                     fontsize=15, fontweight='bold',
                     bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray',
                               boxstyle='round,pad=0.4'))

            plt.ylim(0, 1.05)
            plt.tight_layout()

            plot_path = os.path.join(OUTPUT_DIR, f"niche_{niche}_tcga_survival_curve.pdf")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close('all')  # Clear memory for the next loop
        else:
            print(f"    Niche {niche} not significant (p = {p_value:.4f}).")

    # 5. Final Summary
    print(f"\n{'=' * 60}\nSCAN COMPLETE\n{'=' * 60}")
    if significant_niches:
        # Sort by lowest p-value
        significant_niches.sort(key=lambda x: x[1])
        print(f"Discovered {len(significant_niches)} clinically significant Niches:")
        for niche, p_val in significant_niches:
            print(f" -> Niche {niche}: p = {p_val:.4e}")
        print(f"\nAll significant PDF plots have been saved to: {OUTPUT_DIR}")
    else:
        print("No niches reached statistical significance (p < 0.05).")


if __name__ == "__main__":
    main()
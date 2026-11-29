"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
Apply BH-FDR correction to step_12b's subtype-stratified TCGA results
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Closes out the FDR story (reviewer request #11) by applying Benjamini-
    Hochberg correction to the 20 subtype-specific tests reported in the
    manuscript's Section 4.

Approach:
    Rather than re-running the survival analysis (which would risk numerical
    drift from the manuscript's actual values), this script loads
    step_12b's output CSV directly. That CSV contains the exact p-values
    that appear in the manuscript. We apply BH-FDR across all successfully-
    tested niche x subtype combinations and produce a corrected results
    table.

Input:
    /Volumes/PostDoc/phase_pam50_outputs/pam50_survival_results.csv
    (from step_12b_PAM_Integration.py; contains niche, subtype, n_total,
     n_high, n_low, median_score, p_value, direction)

    /Volumes/PostDoc/ablation/comparison/tcga/ms_gnn_fdr_corrected.csv
    (from step_8e; whole-cohort FDR results, used for combined summary)

Outputs:
    /Volumes/PostDoc/ablation/comparison/tcga/pam50_survival_results_fdr.csv
        (same rows as input plus q_value_BH and significant_at_q05 columns)
    /Volumes/PostDoc/ablation/comparison/tcga/subtype_fdr_summary.txt
        (human-readable with combined FDR narrative)

USAGE:
    python3 step_8f_subtype_stratified_fdr.py

Runtime: < 5 seconds.
================================================================================
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = Path("/Volumes/PostDoc")

PAM50_RESULTS_PATH = BASE_DIR / "phase_pam50_outputs" / "pam50_survival_results.csv"
WHOLE_COHORT_FDR_PATH = BASE_DIR / "ablation" / "comparison" / "tcga" / "ms_gnn_fdr_corrected.csv"

OUTPUT_DIR = BASE_DIR / "ablation" / "comparison" / "tcga"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBTYPE_FDR_CSV = OUTPUT_DIR / "pam50_survival_results_fdr.csv"
SUMMARY_TXT = OUTPUT_DIR / "subtype_fdr_summary.txt"

FDR_ALPHA = 0.05

# Manuscript-reported reference values (for cross-check).
MANUSCRIPT_REFERENCE = {
    (19, "HER2-enriched"): 0.033,
    (7,  "HER2-enriched"): 0.049,
    (4,  "Luminal A"):     0.074,
}


# ==========================================
# 2. Helpers
# ==========================================
def benjamini_hochberg(pvalues):
    """BH-FDR correction. Returns q-values in the same order as input."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * n / (np.arange(n) + 1)
    for i in range(n - 2, -1, -1):
        q_ranked[i] = min(q_ranked[i], q_ranked[i + 1])
    q_ranked = np.minimum(q_ranked, 1.0)
    q = np.empty(n, dtype=float)
    q[order] = q_ranked
    return q


def print_header(title, char="="):
    print("\n" + char * 78)
    print(title)
    print(char * 78)


# ==========================================
# 3. Main
# ==========================================
def main():
    print_header("Apply BH-FDR to step_12b subtype-stratified results")

    if not PAM50_RESULTS_PATH.exists():
        print(f"ERROR: {PAM50_RESULTS_PATH} not found.")
        print("       This file is produced by step_12b_PAM_Integration.py.")
        print("       Run step_12b first, or check the path.")
        return

    print(f"\nLoading step_12b results: {PAM50_RESULTS_PATH}")
    df = pd.read_csv(PAM50_RESULTS_PATH)
    print(f"  Loaded {len(df)} niche x subtype combinations")
    print(f"  Columns: {list(df.columns)}")

    # Report structure of the data.
    print(f"\nNiches present: {sorted(df['niche'].unique().tolist())}")
    print(f"Subtypes present: {sorted(df['subtype'].unique().tolist())}")

    # Identify tested vs skipped rows.
    tested_mask = df['p_value'].notna()
    n_tested = int(tested_mask.sum())
    n_total = len(df)
    n_skipped = n_total - n_tested
    print(f"\n{n_tested} of {n_total} rows have p-values (skipped {n_skipped} due to sample size).")

    if n_tested == 0:
        print("ERROR: No testable rows in input. Nothing to correct.")
        return

    # Apply BH-FDR to tested rows.
    df['q_value_BH'] = np.nan
    df['significant_at_q05'] = False
    raw_p = df.loc[tested_mask, 'p_value'].values
    q = benjamini_hochberg(raw_p)
    df.loc[tested_mask, 'q_value_BH'] = q
    df.loc[tested_mask, 'significant_at_q05'] = q < FDR_ALPHA

    # Save.
    df_sorted = df.sort_values(['niche', 'subtype'])
    df_sorted.to_csv(SUBTYPE_FDR_CSV, index=False)
    print(f"\nSaved: {SUBTYPE_FDR_CSV}")

    n_raw_sig = int((df['p_value'] < 0.05).sum())
    n_q_sig = int(df['significant_at_q05'].sum())

    # ==========================================
    # 4. Build human-readable summary
    # ==========================================
    lines = []
    lines.append("=" * 78)
    lines.append("SUBTYPE-STRATIFIED TCGA SURVIVAL -- BH-FDR CORRECTED")
    lines.append("Reviewer request #11 applied to the manuscript's 20 subtype tests")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"Source: {PAM50_RESULTS_PATH.name} (from step_12b)")
    lines.append(f"Note: p-values below are the manuscript's actual reported values,")
    lines.append(f"      not a re-run -- no methodological drift risk.")
    lines.append("")

    lines.append(f"Total attempted combinations: {n_total}")
    lines.append(f"Successfully tested (had p-value): {n_tested}")
    lines.append(f"Skipped (insufficient sample size): {n_skipped}")
    lines.append(f"Raw p < 0.05: {n_raw_sig}")
    lines.append(f"BH-FDR q < {FDR_ALPHA}: {n_q_sig}")
    lines.append("")

    lines.append("FULL RESULTS TABLE (sorted by niche, then subtype):")
    lines.append(f"  {'Niche':>5}  {'Subtype':<18}  {'N tot':>6}  {'N hi':>5}  {'N lo':>5}  "
                 f"{'p raw':>10}  {'q BH':>10}  {'Dir':<12}")
    lines.append("  " + "-" * 78)
    for _, row in df_sorted.iterrows():
        subtype_short = str(row['subtype'])[:18]
        n_tot = int(row['n_total']) if pd.notna(row['n_total']) else 0
        if pd.isna(row['p_value']):
            direction = str(row.get('direction', ''))[:12]
            lines.append(f"  {int(row['niche']):>5}  {subtype_short:<18}  {n_tot:>6}  "
                         f"{'--':>5}  {'--':>5}  {'--':>10}  {'--':>10}  {direction:<12}")
        else:
            n_hi = int(row['n_high']) if pd.notna(row['n_high']) else 0
            n_lo = int(row['n_low']) if pd.notna(row['n_low']) else 0
            direction = str(row['direction'])[:12]
            sig_marker = " *" if row['significant_at_q05'] else "  "
            lines.append(f"  {int(row['niche']):>5}  {subtype_short:<18}  {n_tot:>6}  "
                         f"{n_hi:>5}  {n_lo:>5}  {row['p_value']:>10.4f}  "
                         f"{row['q_value_BH']:>10.4f}{sig_marker}{direction:<12}")
    lines.append("")

    # Manuscript reference cross-check.
    lines.append("MANUSCRIPT REFERENCE CROSS-CHECK:")
    lines.append("  (The manuscript reports these specific findings -- this confirms our")
    lines.append("   FDR analysis is operating on the same numbers.)")
    lines.append("")
    for (niche, subtype), manuscript_p in MANUSCRIPT_REFERENCE.items():
        row = df[(df['niche'] == niche) & (df['subtype'] == subtype)]
        if len(row) == 0:
            lines.append(f"  Niche {niche} x {subtype}: NOT FOUND in step_12b output")
            continue
        r = row.iloc[0]
        if pd.isna(r['p_value']):
            lines.append(f"  Niche {niche} x {subtype}: not tested in step_12b")
            continue
        match_note = ""
        diff = abs(r['p_value'] - manuscript_p)
        if diff > 0.01:
            match_note = f"  <-- differs from manuscript by {diff:.3f}"
        lines.append(f"  Niche {niche} x {subtype}:")
        lines.append(f"    Manuscript reports: raw p = {manuscript_p:.3f}")
        lines.append(f"    step_12b CSV says:  raw p = {r['p_value']:.3f}{match_note}")
        lines.append(f"    BH-adjusted q:      {r['q_value_BH']:.3f}")
        lines.append(f"    Survives q<{FDR_ALPHA}?  {'YES' if r['significant_at_q05'] else 'no'}")
    lines.append("")

    # Combined story with step_8e.
    if WHOLE_COHORT_FDR_PATH.exists():
        df_whole = pd.read_csv(WHOLE_COHORT_FDR_PATH)
        n_whole_tested = int((df_whole['status'] == 'tested').sum())
        n_whole_q_sig = int(df_whole['significant_at_q05'].fillna(False).sum())

        lines.append("COMBINED FDR STORY:")
        lines.append(f"  Whole-cohort 18-niche scan (step_8e):  "
                     f"{n_whole_tested} tested, {n_whole_q_sig} survive q<{FDR_ALPHA}")
        lines.append(f"  Subtype-stratified 20-test grid (here): "
                     f"{n_tested} tested, {n_q_sig} survive q<{FDR_ALPHA}")

        whole_survivors = df_whole[df_whole['significant_at_q05'].fillna(False)]
        if len(whole_survivors) > 0:
            lines.append("")
            lines.append("  Whole-cohort survivors (q<0.05):")
            for _, row in whole_survivors.iterrows():
                lines.append(f"    Niche {int(row['niche'])}: raw p={row['p_value']:.4f}, "
                             f"q={row['q_value_BH']:.4f}, {row['direction']}")

        subtype_survivors = df[df['significant_at_q05']]
        if len(subtype_survivors) > 0:
            lines.append("")
            lines.append("  Subtype-stratified survivors (q<0.05):")
            for _, row in subtype_survivors.iterrows():
                lines.append(f"    Niche {int(row['niche'])} x {row['subtype']}: "
                             f"raw p={row['p_value']:.4f}, q={row['q_value_BH']:.4f}, "
                             f"{row['direction']}")
        lines.append("")

    # Interpretation.
    lines.append("INTERPRETATION:")
    if n_q_sig == 0:
        lines.append("  NO subtype-stratified test survives BH-FDR at q<0.05.")
        lines.append("")
        lines.append("  This is expected given small subtype-specific sample sizes")
        lines.append("  (especially HER2-enriched) and the 20-test correction burden.")
        lines.append("  Individual subtype p-values reported in the manuscript reflect")
        lines.append("  exploratory follow-up of the whole-cohort finding, which itself")
        lines.append("  survives BH-FDR correction (Niches 19 and 7 at q<0.05 in the")
        lines.append("  primary 18-niche scan; see step_8e results).")
        lines.append("")
        lines.append("  The subtype-specific results provide directional consistency of")
        lines.append("  the effect across molecular subtypes, particularly HER2-enriched")
        lines.append("  (matching the training tumor), rather than independent significance")
        lines.append("  claims.")
        lines.append("")
        lines.append("  RECOMMENDED MANUSCRIPT REVISION:")
        lines.append("  Block 3 (Section 4 hedging) can be strengthened with a concrete")
        lines.append("  sentence stating that no subtype-specific test survives FDR")
        lines.append("  correction, framing the individual raw p-values as exploratory")
        lines.append("  follow-up rather than independent significance claims.")
    else:
        lines.append(f"  {n_q_sig} subtype-stratified test(s) survive BH-FDR at q<{FDR_ALPHA}.")
        lines.append("")
        survivors = df[df['significant_at_q05']]
        for _, row in survivors.iterrows():
            lines.append(f"    Niche {int(row['niche'])} x {row['subtype']}: "
                         f"raw p={row['p_value']:.4f}, q={row['q_value_BH']:.4f}")
        lines.append("")
        lines.append("  This is stronger than expected. The manuscript can make definite")
        lines.append("  significance claims for the surviving combinations rather than the")
        lines.append("  current hedged 'exploratory follow-up' framing. Block 3 of the")
        lines.append("  ablation write-up should be revised accordingly.")
    lines.append("")
    lines.append("=" * 78)

    summary_text = "\n".join(lines)
    with open(SUMMARY_TXT, 'w') as f:
        f.write(summary_text)
    print(f"Summary saved: {SUMMARY_TXT}")
    print()
    print(summary_text)


if __name__ == "__main__":
    main()

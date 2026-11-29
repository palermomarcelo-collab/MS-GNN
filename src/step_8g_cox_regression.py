"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
Cox proportional hazards regression for MS-GNN prognostic niches
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Addresses reviewer request #12 (Cox regression alongside Kaplan-Meier)
    by computing hazard ratios (HR) with 95% confidence intervals for each
    of the four prognostic niches (4, 6, 7, 19), both univariately and
    adjusted for age at diagnosis, pathologic stage, and PAM50 molecular
    subtype.

Methodology:
    For each of the four prognostic niches:
      1. Compute per-TCGA-sample signature score = mean expression of the
         top-50 marker genes (identical to the log-rank analysis).
      2. Fit a UNIVARIATE Cox model:
            hazard = exp(beta * score)
         report HR, 95% CI, and p-value.
      3. Also fit a MEDIAN-SPLIT UNIVARIATE Cox model (categorical
         high vs low burden) for consistency with the KM curves.
      4. Fit a MULTIVARIATE Cox model adjusted for:
            + age (continuous, years)
            + pathologic stage (I / II / III / IV)
            + PAM50 subtype (5 levels)
         report adjusted HR, 95% CI, p-value for the signature term.
      5. Test the proportional hazards assumption using Schoenfeld residuals;
         report a warning if violated at p<0.05.

Signature score convention:
    Continuous scores are z-standardized (mean 0, SD 1) so the reported HR
    is per one-standard-deviation increase in signature burden. This makes
    HRs comparable across niches whose signatures have different natural
    scales.

Design decisions (all explicit, so any assumption can be revisited):
    - Only the four pre-specified prognostic niches are tested (not all 18),
      matching the manuscript's declared prognostic focus.
    - Pathologic stage is collapsed to 4 clinical groups: I, II, III, IV
      (dropping sub-letters like IIA/IIB) — standard TCGA-BRCA practice
      gives adequate patients per group.
    - Rows with missing age, stage, or subtype are excluded from the adjusted
      model but retained for univariate. Both N values are reported.
    - Signature score computed via mean of top-50 signature genes matching
      the log-rank methodology (step_10 / step_12b).

Inputs:
    /Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv        (wide fmt)
    /Volumes/PostDoc/tcga_data/TCGA.BRCA.sampleMap-HiSeqV2
    /Volumes/PostDoc/tcga_data/TCGA.BRCA.sampleMap-BRCA_clinicalMatrix

Outputs:
    /Volumes/PostDoc/ablation/comparison/cox/cox_results.csv
        (one row per niche x model — univariate, median-split, adjusted)
    /Volumes/PostDoc/ablation/comparison/cox/cox_summary.txt
        (human-readable with HR/CI/p side-by-side, PH assumption test)

USAGE:
    python3 step_8g_cox_regression.py

Runtime: ~5-10 minutes (dominated by TCGA matrix loading).
================================================================================
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = Path("/Volumes/PostDoc")

MS_GNN_SIGNATURES_PATH = BASE_DIR / "phase_g_outputs" / "niche_gene_signatures.csv"
TCGA_RNA_PATH = BASE_DIR / "tcga_data" / "TCGA.BRCA.sampleMap-HiSeqV2"
TCGA_CLINICAL_PATH = BASE_DIR / "tcga_data" / "TCGA.BRCA.sampleMap-BRCA_clinicalMatrix"

OUTPUT_DIR = BASE_DIR / "ablation" / "comparison" / "cox"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COX_RESULTS_CSV = OUTPUT_DIR / "cox_results.csv"
SUMMARY_TXT = OUTPUT_DIR / "cox_summary.txt"

# Analysis parameters (matching step_10 / step_12b for consistency).
SIGNATURE_SIZE = 50
MIN_MATCHING_GENES = 10
PROGNOSTIC_NICHES = [4, 6, 7, 19]

# TCGA-BRCA clinical columns (verified to have good coverage per user
# diagnostic: age 1242/1247, stage 1236/1247).
AGE_COL = "age_at_initial_pathologic_diagnosis"
STAGE_COL = "pathologic_stage"


# ==========================================
# 2. Helpers
# ==========================================
def print_header(title, char="="):
    print("\n" + char * 78)
    print(title)
    print(char * 78)


def collapse_stage(stage_str):
    """Collapse pathologic_stage to I/II/III/IV. Returns None for missing or
    unknown values so those rows can be excluded from the adjusted model."""
    if pd.isna(stage_str):
        return None
    s = str(stage_str).strip()
    if "not available" in s.lower() or s == "" or s == "Stage X":
        return None
    # Extract Roman numeral prefix (Stage I, IA, IB -> "I"; IIA/IIB -> "II"; etc.)
    if "Stage IV" in s:
        return "IV"
    if "Stage III" in s:
        return "III"
    if "Stage II" in s:
        return "II"
    if "Stage I" in s:
        return "I"
    return None  # Anything else we can't parse cleanly


def load_clinical_data():
    """Load and prepare clinical outcomes + covariates."""
    print("Loading clinical data + covariates...")
    df_clin = pd.read_csv(TCGA_CLINICAL_PATH, sep='\t', index_col=0, low_memory=False)

    # Survival columns (same detection as step_10 / step_8e).
    event_col = next(
        (c for c in df_clin.columns
         if 'vital_status' in c.lower() or c in ['_OS_IND', 'OS_event_nature2012']),
        None,
    )
    if event_col:
        if df_clin[event_col].dtype == object:
            df_clin['OS'] = df_clin[event_col].astype(str).str.lower().apply(
                lambda x: 1 if x in ['dead', 'deceased', '1'] else 0
            )
        else:
            df_clin['OS'] = df_clin[event_col]

    time_col_os = next(
        (c for c in df_clin.columns if c in ['_OS', 'OS_Time_nature2012']),
        None,
    )
    time_death = next((c for c in df_clin.columns if 'days_to_death' in c.lower()), None)
    time_follow = next((c for c in df_clin.columns if 'days_to_last_followup' in c.lower()), None)

    if time_col_os:
        df_clin['OS.time'] = df_clin[time_col_os]
    elif time_death and time_follow:
        df_clin['OS.time'] = df_clin[time_death].fillna(df_clin[time_follow])

    df_clin['OS.time'] = pd.to_numeric(df_clin['OS.time'], errors='coerce')
    df_clin['OS_months'] = df_clin['OS.time'] / 30.44

    # PAM50 subtype (using same detection as step_8f).
    pam50_col = None
    for c in ['PAM50Call_RNAseq', 'PAM50_mRNA', 'PAM50_mRNA_nature2012']:
        if c in df_clin.columns:
            pam50_col = c
            break
    if pam50_col is None:
        raise KeyError("Could not find PAM50 column.")
    print(f"  Using PAM50 column: {pam50_col}")

    # Normalize PAM50 to canonical short form for Cox (Cox handles categorical
    # via one-hot encoding; short forms are cleaner in output tables).
    pam50_map = {
        "LumA": "LumA", "Luminal A": "LumA",
        "LumB": "LumB", "Luminal B": "LumB",
        "Basal": "Basal", "Basal-like": "Basal",
        "Her2": "Her2", "HER2-enriched": "Her2",
        "Normal": "Normal", "Normal-like": "Normal",
    }
    df_clin['PAM50'] = df_clin[pam50_col].map(pam50_map)

    # Age and stage.
    df_clin['age'] = pd.to_numeric(df_clin[AGE_COL], errors='coerce')
    df_clin['stage'] = df_clin[STAGE_COL].apply(collapse_stage)

    # Report coverage.
    print(f"  Survival (OS.time + OS): {df_clin[['OS.time', 'OS']].dropna().shape[0]}")
    print(f"  Age: {df_clin['age'].notna().sum()}")
    print(f"  Stage (collapsed to I/II/III/IV): {df_clin['stage'].notna().sum()}")
    print(f"  PAM50 subtype: {df_clin['PAM50'].notna().sum()}")

    stage_counts = df_clin['stage'].value_counts().sort_index()
    print(f"  Stage distribution: {stage_counts.to_dict()}")

    return df_clin


def load_expression():
    print("Loading TCGA expression matrix...")
    df_rna = pd.read_csv(TCGA_RNA_PATH, sep='\t', index_col=0)
    print(f"  Shape: {df_rna.shape[0]} genes x {df_rna.shape[1]} samples")
    return df_rna


def build_analysis_frame(niche_id, sig_genes, df_rna, df_clin):
    """Score TCGA samples for one niche, join with clinical, return a
    single DataFrame ready for Cox modeling."""
    available_genes = [g for g in sig_genes if g in df_rna.index]
    n_matched = len(available_genes)
    if n_matched < MIN_MATCHING_GENES:
        return None, n_matched

    # Mean expression = burden score.
    raw_scores = df_rna.loc[available_genes].mean(axis=0)
    # Z-standardize so HR is per 1-SD increase (interpretable across niches).
    z_scores = (raw_scores - raw_scores.mean()) / raw_scores.std(ddof=0)

    df = pd.DataFrame({
        'signature_score': z_scores,
    })
    df.index.name = 'sample'

    # Median split for categorical burden.
    med = raw_scores.median()
    df['burden_high'] = (raw_scores >= med).astype(int)

    # Join clinical.
    df = df.join(df_clin[['OS_months', 'OS', 'age', 'stage', 'PAM50']], how='inner')
    return df, n_matched


def fit_cox_model(df_analysis, formula_covariates, label):
    """Fit a Cox PH model with the given covariates, return HR/CI/p for
    each term plus overall statistics."""
    cols_needed = ['OS_months', 'OS'] + formula_covariates
    df_fit = df_analysis[cols_needed].dropna()
    n = len(df_fit)
    events = int(df_fit['OS'].sum())

    # For a single continuous predictor Cox needs at least ~10 events.
    if events < 10 or n < 20:
        return {
            'label': label,
            'n_samples': n,
            'n_events': events,
            'status': 'skip: too few samples/events',
        }

    try:
        # Prepare dataframe: dummies for categorical stage/PAM50.
        df_encoded = pd.get_dummies(
            df_fit, columns=[c for c in ['stage', 'PAM50'] if c in df_fit.columns],
            drop_first=True,  # Reference level = smallest alphabetically
        )
        # Ensure all columns are numeric (no object dtype).
        for c in df_encoded.columns:
            if df_encoded[c].dtype == bool:
                df_encoded[c] = df_encoded[c].astype(int)

        cph = CoxPHFitter()
        cph.fit(df_encoded, duration_col='OS_months', event_col='OS')
    except Exception as e:
        return {
            'label': label,
            'n_samples': n,
            'n_events': events,
            'status': f'error: {type(e).__name__}: {e}',
        }

    # Extract per-term results.
    summary = cph.summary
    result = {
        'label': label,
        'n_samples': n,
        'n_events': events,
        'status': 'fitted',
        'log_likelihood_ratio_p': float(cph.log_likelihood_ratio_test().p_value),
    }
    # Extract signature term (either 'signature_score' or 'burden_high')
    for sig_term in ['signature_score', 'burden_high']:
        if sig_term in summary.index:
            row = summary.loc[sig_term]
            result[f'{sig_term}_HR'] = float(row['exp(coef)'])
            result[f'{sig_term}_HR_lower95'] = float(row['exp(coef) lower 95%'])
            result[f'{sig_term}_HR_upper95'] = float(row['exp(coef) upper 95%'])
            result[f'{sig_term}_p'] = float(row['p'])

    # Proportional hazards assumption test (only for continuous signature).
    if 'signature_score' in summary.index:
        try:
            ph_test = proportional_hazard_test(cph, df_encoded, time_transform='rank')
            ph_summary = ph_test.summary
            if 'signature_score' in ph_summary.index:
                result['ph_test_p_signature'] = float(ph_summary.loc['signature_score', 'p'])
                result['ph_assumption_violated'] = bool(result['ph_test_p_signature'] < 0.05)
        except Exception:
            result['ph_test_p_signature'] = None
            result['ph_assumption_violated'] = None

    return result


# ==========================================
# 3. Main
# ==========================================
def main():
    print_header("Cox regression for MS-GNN prognostic niches")

    # Load everything.
    df_clin = load_clinical_data()
    df_rna = load_expression()
    print(f"\nLoading MS-GNN signatures: {MS_GNN_SIGNATURES_PATH}")
    df_sig = pd.read_csv(MS_GNN_SIGNATURES_PATH)

    # For each prognostic niche, fit 3 models (univariate continuous,
    # median-split univariate, adjusted).
    all_results = []
    for niche_id in PROGNOSTIC_NICHES:
        print_header(f"Niche {niche_id}", char="-")

        col = f"{niche_id}_n"
        if col not in df_sig.columns:
            print(f"  WARNING: signature column {col} not found. Skipping.")
            continue

        sig_genes = df_sig[col].head(SIGNATURE_SIZE).tolist()
        sig_genes = [str(g) for g in sig_genes if pd.notna(g) and str(g).strip() != ""]

        df_analysis, n_matched = build_analysis_frame(niche_id, sig_genes, df_rna, df_clin)
        if df_analysis is None:
            print(f"  Skip: only {n_matched} signature genes in TCGA (need >= {MIN_MATCHING_GENES})")
            continue

        print(f"  Signature genes matched: {n_matched}/{SIGNATURE_SIZE}")
        print(f"  TCGA samples with signature + survival: {df_analysis[['OS_months', 'OS']].dropna().shape[0]}")
        print(f"  Samples with all covariates (age+stage+PAM50): "
              f"{df_analysis[['age', 'stage', 'PAM50']].dropna().shape[0]}")

        # Model 1: Univariate continuous
        print(f"\n  Model 1: Univariate continuous (per-SD-increase HR)")
        r = fit_cox_model(df_analysis, ['signature_score'], f'niche_{niche_id}_univariate_continuous')
        r['niche'] = niche_id
        r['model'] = 'univariate_continuous'
        all_results.append(r)
        if r.get('status') == 'fitted':
            hr = r['signature_score_HR']
            lo = r['signature_score_HR_lower95']
            hi = r['signature_score_HR_upper95']
            p = r['signature_score_p']
            ph_p = r.get('ph_test_p_signature')
            ph_note = f", PH-test p={ph_p:.3f}{'  (VIOLATED)' if r.get('ph_assumption_violated') else ''}" if ph_p is not None else ""
            print(f"    HR = {hr:.3f}  [95% CI: {lo:.3f}-{hi:.3f}]  p = {p:.4f}{ph_note}")

        # Model 2: Median-split univariate (categorical)
        print(f"  Model 2: Median-split univariate (high vs low burden)")
        r = fit_cox_model(df_analysis, ['burden_high'], f'niche_{niche_id}_univariate_split')
        r['niche'] = niche_id
        r['model'] = 'univariate_median_split'
        all_results.append(r)
        if r.get('status') == 'fitted':
            hr = r['burden_high_HR']
            lo = r['burden_high_HR_lower95']
            hi = r['burden_high_HR_upper95']
            p = r['burden_high_p']
            print(f"    HR = {hr:.3f}  [95% CI: {lo:.3f}-{hi:.3f}]  p = {p:.4f}")

        # Model 3: Adjusted (age + stage + PAM50)
        print(f"  Model 3: Adjusted for age + stage + PAM50")
        r = fit_cox_model(df_analysis, ['signature_score', 'age', 'stage', 'PAM50'], f'niche_{niche_id}_adjusted')
        r['niche'] = niche_id
        r['model'] = 'adjusted_full'
        all_results.append(r)
        if r.get('status') == 'fitted':
            hr = r['signature_score_HR']
            lo = r['signature_score_HR_lower95']
            hi = r['signature_score_HR_upper95']
            p = r['signature_score_p']
            ph_p = r.get('ph_test_p_signature')
            ph_note = f", PH-test p={ph_p:.3f}{'  (VIOLATED)' if r.get('ph_assumption_violated') else ''}" if ph_p is not None else ""
            print(f"    signature HR = {hr:.3f}  [95% CI: {lo:.3f}-{hi:.3f}]  p = {p:.4f}{ph_note}")
        else:
            print(f"    {r.get('status', 'unknown status')}")

    # ==========================================
    # 4. Save results
    # ==========================================
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(COX_RESULTS_CSV, index=False)
    print_header("Saving results")
    print(f"  Cox results CSV: {COX_RESULTS_CSV}")

    # Human-readable summary.
    lines = []
    lines.append("=" * 78)
    lines.append("COX PROPORTIONAL HAZARDS REGRESSION -- MS-GNN prognostic niches")
    lines.append("Reviewer request #12: HR + 95% CI, adjusted for age + stage + PAM50")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Signature score is z-standardized (mean 0, SD 1).")
    lines.append("Continuous HR is per one-standard-deviation increase in signature burden.")
    lines.append("Median-split HR compares high (>= median) vs low (< median) burden.")
    lines.append("")

    for niche_id in PROGNOSTIC_NICHES:
        niche_rows = df_results[df_results['niche'] == niche_id]
        if len(niche_rows) == 0:
            continue
        lines.append(f"NICHE {niche_id}")
        lines.append("  " + "-" * 74)
        for _, row in niche_rows.iterrows():
            model_label = row['model'].replace('_', ' ').title()
            if row['status'] != 'fitted':
                lines.append(f"  {model_label}: {row['status']}")
                continue
            # Which term is the signature?
            if 'signature_score_HR' in row and pd.notna(row['signature_score_HR']):
                hr = row['signature_score_HR']
                lo = row['signature_score_HR_lower95']
                hi = row['signature_score_HR_upper95']
                p = row['signature_score_p']
                term_label = "signature (per-SD)"
            elif 'burden_high_HR' in row and pd.notna(row['burden_high_HR']):
                hr = row['burden_high_HR']
                lo = row['burden_high_HR_lower95']
                hi = row['burden_high_HR_upper95']
                p = row['burden_high_p']
                term_label = "burden (high vs low)"
            else:
                lines.append(f"  {model_label}: signature term not found")
                continue

            lines.append(f"  {model_label}  (N = {row['n_samples']}, events = {row['n_events']})")
            lines.append(f"      {term_label}:  HR = {hr:.3f}  [95% CI: {lo:.3f}-{hi:.3f}]  p = {p:.4f}")
            if row.get('ph_assumption_violated') is True:
                lines.append(f"      *** PH assumption VIOLATED (Schoenfeld p = {row['ph_test_p_signature']:.3f}) ***")
            elif row.get('ph_test_p_signature') is not None and pd.notna(row.get('ph_test_p_signature')):
                lines.append(f"      (PH assumption test p = {row['ph_test_p_signature']:.3f} -- assumption holds)")
        lines.append("")

    # Overall interpretation.
    lines.append("=" * 78)
    lines.append("INTERPRETATION GUIDE")
    lines.append("=" * 78)
    lines.append("")
    lines.append("HR > 1: high signature burden is HARMFUL (associated with worse survival)")
    lines.append("HR < 1: high signature burden is PROTECTIVE (associated with better survival)")
    lines.append("HR = 1: no association")
    lines.append("")
    lines.append("If 95% CI EXCLUDES 1: statistically significant at p < 0.05")
    lines.append("If 95% CI INCLUDES 1: not statistically significant")
    lines.append("")
    lines.append("Comparing adjusted vs univariate HR:")
    lines.append("  If ADJUSTED HR is close to UNIVARIATE HR: signature effect is INDEPENDENT")
    lines.append("    of age/stage/subtype -- the covariates don't confound the signature effect.")
    lines.append("  If ADJUSTED HR moves substantially toward 1: signature effect is partly")
    lines.append("    driven by age/stage/subtype -- less independent prognostic value.")
    lines.append("")
    lines.append("=" * 78)

    summary_text = "\n".join(lines)
    with open(SUMMARY_TXT, 'w') as f:
        f.write(summary_text)
    print(f"  Summary text: {SUMMARY_TXT}")
    print()
    print(summary_text)


if __name__ == "__main__":
    main()

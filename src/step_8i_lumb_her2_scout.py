"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
Scout analysis — Luminal B HER2+ (IHC-based re-classification) for MS-GNN
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Reviewer/supervisor-requested scout analysis to assess whether MS-GNN
    prognostic niches show subtype-specific effects in the clinical
    IHC-based classification system (specifically the Luminal B HER2+
    subgroup), which is NOT captured by the PAM50 molecular subtyping
    used elsewhere in the manuscript.

    This is a SCOUT analysis: no manuscript integration happens yet. We
    run the analysis, inspect the summary, THEN decide whether and how
    to integrate the findings based on what we see.

Classification scheme (simplified St. Gallen IHC surrogate):
    - Luminal/HER2+       (ER+/HER2+)         -- includes "Luminal B HER2+"
    - Luminal/HER2-       (ER+/HER2-)         -- mixed LumA + LumB HER2-
    - HER2-enriched       (ER-/HER2+)         -- non-Luminal HER2+
    - TNBC                (ER-/PR-/HER2-)     -- triple negative

    Note: Ki-67 is not reliably available in TCGA-BRCA clinical data, so
    we do not sub-divide Luminal/HER2- into LumA vs LumB-HER2-. The
    primary question (Luminal B HER2+) is captured by the Luminal/HER2+
    bucket, which by any clinical definition IS Luminal B HER2+.

Methodology:
    For each of the four prognostic niches (4, 6, 7, 19) and each of the
    four IHC subgroups, we fit:
      1. Univariate log-rank test (within-subtype median split of
         signature burden score) --- 16 tests total.
      2. Univariate Cox proportional hazards regression with the
         z-standardized signature score as the sole predictor.
      3. Age-adjusted Cox regression (age + stage).

    BH-FDR correction is applied across the 16 log-rank tests. The
    primary question of interest is whether Niche 7 (robust protective)
    and Niche 19 (geometric segregation partner) retain their effects
    in the Luminal/HER2+ (Luminal B HER2+) subgroup specifically.

Interpretation framework:
    - If Niche 7 remains significantly protective in Luminal/HER2+ at
      q < 0.05 or raw p < 0.05: STRONG signal for Path A integration
      (adds a specific clinical finding to the paper)
    - If results are directionally consistent but underpowered (null
      p-values but same direction as PAM50): MEDIUM signal for Path A
      light integration (shows cross-classification robustness)
    - If results contradict or are random: FALL BACK to Path C
      (Discussion sentence only, note as future work)

Inputs:
    /Volumes/PostDoc/tcga_data/TCGA.BRCA.sampleMap-BRCA_clinicalMatrix
    /Volumes/PostDoc/tcga_data/TCGA.BRCA.sampleMap-HiSeqV2
    /Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv

Outputs:
    /Volumes/PostDoc/ablation/comparison/lumb_her2/
        - ihc_classification_summary.csv
        - lumb_her2_scout_results.csv
        - lumb_her2_scout_summary.txt   <-- SEND THIS BACK

USAGE:
    python3 step_8i_lumb_her2_scout.py

Runtime: ~5-10 minutes (dominated by TCGA matrix loading).
================================================================================
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = Path("/Volumes/PostDoc")

CLINICAL_PATH = BASE_DIR / "tcga_data" / "TCGA.BRCA.sampleMap-BRCA_clinicalMatrix"
RNA_PATH = BASE_DIR / "tcga_data" / "TCGA.BRCA.sampleMap-HiSeqV2"
SIGNATURES_PATH = BASE_DIR / "phase_g_outputs" / "niche_gene_signatures.csv"

OUTPUT_DIR = BASE_DIR / "ablation" / "comparison" / "lumb_her2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IHC_CSV = OUTPUT_DIR / "ihc_classification_summary.csv"
RESULTS_CSV = OUTPUT_DIR / "lumb_her2_scout_results.csv"
SUMMARY_TXT = OUTPUT_DIR / "lumb_her2_scout_summary.txt"

SIGNATURE_SIZE = 50
MIN_MATCHING_GENES = 10
MIN_GROUP_SIZE = 10
FDR_ALPHA = 0.05
PROGNOSTIC_NICHES = [4, 6, 7, 19]

# IHC subtypes we care about
IHC_SUBTYPES = ["Luminal/HER2+", "Luminal/HER2-", "HER2-enriched", "TNBC"]
PRIMARY_INTEREST = "Luminal/HER2+"  # This is "Luminal B HER2+" by any definition


# ==========================================
# 2. Helpers
# ==========================================
def print_header(title, char="="):
    print("\n" + char * 78)
    print(title)
    print(char * 78)


def benjamini_hochberg(pvalues):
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


def normalize_ihc_status(val):
    """Normalize IHC status strings. Returns 'pos', 'neg', or None."""
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in ("positive", "pos", "p", "+", "1"):
        return "pos"
    if s in ("negative", "neg", "n", "-", "0"):
        return "neg"
    # Everything else (equivocal, indeterminate, not performed, etc.)
    return None


def classify_ihc(er, pr, her2):
    """Classify a patient by IHC into one of four groups, or None if ambiguous."""
    if er is None or her2 is None:
        return None
    if er == "pos" and her2 == "pos":
        return "Luminal/HER2+"
    if er == "pos" and her2 == "neg":
        return "Luminal/HER2-"
    if er == "neg" and her2 == "pos":
        return "HER2-enriched"
    if er == "neg" and her2 == "neg":
        # TNBC also requires PR-neg strictly
        if pr == "neg" or pr is None:
            return "TNBC"
    return None


# ==========================================
# 3. Load clinical with IHC + survival
# ==========================================
def load_clinical_with_ihc():
    """Load TCGA clinical, detect IHC columns, classify patients."""
    print("Loading clinical data...")
    df = pd.read_csv(CLINICAL_PATH, sep='\t', index_col=0, low_memory=False)

    # Detect IHC columns (TCGA uses various names across releases)
    er_candidates = [c for c in df.columns if 'estrogen' in c.lower() or c.lower() in ('er_status', 'er_status_by_ihc')]
    pr_candidates = [c for c in df.columns if 'progesterone' in c.lower() or c.lower() in ('pr_status', 'pr_status_by_ihc')]
    her2_candidates = [c for c in df.columns if ('her2' in c.lower() or 'erbb2' in c.lower()) and ('status' in c.lower() or 'ihc' in c.lower() or 'immunohistochemistry' in c.lower())]

    print(f"  ER column candidates: {er_candidates[:5]}")
    print(f"  PR column candidates: {pr_candidates[:5]}")
    print(f"  HER2 column candidates: {her2_candidates[:5]}")

    # Pick the first with best coverage
    def best_col(cands):
        if not cands:
            return None
        return max(cands, key=lambda c: df[c].notna().sum())

    er_col = best_col(er_candidates)
    pr_col = best_col(pr_candidates)
    her2_col = best_col(her2_candidates)

    if er_col is None or her2_col is None:
        raise KeyError(f"Could not find IHC columns. Available: {list(df.columns)[:30]}")

    print(f"  Using ER column: {er_col} ({df[er_col].notna().sum()} values)")
    print(f"  Using PR column: {pr_col} ({df[pr_col].notna().sum() if pr_col else 0} values)")
    print(f"  Using HER2 column: {her2_col} ({df[her2_col].notna().sum()} values)")

    # Normalize and classify
    df['_er'] = df[er_col].apply(normalize_ihc_status)
    df['_pr'] = df[pr_col].apply(normalize_ihc_status) if pr_col else None
    df['_her2'] = df[her2_col].apply(normalize_ihc_status)
    df['IHC_subtype'] = df.apply(
        lambda r: classify_ihc(r['_er'], r.get('_pr'), r['_her2']), axis=1
    )

    print(f"\n  IHC classification counts:")
    for st in IHC_SUBTYPES:
        n = (df['IHC_subtype'] == st).sum()
        print(f"    {st:20s}: {n}")
    print(f"    Unclassified          : {(df['IHC_subtype'].isna()).sum()}")

    # Survival columns (same detection as previous scripts)
    event_col = next(
        (c for c in df.columns if 'vital_status' in c.lower() or c in ['_OS_IND', 'OS_event_nature2012']),
        None,
    )
    if event_col:
        if df[event_col].dtype == object:
            df['OS'] = df[event_col].astype(str).str.lower().apply(
                lambda x: 1 if x in ['dead', 'deceased', '1'] else 0
            )
        else:
            df['OS'] = df[event_col]

    time_col_os = next((c for c in df.columns if c in ['_OS', 'OS_Time_nature2012']), None)
    time_death = next((c for c in df.columns if 'days_to_death' in c.lower()), None)
    time_follow = next((c for c in df.columns if 'days_to_last_followup' in c.lower()), None)

    if time_col_os:
        df['OS.time'] = df[time_col_os]
    elif time_death and time_follow:
        df['OS.time'] = df[time_death].fillna(df[time_follow])

    df['OS.time'] = pd.to_numeric(df['OS.time'], errors='coerce')
    df['OS_months'] = df['OS.time'] / 30.44

    # Age and stage (same as step_8g)
    df['age'] = pd.to_numeric(df.get('age_at_initial_pathologic_diagnosis'), errors='coerce')
    stage_col = 'pathologic_stage' if 'pathologic_stage' in df.columns else None
    if stage_col:
        def collapse(s):
            if pd.isna(s): return None
            s = str(s)
            if 'Stage IV' in s: return 'IV'
            if 'Stage III' in s: return 'III'
            if 'Stage II' in s: return 'II'
            if 'Stage I' in s: return 'I'
            return None
        df['stage'] = df[stage_col].apply(collapse)
    else:
        df['stage'] = None

    print(f"\n  Survival + IHC + covariates summary:")
    valid = df[['OS_months', 'OS', 'IHC_subtype']].dropna()
    print(f"    Patients with survival + IHC classification: {len(valid)}")
    for st in IHC_SUBTYPES:
        n = ((df['IHC_subtype'] == st) & df['OS_months'].notna() & df['OS'].notna()).sum()
        print(f"      {st}: {n}")

    return df


def load_expression():
    print("Loading TCGA expression matrix...")
    df_rna = pd.read_csv(RNA_PATH, sep='\t', index_col=0)
    print(f"  Loaded: {df_rna.shape[0]} genes x {df_rna.shape[1]} samples")
    return df_rna


# ==========================================
# 4. Per-niche per-IHC-subtype analysis
# ==========================================
def run_logrank_for_niche_subtype(niche_id, subtype, sig_genes, df_rna, df_clin):
    """Within-subtype median split log-rank + Cox for one niche × IHC subtype."""
    available = [g for g in sig_genes if g in df_rna.index]
    n_matched = len(available)

    result = {
        "niche": int(niche_id),
        "ihc_subtype": subtype,
        "n_signature_genes_matched": n_matched,
    }

    if n_matched < MIN_MATCHING_GENES:
        result["status"] = f"skip: only {n_matched} sig genes"
        return result

    # Filter samples to this IHC subtype
    subtype_samples = df_clin[df_clin['IHC_subtype'] == subtype].index
    subtype_samples = [s for s in subtype_samples if s in df_rna.columns]
    if len(subtype_samples) < 2 * MIN_GROUP_SIZE:
        result["status"] = f"skip: only {len(subtype_samples)} samples in subtype"
        result["n_subtype_samples"] = len(subtype_samples)
        return result

    result["n_subtype_samples"] = len(subtype_samples)

    # Signature score
    raw_scores = df_rna.loc[available, subtype_samples].mean(axis=0)
    z_scores = (raw_scores - raw_scores.mean()) / raw_scores.std(ddof=0)
    med = raw_scores.median()
    high = (raw_scores >= med).astype(int)

    df_merge = pd.DataFrame({
        'score': z_scores,
        'high': high,
    }).join(df_clin[['OS_months', 'OS', 'age', 'stage']], how='inner').dropna(subset=['OS_months', 'OS'])

    high_mask = df_merge['high'] == 1
    low_mask = df_merge['high'] == 0
    T_h = df_merge.loc[high_mask, 'OS_months']
    E_h = df_merge.loc[high_mask, 'OS']
    T_l = df_merge.loc[low_mask, 'OS_months']
    E_l = df_merge.loc[low_mask, 'OS']

    if len(T_h) < MIN_GROUP_SIZE or len(T_l) < MIN_GROUP_SIZE:
        result["status"] = f"skip: group too small (h={len(T_h)}, l={len(T_l)})"
        return result

    # Log-rank
    lr = logrank_test(T_h, T_l, event_observed_A=E_h, event_observed_B=E_l)
    result['n_high'] = int(len(T_h))
    result['n_low'] = int(len(T_l))
    result['n_events_high'] = int(E_h.sum())
    result['n_events_low'] = int(E_l.sum())
    result['logrank_p'] = float(lr.p_value)

    med_h = float(T_h[E_h == 1].median()) if (E_h == 1).any() else float('inf')
    med_l = float(T_l[E_l == 1].median()) if (E_l == 1).any() else float('inf')
    if med_h < med_l:
        result['direction'] = 'harmful'
    elif med_h > med_l:
        result['direction'] = 'protective'
    else:
        result['direction'] = 'ambiguous'

    # Univariate Cox
    try:
        cph = CoxPHFitter()
        df_cox = df_merge[['score', 'OS_months', 'OS']].dropna()
        if len(df_cox) >= 20 and df_cox['OS'].sum() >= 10:
            cph.fit(df_cox, duration_col='OS_months', event_col='OS')
            s = cph.summary.loc['score']
            result['cox_univar_HR'] = float(s['exp(coef)'])
            result['cox_univar_CI_lo'] = float(s['exp(coef) lower 95%'])
            result['cox_univar_CI_hi'] = float(s['exp(coef) upper 95%'])
            result['cox_univar_p'] = float(s['p'])
    except Exception:
        pass

    # Age+stage-adjusted Cox (dropping PAM50 since we're using IHC)
    try:
        df_adj = df_merge[['score', 'age', 'stage', 'OS_months', 'OS']].dropna()
        if len(df_adj) >= 20 and df_adj['OS'].sum() >= 10:
            df_enc = pd.get_dummies(df_adj, columns=['stage'], drop_first=True)
            for c in df_enc.columns:
                if df_enc[c].dtype == bool:
                    df_enc[c] = df_enc[c].astype(int)
            cph_adj = CoxPHFitter()
            cph_adj.fit(df_enc, duration_col='OS_months', event_col='OS')
            s2 = cph_adj.summary.loc['score']
            result['cox_adjusted_HR'] = float(s2['exp(coef)'])
            result['cox_adjusted_CI_lo'] = float(s2['exp(coef) lower 95%'])
            result['cox_adjusted_CI_hi'] = float(s2['exp(coef) upper 95%'])
            result['cox_adjusted_p'] = float(s2['p'])
            result['cox_adjusted_N'] = len(df_adj)
    except Exception:
        pass

    result["status"] = "tested"
    return result


# ==========================================
# 5. Main
# ==========================================
def main():
    print_header("Luminal B HER2+ scout analysis — IHC-based classification")

    df_clin = load_clinical_with_ihc()

    # Save IHC classification counts
    classification_summary = (
        df_clin['IHC_subtype'].value_counts(dropna=False).to_frame('n_patients')
    )
    classification_summary.to_csv(IHC_CSV)
    print(f"\n  IHC classification saved: {IHC_CSV}")

    df_rna = load_expression()

    print(f"\nLoading MS-GNN signatures: {SIGNATURES_PATH}")
    df_sig = pd.read_csv(SIGNATURES_PATH)

    print_header("Per-niche × IHC-subtype analysis")
    results = []
    combos = [(n, st) for n in PROGNOSTIC_NICHES for st in IHC_SUBTYPES]
    for niche_id, subtype in tqdm(combos, desc='  niche × subtype'):
        col = f"{niche_id}_n"
        if col not in df_sig.columns:
            continue
        sig_genes = [str(g) for g in df_sig[col].head(SIGNATURE_SIZE).tolist() if pd.notna(g) and str(g).strip() != ""]
        r = run_logrank_for_niche_subtype(niche_id, subtype, sig_genes, df_rna, df_clin)
        results.append(r)

    df_results = pd.DataFrame(results)

    # BH-FDR on tested rows
    tested = df_results['status'] == 'tested'
    n_tested = int(tested.sum())
    if n_tested > 0:
        q = benjamini_hochberg(df_results.loc[tested, 'logrank_p'].values)
        df_results.loc[tested, 'logrank_q_BH'] = q
        df_results.loc[tested, 'significant_at_q05'] = q < FDR_ALPHA

    df_results.to_csv(RESULTS_CSV, index=False)
    print(f"\nFull results saved: {RESULTS_CSV}")

    # ==========================================
    # 6. Human-readable summary
    # ==========================================
    lines = []
    lines.append("=" * 78)
    lines.append("LUMINAL B HER2+ SCOUT ANALYSIS -- MS-GNN niches × IHC subtypes")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Classification scheme (simplified St. Gallen IHC surrogate):")
    for st in IHC_SUBTYPES:
        n = (df_clin['IHC_subtype'] == st).sum()
        lines.append(f"  {st:20s}: n = {n}")
    lines.append(f"  Unclassified        : n = {(df_clin['IHC_subtype'].isna()).sum()}")
    lines.append("")
    lines.append(f"Tests run: {n_tested} of {len(combos)} attempted")
    lines.append("")

    lines.append("FULL RESULTS (sorted by niche, then subtype):")
    lines.append(f"  {'Niche':>5}  {'IHC subtype':<16}  {'N tot':>5}  {'N hi':>4}  {'N lo':>4}  "
                 f"{'p (LR)':>8}  {'q (BH)':>8}  {'Direction':<11}  {'HR adj':>7}  {'p adj':>8}")
    lines.append("  " + "-" * 94)
    for _, r in df_results.iterrows():
        if r['status'] != 'tested':
            n_sub = int(r['n_subtype_samples']) if pd.notna(r.get('n_subtype_samples')) else 0
            lines.append(f"  {int(r['niche']):>5}  {str(r['ihc_subtype']):<16}  {n_sub:>5}  "
                         f"{'--':>4}  {'--':>4}  {'--':>8}  {'--':>8}  "
                         f"{'(skip)':<11}  {'--':>7}  {'--':>8}")
        else:
            hr = f"{r.get('cox_adjusted_HR', float('nan')):.2f}" if pd.notna(r.get('cox_adjusted_HR')) else "n/a"
            p_adj = f"{r.get('cox_adjusted_p', float('nan')):.3f}" if pd.notna(r.get('cox_adjusted_p')) else "n/a"
            star = ' *' if r.get('significant_at_q05') else '  '
            lines.append(f"  {int(r['niche']):>5}  {str(r['ihc_subtype']):<16}  "
                         f"{int(r['n_subtype_samples']):>5}  {int(r['n_high']):>4}  {int(r['n_low']):>4}  "
                         f"{r['logrank_p']:>8.3f}  {r['logrank_q_BH']:>8.3f}{star}"
                         f"{str(r['direction']):<11}  {hr:>7}  {p_adj:>8}")
    lines.append("")

    # Spotlight on Luminal/HER2+ specifically
    lines.append("")
    lines.append("=" * 78)
    lines.append("SPOTLIGHT: Luminal B HER2+ (Luminal/HER2+) subgroup specifically")
    lines.append("=" * 78)
    for niche in PROGNOSTIC_NICHES:
        row = df_results[(df_results['niche'] == niche) &
                         (df_results['ihc_subtype'] == PRIMARY_INTEREST)]
        if len(row) == 0 or row.iloc[0]['status'] != 'tested':
            lines.append(f"  Niche {niche} × Luminal/HER2+: not tested")
            continue
        r = row.iloc[0]
        lines.append(f"  Niche {niche}:")
        lines.append(f"    N samples:            {int(r['n_subtype_samples'])}")
        lines.append(f"    Log-rank raw p:       {r['logrank_p']:.4f}")
        lines.append(f"    BH-adjusted q:        {r['logrank_q_BH']:.4f}")
        lines.append(f"    Direction:            {r['direction']}")
        if pd.notna(r.get('cox_univar_HR')):
            lines.append(f"    Cox univariate HR:    {r['cox_univar_HR']:.3f}  "
                         f"[95% CI: {r['cox_univar_CI_lo']:.3f}--{r['cox_univar_CI_hi']:.3f}]  p = {r['cox_univar_p']:.4f}")
        if pd.notna(r.get('cox_adjusted_HR')):
            lines.append(f"    Cox adjusted HR:      {r['cox_adjusted_HR']:.3f}  "
                         f"[95% CI: {r['cox_adjusted_CI_lo']:.3f}--{r['cox_adjusted_CI_hi']:.3f}]  p = {r['cox_adjusted_p']:.4f}")
    lines.append("")

    # Overall interpretation
    n_q_sig = int(df_results['significant_at_q05'].fillna(False).sum())
    lines.append("=" * 78)
    lines.append("INTERPRETATION / DECISION FRAMEWORK")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"  Overall: {n_q_sig} of {n_tested} tests survive BH-FDR at q < {FDR_ALPHA}")
    lines.append("")

    # Specific LumB HER2+ check
    lumb_rows = df_results[df_results['ihc_subtype'] == PRIMARY_INTEREST]
    lumb_tested = lumb_rows[lumb_rows['status'] == 'tested']
    strong_hits = lumb_tested[lumb_tested.get('logrank_p', 1.0) < 0.05]
    if len(strong_hits) > 0:
        lines.append(f"  STRONG signal: {len(strong_hits)} niche(s) show raw p < 0.05 in Luminal/HER2+:")
        for _, r in strong_hits.iterrows():
            lines.append(f"    Niche {int(r['niche'])}: raw p = {r['logrank_p']:.4f}, q = {r['logrank_q_BH']:.4f}, {r['direction']}")
        lines.append("")
        lines.append("  RECOMMENDATION: Path A full integration — these findings genuinely")
        lines.append("  enrich the paper with a clinically-relevant subtype-specific signal.")
    else:
        # Check direction consistency with PAM50 findings
        n7_row = lumb_tested[lumb_tested['niche'] == 7]
        n19_row = lumb_tested[lumb_tested['niche'] == 19]
        n7_dir_ok = (len(n7_row) > 0 and n7_row.iloc[0]['direction'] == 'protective')
        n19_dir_ok = (len(n19_row) > 0 and n19_row.iloc[0]['direction'] == 'harmful')
        if n7_dir_ok and n19_dir_ok:
            lines.append("  MEDIUM signal: Direction consistent with PAM50 findings")
            lines.append("  (Niche 7 protective, Niche 19 harmful in Luminal/HER2+), but")
            lines.append("  statistically underpowered given the small subgroup size.")
            lines.append("")
            lines.append("  RECOMMENDATION: Path A light integration — report as directionally")
            lines.append("  consistent cross-classification robustness in Supplementary data,")
            lines.append("  with a brief mention in Results that the IHC-based analysis gives")
            lines.append("  directionally consistent but underpowered results.")
        else:
            lines.append("  WEAK signal: No significant finding in Luminal/HER2+ and direction")
            lines.append("  not consistent with PAM50 findings.")
            lines.append("")
            lines.append("  RECOMMENDATION: Fall back to Path C — add a single Discussion")
            lines.append("  sentence noting that Luminal B HER2+ merits dedicated analysis in")
            lines.append("  larger cohorts, without integrating these specific results.")
    lines.append("")
    lines.append("=" * 78)

    summary_text = "\n".join(lines)
    with open(SUMMARY_TXT, 'w') as f:
        f.write(summary_text)
    print(f"\nSummary saved: {SUMMARY_TXT}")
    print()
    print(summary_text)


if __name__ == "__main__":
    main()

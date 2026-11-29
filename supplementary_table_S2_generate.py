"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
SUPPLEMENTARY TABLE S2 — Niche Signature Excel Export
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Exports the niche gene signatures from the Phase G output CSV into a properly
formatted Excel file suitable for submission as Supplementary Table S2.

Input:
  /Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv

Output:
  /Volumes/PostDoc/manuscript_figures/supplementary_table_S2_niche_signatures.xlsx

The Excel file contains:
  - One "Overview" worksheet listing all 18 niches with their cell counts
  - One worksheet per niche, containing the top 50 genes ranked by log2
    fold-change, with columns: Gene Symbol, log2 fold-change,
    Bonferroni-adjusted p-value, Fraction of cells expressing.

DEPENDENCIES:
  pip install pandas openpyxl --break-system-packages

USAGE:
  python3 table_S2_generate.py
================================================================================
"""

from pathlib import Path
import pandas as pd
import sys

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_CSV = Path("/Volumes/PostDoc/phase_g_outputs/niche_gene_signatures.csv")
OUT_DIR   = Path("/Volumes/PostDoc/manuscript_figures")
OUT_DIR.mkdir(exist_ok=True)
OUT_XLSX  = OUT_DIR / "supplementary_table_S2_niche_signatures.xlsx"

# Optional path to the cached niche labels parquet (for cell counts).
# This is created by figure_regenerate_niche_spatial_map.py
NICHE_LABELS_PARQUET = Path(
    "/Volumes/PostDoc/phase_g_outputs/phase_g_niche_labels.parquet"
)

# The 18 niches retained after the 10-cell micro-cluster filter
NICHE_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 17, 18, 19, 21, 29, 31, 33]

# Column suffixes in the CSV: e.g., "7_n" = niche 7 gene name, "7_l" = log2FC,
# "7_p" = adjusted p-value, "7_f" = fraction expressing (if present)
SUFFIX_GENE = "_n"
SUFFIX_LFC  = "_l"
SUFFIX_PVAL = "_p"
SUFFIX_FRAC = "_f"


def get_cell_counts():
    """Try to load cell counts per niche from the cached labels parquet."""
    if not NICHE_LABELS_PARQUET.exists():
        print(f"  [INFO] Cell counts unavailable "
              f"({NICHE_LABELS_PARQUET.name} not found).")
        return None
    df = pd.read_parquet(str(NICHE_LABELS_PARQUET))
    if "niche" not in df.columns:
        return None
    counts = df["niche"].value_counts().sort_index().to_dict()
    return {int(k): int(v) for k, v in counts.items()}


def extract_niche_table(df_csv, niche_id):
    """Extract a single-niche signature table, ranked by log2FC descending."""
    gene_col = f"{niche_id}{SUFFIX_GENE}"
    lfc_col  = f"{niche_id}{SUFFIX_LFC}"
    pval_col = f"{niche_id}{SUFFIX_PVAL}"
    frac_col = f"{niche_id}{SUFFIX_FRAC}"

    # Build whatever columns are present in the CSV
    cols_present = [c for c in [gene_col, lfc_col, pval_col, frac_col]
                    if c in df_csv.columns]
    if gene_col not in df_csv.columns:
        return None  # No data for this niche
    sub = df_csv[cols_present].copy()

    # Clean up: drop rows with empty gene names
    sub = sub.dropna(subset=[gene_col])
    sub = sub[sub[gene_col].astype(str).str.strip() != ""]

    # Coerce numeric columns
    for c in [lfc_col, pval_col, frac_col]:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")

    # Sort by log2FC descending; if missing, just keep CSV order (already ranked
    # by adjusted p-value from the Phase G scanpy output)
    if lfc_col in sub.columns:
        sub = sub.sort_values(by=lfc_col, ascending=False)
    sub = sub.head(50)  # Top 50 genes per niche

    # Rename to publication-quality column names
    rename = {
        gene_col: "Gene Symbol",
        lfc_col:  "log2 Fold-Change",
        pval_col: "Adj. p-value (Bonferroni)",
        frac_col: "Fraction of Cells Expressing",
    }
    sub = sub.rename(columns={k: v for k, v in rename.items()
                              if k in sub.columns})
    sub = sub.reset_index(drop=True)
    sub.index = sub.index + 1  # 1-indexed rank
    sub.index.name = "Rank"
    return sub


def main():
    print("=" * 70)
    print("Supplementary Table S2 — Niche Signature Excel Export")
    print("=" * 70)

    if not INPUT_CSV.exists():
        print(f"\n  ✗ ERROR: Input CSV not found at {INPUT_CSV}")
        print("    Make sure /Volumes/PostDoc/ is mounted.")
        sys.exit(1)

    print(f"  Loading: {INPUT_CSV.name}")
    df_csv = pd.read_csv(str(INPUT_CSV))
    print(f"    rows: {len(df_csv):,}, columns: {len(df_csv.columns)}")

    cell_counts = get_cell_counts()

    # Build the Overview worksheet content
    overview_rows = []
    for nid in NICHE_IDS:
        row = {"Niche ID": nid}
        if cell_counts and nid in cell_counts:
            row["Cell Count"] = cell_counts[nid]
        # Pull the top 3 markers as a quick reference
        sub = extract_niche_table(df_csv, nid)
        if sub is not None and len(sub) >= 3:
            row["Top 3 Markers (by log2FC)"] = ", ".join(
                sub["Gene Symbol"].head(3).astype(str)
            )
        overview_rows.append(row)
    overview_df = pd.DataFrame(overview_rows).set_index("Niche ID")

    # Write to Excel
    print(f"\n  Writing Excel: {OUT_XLSX.name}")
    with pd.ExcelWriter(str(OUT_XLSX), engine="openpyxl") as xlw:
        # Overview sheet first
        overview_df.to_excel(xlw, sheet_name="Overview")

        # One sheet per niche
        for nid in NICHE_IDS:
            sheet_name = f"Niche_{nid}"
            sub = extract_niche_table(df_csv, nid)
            if sub is None:
                print(f"    [WARN] Niche {nid}: no data found in CSV; skipping.")
                continue
            sub.to_excel(xlw, sheet_name=sheet_name)
            print(f"    Sheet '{sheet_name}': {len(sub)} genes")

    # Apply some basic formatting (column widths)
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Font
        wb = load_workbook(str(OUT_XLSX))
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            # Auto-width columns based on header length + a buffer
            for col_idx, col in enumerate(ws.columns, 1):
                header = ws.cell(row=1, column=col_idx).value or ""
                max_len = max(len(str(header)), 12)
                # Also check first 10 data rows for longer values
                for row_idx in range(2, min(12, ws.max_row + 1)):
                    val = ws.cell(row=row_idx, column=col_idx).value
                    if val is not None:
                        max_len = max(max_len, len(str(val)))
                col_letter = ws.cell(row=1, column=col_idx).column_letter
                ws.column_dimensions[col_letter].width = max_len + 2
            # Make header row bold
            bold_font = Font(bold=True)
            for cell in ws[1]:
                cell.font = bold_font
        wb.save(str(OUT_XLSX))
        print("    Applied column-width and header-bold formatting.")
    except Exception as e:
        print(f"    [WARN] Could not apply formatting: {e}")

    print(f"\n  ✓ Done.")
    print(f"  Output: {OUT_XLSX}")
    print()


if __name__ == "__main__":
    main()
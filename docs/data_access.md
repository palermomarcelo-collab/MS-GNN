# Data access

MS-GNN uses two publicly available datasets. Neither is bundled with this
repository (both are too large for GitHub); the scripts download or point to
them at runtime.

---

## 1. Visium HD breast cancer (training sample)

**Source**: 10x Genomics open datasets
**Direct page**: https://www.10xgenomics.com/datasets
**Sample**: Visium HD Spatial Gene Expression — Human Breast Cancer (FFPE)

### What to download

- Spatial Gene Expression matrix (8-µm binning): `filtered_feature_bc_matrix.h5`
- Spatial outputs (scale factors, tissue positions): `spatial/`
- High-resolution H&E whole-slide image: `tissue_hires_image.png` and/or
  the raw whole-slide `.ome.tif` or `.ndpi`

### Where to put it

Default layout expected by `step_2_structure_visium_hd.py`:

```
<project_root>/data/visium_hd_breast_cancer/
├── filtered_feature_bc_matrix.h5
├── spatial/
│   ├── scalefactors_json.json
│   ├── tissue_positions.csv
│   └── tissue_hires_image.png
└── wsi/
    └── HE_whole_slide_image.<ext>
```

The automated download step (`step_1_download_visium_hd.py`) can be
customized to point at any local path.

---

## 2. TCGA-BRCA (validation cohort)

**Source**: UCSC Xena Browser (TCGA Pan-Cancer Atlas)
**Direct page**: https://xenabrowser.net/datapages/
**Cohort**: TCGA Breast Cancer (BRCA)

### What to download

| File | Dataset name on UCSC Xena |
|---|---|
| Bulk gene expression | TCGA-BRCA — gene expression RNAseq (polyA+ IlluminaHiSeq) |
| Clinical outcomes | TCGA-BRCA — survival data (OS, OS.time) |
| PAM50 subtype calls | TCGA Network 2012 breast cancer characterization (via Xena phenotype dataset) |

### Where to put it

Default layout expected by `step_10_tcga_validation_automated.py`:

```
<project_root>/data/tcga_brca/
├── HiSeqV2.gz                          # Expression matrix (RNAseq)
├── TCGA.BRCA.sampleMap_HiSeqV2         # Sample map
├── BRCA_clinicalMatrix                 # Clinical metadata
└── BRCA_survival_data.txt              # Survival outcomes (OS, OS.time)
```

---

## 3. Optional reference data

| File | Purpose | Where to get it |
|---|---|---|
| PAM50 50-gene list | IHC-surrogate classification | https://doi.org/10.1200/JCO.2008.18.1370 (Parker et al. 2009) — gene list in Table S2 |
| Top 2000 HVG list | Highly variable genes selected during preprocessing | Generated during Phase 1 — not needed as input |

---

## Reproducibility note

The paper uses the Visium HD sample classified as **HER2-enriched** by the
PAM50 IHC-surrogate logic (ESR1: 0.7% of bins, ERBB2: 70.5%, MKI67: 4.6%,
PGR: 0%). This classification is verified in `step_12a_PAM_Verification.py`.

The TCGA-BRCA cohort used is n=1,247 patients with bulk RNA-seq and
survival data. 956 patients have non-missing PAM50 molecular subtype calls
(used for subtype-stratified analyses).

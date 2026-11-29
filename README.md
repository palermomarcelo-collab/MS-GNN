# MS-GNN: Multimodal Spatial Graph Neural Network

Multimodal spatial graph neural network for joint analysis of cellular morphology and
spatial transcriptomics at single-cell resolution. Applied to HER2-enriched breast
cancer to discover prognostic cellular niches and reveal geometric mechanisms of
immune evasion.

**Companion paper**: "Spatial graph learning reveals geometric immune evasion in
HER2-enriched breast cancer" (submitted to *Nature Computational Science*, 2026).

---

## License

This software is licensed under the **PolyForm Noncommercial License 1.0.0**
(see [LICENSE](LICENSE)). You may use, modify, and distribute the software for any
**noncommercial purpose**, including academic research, teaching, personal study,
and government or non-profit use.

**Commercial use requires a separate license.** Contact the author at
mbpalermo@edu.unisinos.br for licensing inquiries.

The software is also registered as copyright authorship at the Brazilian National
Institute of Industrial Property (INPI): [TODO: registration number].

---

## Overview

MS-GNN is a two-stream graph autoencoder that integrates:

- **Morphology stream**: Graph Attention Network (GAT) on hematoxylin-and-eosin (H&E)
  nuclear features (segmented via StarDist)
- **Transcriptomics stream**: Multilayer perceptron (MLP) on 2,000 highly variable
  genes from 10x Genomics Visium HD spatial transcriptomics

The streams are fused into a 64-dimensional unified cellular embedding and trained
by self-supervised masked gene expression reconstruction. Learned embeddings
support downstream niche discovery, TCGA-BRCA survival validation, and spatial
co-localization analysis.

---

## Requirements

- Python 3.12
- PyTorch 2.x + PyTorch Geometric
- Scanpy 1.10+ / Squidpy
- Optuna 3.x
- lifelines, scikit-image, StarDist, SciPy

Install dependencies:

```bash
pip install -r requirements.txt
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate ms-gnn
```

**Hardware**: Trained on Apple Silicon GPU (Metal Performance Shaders backend).
Expected runtime: ~8 hours for Optuna hyperparameter search (72 trials),
~1 hour for final model training on the full dataset.

See [`docs/reproducibility.md`](docs/reproducibility.md) for hardware, seeds,
and timing details.

---

## Data

The method uses two publicly available datasets:

| Dataset | Source | Access |
|---|---|---|
| Visium HD breast cancer (training) | 10x Genomics | https://www.10xgenomics.com/datasets |
| TCGA-BRCA (validation) | UCSC Xena | https://xenabrowser.net/datapages/ |

See [`docs/data_access.md`](docs/data_access.md) for detailed download and
preprocessing instructions.

---

## Repository structure

```
MS-GNN/
├── src/                    Pipeline scripts (numbered in execution order)
├── figures/                Figure composition scripts (main-text figures)
├── supplementary/          Supplementary figure and table generators
├── utils/                  Helper utilities (Optuna query, MSE extraction, etc.)
└── docs/                   Pipeline, data access, and reproducibility docs
```

---

## Pipeline

Scripts are numbered in execution order. Run from the repository root:

```bash
# Phase 1 — Data acquisition and preprocessing
python src/step_1_download_visium_hd.py
python src/step_2_structure_visium_hd.py
python src/step_3_exploratory_spatial_analysis.py
python src/step_4_nuclei_segmentation.py
python src/step_5_graph_construction.py

# Phase 2 — Model architecture and multimodal alignment
python src/step_6_ms_gnn_architecture.py
python src/step_7_multimodal_alignment.py

# Phase 3 — Training with Optuna hyperparameter search (~8 hours)
python src/step_8_model_training_Time_Boxed_Option.py

# Phase 4 — Niche discovery and TCGA-BRCA validation
python src/step_9_niche_discovery_high_contrast.py
python src/step_10_tcga_validation_automated.py

# Phase 5 — Statistical validation (FDR, Cox, K sensitivity)
python src/step_8e_apply_fdr_to_ms_gnn.py
python src/step_8f_subtype_stratified_fdr.py
python src/step_8g_cox_regression.py
python src/step_8h_k_sensitivity.py

# Phase 6 — Subtype-specific analyses
python src/step_12a_PAM_Verification.py
python src/step_12b_PAM_Integration.py
python src/step_12c_PAM50_Forest_Plot.py
python src/step_8i_lumb_her2_scout.py

# Phase 7 — Niche remap and spatial co-localization
python src/step_13a_remap_niches_v2.py
python src/step_13b_PAM50_Colocalization.py

# Phase 8 — Multimodal integration ablation study
python src/step_8b_ablation_transcriptomics_only.py
python src/step_8c_ablation_compare.py
python src/step_8d_ablation_tcga_baseline.py

# Phase 9 — Figures
python figures/figures_compose_all.py
# Or run individually:
python figures/figure_1_msgnn_architecture_compose.py
python figures/figure_2_compose.py
python figures/figure_3_compose.py
python figures/figure_4_compose.py
python figures/figure_5_colocalization_compose.py

# Phase 10 — Supplementary Information
python supplementary/supp_figure_S1_generate.py
python supplementary/supplementary_table_S2_generate.py
python supplementary/supplementary_table_S3_generate.py
```

See [`docs/pipeline_overview.md`](docs/pipeline_overview.md) for a detailed
description of each step.

---

## Reproducibility

- Random seeds fixed at 42 for permutation tests, Optuna sampling, and dataset splits
- Optuna hyperparameter search budgeted at 8 hours (~72 trials)
- 999 permutations for spatial co-localization analyses

See [`docs/reproducibility.md`](docs/reproducibility.md) for full details.

---

## Citation

If you use MS-GNN in your research, please cite:

```bibtex
@article{palermo2026msgnn,
  title={Spatial graph learning reveals geometric immune evasion in HER2-enriched breast cancer},
  author={Palermo, Marcelo Benedeti and Vial Roehe, Adriana and Nunes dos Santos, Ra{\'\i}ssa and da Costa, Cristiano Andr{\'e}},
  journal={Nature Computational Science},
  year={2026},
  note={Manuscript submitted for review}
}
```

A permanent archive of this repository is available on Zenodo: [TODO: DOI once created].

---

## Contact

**Marcelo Benedeti Palermo** — First author
PhD, Applied Computing (Artificial Intelligence)
Postdoctoral Researcher, PPGCA/UNISINOS, Brazil
Email: mbpalermo@edu.unisinos.br

**Prof. Cristiano André da Costa** — Corresponding author (supervisor)
PPGCA/UNISINOS, Brazil
Email: cac@unisinos.br

---

## Acknowledgements

TCGA data were generated by the TCGA Research Network: https://www.cancer.gov/tcga.
Visium HD breast cancer data were provided by 10x Genomics under their open-data
policy.

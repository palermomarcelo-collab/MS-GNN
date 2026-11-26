# MS-GNN
Multimodal Spatial Graph Neural Network for spatial transcriptomics + histology integration in breast cancer

## License

This software is licensed under the **PolyForm Noncommercial License 1.0.0** 
(see [LICENSE](LICENSE)). You may use, modify, and distribute the software for 
any **noncommercial purpose**, including academic research, teaching, personal 
study, and government or non-profit use.

**Commercial use requires a separate license.** Contact the author at 
mbpalermo@edu.unisinos.br for licensing inquiries.

The software is also registered as copyright authorship at the Brazilian 
National Institute of Industrial Property (INPI): [TODO: registration number].

# MS-GNN: Multimodal Spatial Graph Neural Network

Multimodal spatial graph neural network for joint analysis of cellular morphology 
and spatial transcriptomics at single-cell resolution. Applied to HER2-enriched 
breast cancer to discover prognostic cellular niches and reveal geometric mechanisms 
of immune evasion.

**Companion paper**: "Spatial graph learning reveals geometric immune evasion in 
HER2-enriched breast cancer" (submitted to *Nature Computational Science*, 2026).

---

## Overview

MS-GNN is a two-stream graph autoencoder that integrates:
- **Morphology stream**: Graph Attention Network (GAT) on hematoxylin-and-eosin 
  (H&E) nuclear features (segmented via StarDist)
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

**Hardware**: Trained on [TODO: your hardware, e.g., Apple Silicon M3 Max GPU with MPS backend]. 
Expected runtime: ~8 hours for Optuna hyperparameter search, ~1 hour for final model training.

---

## Data

The method uses two publicly available datasets:

| Dataset | Source | Access |
|---|---|---|
| Visium HD breast cancer (training) | 10x Genomics | https://www.10xgenomics.com/datasets |
| TCGA-BRCA (validation) | UCSC Xena | https://xenabrowser.net/datapages/ |

See `docs/data_access.md` for detailed download and preprocessing instructions.

---

## Pipeline

Scripts are numbered in execution order. Run from the repository root:

```bash
# Phase 1 — Data preprocessing
python src/step_3_exploratory_spatial_analysis.py
python src/step_4_nuclei_segmentation.py
python src/step_5_graph_construction.py

# Phase 2 — Model architecture and training
python src/step_6_ms_gnn_architecture.py       # defines the model
python src/step_7_multimodal_alignment.py       # aligns morphology + transcriptomics
python src/step_8_model_training.py             # Optuna hyperparameter search (8h)

# Phase 3 — Downstream analyses
python src/step_9_niche_discovery.py            # Leiden clustering
python src/step_10_tcga_validation.py           # survival validation in TCGA-BRCA
python src/step_12_pam50_forest_plot.py         # PAM50-stratified analysis
python src/step_13_colocalization.py            # spatial co-localization metrics
python src/step_8i_lumb_her2_scout.py           # Luminal B HER2+ IHC validation

# Phase 4 — Figures
python figures/figure_1_msgnn_architecture_compose.py
python figures/figure_2_niche_discovery_compose.py
python figures/figure_3_tcga_survival_compose.py
python figures/figure_4_pam50_compose.py
python figures/figure_5_colocalization_compose.py
```

See `docs/pipeline_overview.md` for a detailed description of each step.

---

## Reproducibility

- Random seeds fixed at 42 for permutation tests, Optuna sampling, and dataset splits
- Optuna hyperparameter search budgeted at 8 hours (72 trials achieved in paper)
- 999 permutations for spatial co-localization analyses

See `docs/reproducibility.md` for hardware, timing, and version details.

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

A permanent archive of this repository is available on Zenodo: [TODO: DOI once created]

---

## License

This code is released under the **PolyForm Noncommercial License 1.0.0** 
(see `LICENSE` file). Use for academic research, teaching, and personal exploration 
is permitted. Commercial use requires a separate license — contact the corresponding 
author.

The software is also registered as copyright authorship at Brazil's National Institute 
of Industrial Property (INPI): [TODO: INPI registration number once completed].

---

## Contact

**Marcelo Benedeti Palermo**  
PhD, Applied Computing (Artificial Intelligence)  
Postdoctoral Researcher, PPGCA/UNISINOS, Brazil  
📧 mbpalermo@edu.unisinos.br

**Corresponding author (supervisor)**:  
**Prof. Cristiano André da Costa**, UNISINOS  
📧 cac@unisinos.br

---

## Acknowledgements

TCGA data were generated by the TCGA Research Network: https://www.cancer.gov/tcga. 
Visium HD breast cancer data were provided by 10x Genomics under their open data policy.

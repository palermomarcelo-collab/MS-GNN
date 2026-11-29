# MS-GNN pipeline overview

Scripts in `src/` are numbered in intended execution order. Scripts in `figures/`
and `supplementary/` are run after the main pipeline completes.

---

## Phase 1 — Data acquisition and preprocessing

| Script | Purpose |
|---|---|
| `step_1_download_visium_hd.py` | Download the 10x Genomics Visium HD breast cancer dataset |
| `step_2_structure_visium_hd.py` | Organize raw files into the expected directory structure |
| `step_3_exploratory_spatial_analysis.py` | QC and exploratory spatial statistics |
| `step_4_nuclei_segmentation.py` | StarDist 2D nuclei segmentation on H&E whole-slide image |
| `step_5_graph_construction.py` | Build K-nearest-neighbor (K=5) cellular adjacency graph |

## Phase 2 — Model architecture and multimodal alignment

| Script | Purpose |
|---|---|
| `step_6_ms_gnn_architecture.py` | Define MS-GNN two-stream GAT + MLP architecture |
| `step_7_multimodal_alignment.py` | Align morphology features with Visium HD transcriptomics |

## Phase 3 — Training with Optuna hyperparameter search

| Script | Purpose |
|---|---|
| `step_8_model_training_Time_Boxed_Option.py` | Self-supervised training with 8-hour Optuna budget (TPE sampler, median pruning). Produces the trained MS-GNN used for all downstream analyses. |

## Phase 4 — Niche discovery and TCGA-BRCA validation

| Script | Purpose |
|---|---|
| `step_9_niche_discovery_high_contrast.py` | Leiden clustering (res=0.5, k=15) of MS-GNN embeddings; 18 niches retained after micro-cluster filtering |
| `step_10_tcga_validation_automated.py` | Score TCGA-BRCA patients on niche signatures; log-rank survival tests |

## Phase 5 — Statistical validation

| Script | Purpose |
|---|---|
| `step_8e_apply_fdr_to_ms_gnn.py` | Benjamini-Hochberg FDR correction across 18 niches |
| `step_8f_subtype_stratified_fdr.py` | BH-FDR across 20 niche × PAM50 subtype tests |
| `step_8g_cox_regression.py` | Cox proportional hazards regression, univariate + adjusted (age, stage, PAM50) |
| `step_8h_k_sensitivity.py` | Sensitivity analysis for Leiden k parameter (k ∈ {3,5,8,10,15,20,30}) |

## Phase 6 — Subtype-specific analyses

| Script | Purpose |
|---|---|
| `step_12a_PAM_Verification.py` | Verify PAM50 classification of Visium HD sample |
| `step_12b_PAM_Integration.py` | Integrate PAM50 subtype calls with TCGA cohort |
| `step_12c_PAM50_Forest_Plot.py` | Forest plot of niche × PAM50 subtype survival associations |
| `step_8i_lumb_her2_scout.py` | Luminal B HER2+ IHC subgroup validation (St. Gallen surrogate) |

## Phase 7 — Niche remap and spatial co-localization

| Script | Purpose |
|---|---|
| `step_13a_remap_niches_v2.py` | Final niche label remap and visualization |
| `step_13b_PAM50_Colocalization.py` | Ripley's L, KNN distance, edge enrichment (999 permutations) |

## Phase 8 — Multimodal integration ablation study

| Script | Purpose |
|---|---|
| `step_8b_ablation_transcriptomics_only.py` | Train transcriptomics-only baseline (matched architecture, 8h Optuna) |
| `step_8c_ablation_compare.py` | Compare MS-GNN vs baseline: Moran's I, ARI, silhouette |
| `step_8d_ablation_tcga_baseline.py` | TCGA-BRCA survival analysis of baseline clusters |

## Phase 9 — Figures

| Script | Purpose |
|---|---|
| `figures_compose_all.py` | Batch composition of all main-text figures |
| `figure_1_msgnn_architecture_compose.py` | Fig. 1 — Architecture schematic |
| `figure_2_compose.py` | Fig. 2 — Niche discovery (UMAP, spatial map, dot plot) |
| `figure_3_compose.py` | Fig. 3 — TCGA survival Kaplan-Meier curves |
| `figure_4_compose.py` | Fig. 4 — PAM50 forest plot + spatial context |
| `figure_5_colocalization_compose.py` | Fig. 5 — Spatial co-localization metrics |
| `figure_regenerate_niche_panels_18niches.py` | Utility to regenerate 18-niche panels |
| `figure_regenerate_niche_spatial_map.py` | Utility to regenerate spatial maps |

## Phase 10 — Supplementary Information

| Script | Purpose |
|---|---|
| `supp_figure_S1_generate.py` | Supplementary Fig. S1 (PAM50 IHC-surrogate classification) |
| `supplementary_table_S2_generate.py` | Supplementary Table S2 (hyperparameter search space) |
| `supplementary_table_S3_generate.py` | Supplementary Table S3 (transcriptomics-only baseline TCGA results) |

---

## Helper utilities (`utils/`)

| Script | Purpose |
|---|---|
| `extract_mse.py` | Extract reconstruction MSE from trained model |
| `extract_pixel_scale.py` | Derive µm-per-pixel scale from Visium HD scalefactors |
| `query_optuna.py` | Query the Optuna study database for best trial, trial history, etc. |

---

## Expected outputs

Each phase produces intermediate artifacts (see individual script headers). Key
final outputs:

- Trained MS-GNN weights and 64-dim embeddings per cell
- 18-niche cluster assignments + spatial maps
- Per-niche gene signatures (top 50 differentially expressed genes)
- TCGA-BRCA survival analysis results (log-rank + Cox)
- Spatial co-localization statistics (Ripley's L, KNN, edge enrichment)
- Main-text figures (Figs. 1-5) and supplementary materials

# Reproducibility

## Random seeds

All stochastic steps use **seed = 42**:

- Permutation tests (Ripley's L, KNN distance, edge enrichment)
- Dataset train/validation splits
- Masked gene reconstruction (20% cells masked per iteration)
- Optuna sampling (Tree-structured Parzen Estimator with fixed seed)
- Leiden clustering

## Hardware used in the paper

- **GPU**: Apple Silicon M-series with Metal Performance Shaders (MPS) PyTorch backend
- **Alternative**: Any CUDA-capable GPU (requires `torch` with CUDA compiled)
- **RAM**: 32 GB minimum recommended (~24 GB peak during Optuna search)
- **Disk**: ~50 GB for Visium HD raw data + intermediate outputs

## Software versions

See [`requirements.txt`](../requirements.txt) for pinned minimum versions.

Key versions used in the paper:

| Package | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.x (MPS backend) |
| PyTorch Geometric | 2.3+ |
| Scanpy | 1.10 |
| Optuna | 3.x |
| lifelines | 0.27+ |
| StarDist | 0.8+ |

## Expected runtimes

| Phase | Approximate wall-clock time |
|---|---|
| Phase 1 (preprocessing + segmentation) | 1-2 hours (StarDist dominates) |
| Phase 3 (Optuna hyperparameter search) | **8 hours (time-boxed)** |
| Phase 3 (final retraining on full data) | ~1 hour |
| Phase 4-6 (niche discovery + TCGA validation + stats) | 30-60 minutes |
| Phase 7 (co-localization, 999 permutations) | ~2-3 hours |
| Phase 8 (ablation — includes re-running Optuna for baseline) | ~8 additional hours |
| Phase 9-10 (figures + supplementary) | 15-30 minutes |
| **Total (first-time full pipeline)** | **~20-24 hours** |

Subsequent reruns (with cached preprocessing) typically take <4 hours.

## Hyperparameter search space (Optuna)

| Hyperparameter | Range | Sampling |
|---|---|---|
| Hidden dimension | {32, 64, 128} | Discrete |
| Final embedding dimension | {16, 32, 64} | Discrete |
| Learning rate | [1e-4, 1e-2] | Log-uniform |
| Dropout | [0.2, 0.5] | Uniform |

Search budget: **8-hour wall-clock** with median pruning; 72 completed trials
in the paper's run. Best configuration: hidden=64, final=64, lr=8.7e-3,
dropout=0.234. Reconstruction MSE on masked cells: 0.0186.

## Permutation counts

| Analysis | Permutations |
|---|---|
| Ripley's L cross-function (Monte Carlo envelope) | 999 |
| KNN nearest-neighbor distance null | 999 |
| Cell-cell edge enrichment null | 1,000 |

## Known sources of variance

Even with fixed seeds, exact numerical reproducibility across different
hardware (Apple Silicon MPS vs CUDA, different GPU architectures) may show
small differences in the 3rd-4th decimal place of floating-point operations.
These do not affect downstream conclusions. The reported effect sizes,
p-values, and q-values in the paper are stable across reruns.

## Data provenance

See [`data_access.md`](data_access.md) for data sources and preprocessing steps.

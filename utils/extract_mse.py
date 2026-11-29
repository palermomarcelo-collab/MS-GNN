"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import optuna
study = optuna.load_study(study_name="ms_gnn_optimization",
                          storage="sqlite:////Volumes/PostDoc/optuna_study.db")
print(f"MS-GNN best MSE: {study.best_value:.4f}")
print(f"MS-GNN best params: {study.best_params}")
print(f"Number of trials: {len(study.trials)}")
"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import optuna

study = optuna.load_study(
    study_name="ms_gnn_optimization",
    storage="sqlite:////Volumes/PostDoc/optuna_study.db"
)

print(f"Total trials      : {len(study.trials)}")
completed = sum(1 for t in study.trials if t.state.name == "COMPLETE")
print(f"Completed trials  : {completed}")
print(f"Best MSE          : {study.best_value:.6f}")
print(f"Best params       : {study.best_params}")
print(f"Best trial number : {study.best_trial.number}")
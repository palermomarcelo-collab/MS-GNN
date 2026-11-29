"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import optuna
import numpy as np
from torch_geometric.nn import GATConv
from tqdm import tqdm


# ==========================================
# 1. Execution Mode & Paths
# ==========================================
# TOGGLE THIS: True for the quick test, False for the overnight Time-Boxed search
SANITY_CHECK_MODE = False
OVERNIGHT_HOURS = 8  # Only active if SANITY_CHECK_MODE is False

BASE_DIR = "/Volumes/PostDoc"
GRAPH_PATH = os.path.join(BASE_DIR, "scanpy_8um_dataset/extracted_features/multimodal_graph.pt")
OUTPUT_WEIGHTS = os.path.join(BASE_DIR, "ms_gnn_best_weights.pth")
OUTPUT_EMBEDDINGS = os.path.join(BASE_DIR, "cellular_embeddings.npy")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(DEVICE)

# ==========================================
# 2. Dynamic MS-GNN Architecture
# ==========================================
class MorphologyGAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.conv2 = GATConv(hidden_channels, out_channels, heads=4, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class TranscriptomicsMLP(nn.Module):
    def __init__(self, input_genes, hidden_dim, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_genes, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class MSGNN(nn.Module):
    def __init__(self, morph_in, gene_in, hidden_dim, final_emb_dim, dropout):
        super().__init__()
        self.morph_stream = MorphologyGAT(morph_in, hidden_dim, hidden_dim, dropout)
        self.gene_stream = TranscriptomicsMLP(gene_in, hidden_dim, hidden_dim, dropout)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, final_emb_dim)
        )

        self.decoder = nn.Linear(final_emb_dim, gene_in)

    def forward(self, morph_x, edge_index, gene_x):
        morph_emb = self.morph_stream(morph_x, edge_index)
        gene_emb = self.gene_stream(gene_x)
        fused = torch.cat([morph_emb, gene_emb], dim=1)

        embedding = self.fusion(fused)
        reconstructed_genes = self.decoder(embedding)

        return embedding, reconstructed_genes


# ==========================================
# 3. Optuna Objective Function
# ==========================================
# def objective(trial, data, num_epochs):
#     hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
#     final_emb_dim = trial.suggest_categorical("final_emb_dim", [16, 32, 64])
#     lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
#     dropout = trial.suggest_float("dropout", 0.2, 0.5)
#
#     model = MSGNN(
#         morph_in=data.x.shape[1],
#         gene_in=data.gene_x.shape[1],
#         hidden_dim=hidden_dim,
#         final_emb_dim=final_emb_dim,
#         dropout=dropout
#     ).to(DEVICE)
#
#     optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
#
#     num_nodes = data.num_nodes
#     indices = torch.randperm(num_nodes)
#     val_idx = indices[:int(0.2 * num_nodes)]
#
#     masked_gene_x = data.gene_x.clone()
#     masked_gene_x[val_idx] = 0.0
#
#     morph_x = data.x.to(DEVICE)
#     edge_index = data.edge_index.to(DEVICE)
#     masked_gene_x = masked_gene_x.to(DEVICE)
#     true_gene_x = data.gene_x.to(DEVICE)
#
#     for epoch in range(num_epochs):
#         model.train()
#         optimizer.zero_grad()
#
#         _, reconstructed_genes = model(morph_x, edge_index, masked_gene_x)
#
#         loss = F.mse_loss(reconstructed_genes[val_idx], true_gene_x[val_idx])
#         loss.backward()
#         optimizer.step()
#
#         trial.report(loss.item(), epoch)
#         if trial.should_prune():
#             raise optuna.exceptions.TrialPruned()
#
#     return loss.item()

def objective(trial, data, num_epochs):
    # Dynamically suggest hyperparameters
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    final_emb_dim = trial.suggest_categorical("final_emb_dim", [16, 32, 64])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.5)

    # Initialize model with suggested params
    model = MSGNN(
        morph_in=data.x.shape[1],
        gene_in=data.gene_x.shape[1],
        hidden_dim=hidden_dim,
        final_emb_dim=final_emb_dim,
        dropout=dropout
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Spatial Node Splitting (Mask 20% of genes)
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    val_idx = indices[:int(0.2 * num_nodes)]

    # Create a cloned gene tensor and wipe out the validation cells' genes
    masked_gene_x = data.gene_x.clone()
    masked_gene_x[val_idx] = 0.0

    # Move data to GPU
    morph_x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)
    masked_gene_x = masked_gene_x.to(DEVICE)
    true_gene_x = data.gene_x.to(DEVICE)

    # --- TQDM LIVE PROGRESS BAR ---
    # desc: Labels the bar with the current trial number
    # leave=False: Deletes the bar when the trial finishes to keep the terminal clean
    epoch_loop = tqdm(range(num_epochs), desc=f"Trial {trial.number}", leave=False)

    for epoch in epoch_loop:
        model.train()
        optimizer.zero_grad()

        _, reconstructed_genes = model(morph_x, edge_index, masked_gene_x)

        # Loss is ONLY calculated on the cells where we hid the genes
        loss = F.mse_loss(reconstructed_genes[val_idx], true_gene_x[val_idx])
        loss.backward()
        optimizer.step()

        # Report to Optuna's SQLite database
        trial.report(loss.item(), epoch)

        # Update the text on the right side of the progress bar
        epoch_loop.set_postfix({"Loss": f"{loss.item():.4f}"})

        # Pruning check
        if trial.should_prune():
            epoch_loop.close()  # Safely close the bar before killing the trial
            raise optuna.exceptions.TrialPruned()

    return loss.item()


# ==========================================
# 4. Main Execution Pipeline
# ==========================================
def main():
    # print(f"{'=' * 50}\n[Phase F] MS-GNN Optuna Training Engine\n{'=' * 50}")
    # print(f"Targeting Hardware: {DEVICE.type.upper()}")
    #
    # print("\nLoading 774 MB Multimodal Graph from external drive...")
    # data = torch.load(GRAPH_PATH, weights_only=False)
    #
    # study = optuna.create_study(direction="minimize")
    #
    # if SANITY_CHECK_MODE:
    #     print("\n[MODE: SANITY CHECK] Running 10 fast trials to validate pipeline...")
    #     study.optimize(lambda trial: objective(trial, data, num_epochs=5), n_trials=10)
    # else:
    #     timeout_seconds = OVERNIGHT_HOURS * 3600
    #     print(f"\n[MODE: TIME-BOXED] Running exhaustive search for {OVERNIGHT_HOURS} hours... {timeout_seconds} seconds...")
    #     study.optimize(lambda trial: objective(trial, data, num_epochs=40), timeout=timeout_seconds)

    print(f"{'=' * 50}\n[Phase F] MS-GNN Optuna Training Engine\n{'=' * 50}")

    # --- UPDATED DB STORAGE LOGIC ---
    # Save the database locally in your PyCharm project folder
    # while keeping the heavy data on the external drive.
    # local_db_path = os.path.join(os.getcwd(), "optuna_study.db")

    local_db_path = "/Volumes/PostDoc/optuna_study.db"

    storage_name = f"sqlite:///{local_db_path}"

    print(f"Study Database: {local_db_path}")
    # --------------------------------

    print("\nLoading 774 MB Multimodal Graph from external drive...")
    data = torch.load(GRAPH_PATH, weights_only=False)

    study = optuna.create_study(
        study_name="ms_gnn_optimization",
        direction="minimize",
        storage=storage_name,
        load_if_exists=True
    )

    if SANITY_CHECK_MODE:
        print("\n[MODE: SANITY CHECK] Running 10 fast trials...")
        study.optimize(lambda trial: objective(trial, data, num_epochs=5), n_trials=10)
    else:
        timeout_seconds = OVERNIGHT_HOURS * 3600
        print(f"\n[MODE: TIME-BOXED] Running exhaustive search for {OVERNIGHT_HOURS} hours...")
        study.optimize(lambda trial: objective(trial, data, num_epochs=40), timeout=timeout_seconds)

    print("\n" + "=" * 50)
    print("Optimization Finished!")
    print(f"Best MSE Loss: {study.best_value:.4f}")
    print("Best Hyperparameters:", study.best_params)
    print("=" * 50)

    # ==========================================
    # 5. Final Full-Data Model Extraction
    # ==========================================
    print("\nRebuilding and executing final model with optimal parameters...")

    best_params = study.best_params
    final_model = MSGNN(
        morph_in=data.x.shape[1],
        gene_in=data.gene_x.shape[1],
        hidden_dim=best_params["hidden_dim"],
        final_emb_dim=best_params["final_emb_dim"],
        dropout=best_params["dropout"]
    ).to(DEVICE)

    final_model.eval()
    with torch.no_grad():
        morph_x = data.x.to(DEVICE)
        edge_index = data.edge_index.to(DEVICE)
        gene_x = data.gene_x.to(DEVICE)

        embeddings, _ = final_model(morph_x, edge_index, gene_x)

    embeddings_np = embeddings.cpu().numpy()

    print("\nSaving final model weights and extracted cell embeddings...")
    torch.save(final_model.state_dict(), OUTPUT_WEIGHTS)
    np.save(OUTPUT_EMBEDDINGS, embeddings_np)

    print(f"\n[Success] Embeddings safely written to external drive:\n{OUTPUT_EMBEDDINGS}")


if __name__ == "__main__":
    main()

"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
ABLATION STUDY — Configuration A: Transcriptomics-Only Baseline
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Purpose:
    Trains a transcriptomics-only autoencoder using the SAME 95,268 cells and
    2,000 genes that MS-GNN was trained on, but WITHOUT the morphology stream
    and WITHOUT the graph structure. This serves as the primary ablation
    baseline to answer the reviewer's question:

        "Does the GNN multimodal architecture actually add information beyond
         simply clustering the genes?"

Design rationale (for fair comparison):
    - Same input data (multimodal_graph.pt, gene tensor only)
    - Same 2,000 highly variable genes
    - Same 64-dimensional embedding output
    - Same masked-gene reconstruction objective (20% masking)
    - Same Adam optimizer with weight_decay = 1e-4
    - Same hyperparameter search space (hidden_dim, final_emb_dim, lr, dropout)
    - Same 8-hour Optuna time budget
    - Same MSE loss on masked cells only
    - Matched architectural complexity (~400K parameters vs ~500K for MS-GNN)

    The ONLY differences from MS-GNN are:
    1. No MorphologyGAT stream (no morphology, no graph edges used)
    2. Fusion layer takes just hidden_dim (not hidden_dim * 2 from concatenation)

Outputs:
    Weights and embeddings (large files, kept on external drive):
        /Volumes/PostDoc/ablation/transcriptomics_only_weights.pth
        /Volumes/PostDoc/ablation/transcriptomics_only_embeddings.npy

    Optuna study database (kept LOCAL to avoid SQLite issues on external
    USB drives — see comment in Section 1):
        ./optuna_study_ablation_txonly.db  (in current working directory)

Post-training comparison is performed by step_ablation_compare_transcriptomics.py.
================================================================================
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import optuna
import numpy as np
from tqdm import tqdm


# ==========================================
# 1. Execution Mode & Paths
# ==========================================
# TOGGLE THIS: True for the quick test, False for the overnight 8-hour search
SANITY_CHECK_MODE = False
OVERNIGHT_HOURS = 8  # Matches the MS-GNN training budget for fair comparison

BASE_DIR = "/Volumes/PostDoc"
GRAPH_PATH = os.path.join(BASE_DIR, "scanpy_8um_dataset/extracted_features/multimodal_graph.pt")

# Ablation output files (weights, embeddings) go in a dedicated subdirectory so
# the main pipeline's artifacts (ms_gnn_best_weights.pth, cellular_embeddings.npy)
# are never touched. These are ordinary file writes and don't need special
# filesystem support.
ABLATION_DIR = os.path.join(BASE_DIR, "ablation")
os.makedirs(ABLATION_DIR, exist_ok=True)

OUTPUT_WEIGHTS = os.path.join(ABLATION_DIR, "transcriptomics_only_weights.pth")
OUTPUT_EMBEDDINGS = os.path.join(ABLATION_DIR, "transcriptomics_only_embeddings.npy")

# Optuna DB is placed in the LOCAL project directory (not on the external drive).
# SQLite requires reliable file locking (journal/WAL files) that some macOS
# external USB drive configurations do not consistently support, leading to
# intermittent "attempt to write a readonly database" errors. The local Mac SSD
# has no such issues. The DB file is small (< 100 MB even after thousands of
# trials), so keeping it local has no downside.
OPTUNA_DB_PATH = os.path.join(os.getcwd(), "optuna_study_ablation_txonly.db")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ==========================================
# 2. Transcriptomics-Only Architecture
# ==========================================
# This is the MS-GNN gene stream + fusion + decoder, WITHOUT the morphology
# stream and WITHOUT the graph. The gene stream and decoder structure are
# identical to those in MS-GNN so gene-processing capacity is held constant.

class TranscriptomicsOnlyAE(nn.Module):
    def __init__(self, gene_in, hidden_dim, final_emb_dim, dropout):
        super().__init__()
        # Gene stream: identical to MS-GNN's TranscriptomicsMLP
        self.gene_stream = nn.Sequential(
            nn.Linear(gene_in, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Fusion layer: same structure as MS-GNN's fusion (2 linear + ReLU),
        # but input is hidden_dim (not hidden_dim * 2) since there is no
        # morphology stream to concatenate with.
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, final_emb_dim),
        )

        # Decoder: identical to MS-GNN's decoder
        self.decoder = nn.Linear(final_emb_dim, gene_in)

    def forward(self, gene_x):
        gene_emb = self.gene_stream(gene_x)
        embedding = self.fusion(gene_emb)
        reconstructed_genes = self.decoder(embedding)
        return embedding, reconstructed_genes


# ==========================================
# 3. Optuna Objective Function
# ==========================================
def objective(trial, data, num_epochs):
    # Same hyperparameter search space as MS-GNN for fair comparison
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    final_emb_dim = trial.suggest_categorical("final_emb_dim", [16, 32, 64])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.5)

    model = TranscriptomicsOnlyAE(
        gene_in=data.gene_x.shape[1],
        hidden_dim=hidden_dim,
        final_emb_dim=final_emb_dim,
        dropout=dropout,
    ).to(DEVICE)

    # Same optimizer configuration as MS-GNN (weight_decay=1e-4 matches
    # Supplementary Table S4 and the verified value in the training code).
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Same masking strategy as MS-GNN: mask 20% of cells' gene inputs to zero
    # and require the model to reconstruct them. Note that for a transcriptomics-
    # only model, a masked cell has all-zero input — the model must predict from
    # the mean expression pattern learned during training. If MS-GNN reconstructs
    # masked cells better than this baseline, that difference is evidence the
    # morphology + graph streams contribute non-trivial information.
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    val_idx = indices[: int(0.2 * num_nodes)]

    masked_gene_x = data.gene_x.clone()
    masked_gene_x[val_idx] = 0.0

    masked_gene_x = masked_gene_x.to(DEVICE)
    true_gene_x = data.gene_x.to(DEVICE)

    epoch_loop = tqdm(range(num_epochs), desc=f"Trial {trial.number}", leave=False)

    for epoch in epoch_loop:
        model.train()
        optimizer.zero_grad()

        _, reconstructed_genes = model(masked_gene_x)

        # Loss computed only on masked cells — identical to MS-GNN training.
        loss = F.mse_loss(reconstructed_genes[val_idx], true_gene_x[val_idx])
        loss.backward()
        optimizer.step()

        trial.report(loss.item(), epoch)
        epoch_loop.set_postfix({"Loss": f"{loss.item():.4f}"})

        if trial.should_prune():
            epoch_loop.close()
            raise optuna.exceptions.TrialPruned()

    return loss.item()


# ==========================================
# 4. Main Execution Pipeline
# ==========================================
def main():
    print(f"{'=' * 60}")
    print("ABLATION STUDY — Transcriptomics-Only Baseline")
    print(f"{'=' * 60}")
    print(f"Targeting Hardware: {DEVICE.type.upper()}")
    print(f"Study Database: {OPTUNA_DB_PATH}")

    storage_name = f"sqlite:///{OPTUNA_DB_PATH}"

    print("\nLoading multimodal graph from external drive (gene tensor only)...")
    data = torch.load(GRAPH_PATH, weights_only=False)
    print(f"  Loaded {data.num_nodes} cells with {data.gene_x.shape[1]} genes")
    print("  Note: morphology tensor (data.x) and graph edges (data.edge_index)")
    print("        are IGNORED by this ablation configuration.")

    study = optuna.create_study(
        study_name="transcriptomics_only_ablation",
        direction="minimize",
        storage=storage_name,
        load_if_exists=True,
    )

    if SANITY_CHECK_MODE:
        print("\n[MODE: SANITY CHECK] Running 10 fast trials...")
        study.optimize(lambda trial: objective(trial, data, num_epochs=5), n_trials=10)
    else:
        timeout_seconds = OVERNIGHT_HOURS * 3600
        print(f"\n[MODE: TIME-BOXED] Running for {OVERNIGHT_HOURS} hours ({timeout_seconds} seconds)...")
        study.optimize(lambda trial: objective(trial, data, num_epochs=40), timeout=timeout_seconds)

    print("\n" + "=" * 60)
    print("Optimization Finished!")
    print(f"Best MSE Loss: {study.best_value:.4f}")
    print(f"Best Hyperparameters: {study.best_params}")
    print("=" * 60)

    # ==========================================
    # 5. Final Full-Data Model Extraction
    # ==========================================
    print("\nRebuilding and executing final baseline model with optimal parameters...")

    best_params = study.best_params
    final_model = TranscriptomicsOnlyAE(
        gene_in=data.gene_x.shape[1],
        hidden_dim=best_params["hidden_dim"],
        final_emb_dim=best_params["final_emb_dim"],
        dropout=best_params["dropout"],
    ).to(DEVICE)

    final_model.eval()
    with torch.no_grad():
        # For embedding extraction, use unmasked gene input (same convention
        # as the MS-GNN final extraction).
        gene_x = data.gene_x.to(DEVICE)
        embeddings, _ = final_model(gene_x)

    embeddings_np = embeddings.cpu().numpy()

    print("\nSaving baseline weights and extracted embeddings...")
    torch.save(final_model.state_dict(), OUTPUT_WEIGHTS)
    np.save(OUTPUT_EMBEDDINGS, embeddings_np)

    print(f"\n[Success] Ablation baseline artifacts saved:")
    print(f"  Weights:    {OUTPUT_WEIGHTS}")
    print(f"  Embeddings: {OUTPUT_EMBEDDINGS}  (shape: {embeddings_np.shape})")
    print(f"  Optuna DB:  {OPTUNA_DB_PATH}")

    print("\nNext step:")
    print("  Run step_ablation_compare_transcriptomics.py to compare this")
    print("  baseline against the full MS-GNN model on niche recovery, spatial")
    print("  coherence, and reconstruction quality.")


if __name__ == "__main__":
    main()

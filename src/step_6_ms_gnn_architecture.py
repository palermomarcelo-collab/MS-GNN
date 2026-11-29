"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


# ==========================================
# 1. The Morphology Stream (Graph Attention)
# ==========================================
class MorphologyGAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # Graph Attention Networks (GATs) weigh the importance of neighboring cells
        # heads=4 means multi-head attention (learning 4 different types of spatial relationships)
        self.conv1 = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.conv2 = GATConv(hidden_channels, out_channels, heads=4, concat=False)

    def forward(self, x, edge_index):
        # x: Node feature matrix, edge_index: Graph connectivity
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.4, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ==========================================
# 2. The Transcriptomics Stream (MLP)
# ==========================================
class TranscriptomicsMLP(nn.Module):
    def __init__(self, input_genes, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_genes, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim * 2, out_dim)
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 3. The Multimodal Fusion Network
# ==========================================
class MSGNN(nn.Module):
    def __init__(self, morph_in, gene_in, hidden_dim, final_emb_dim):
        super().__init__()
        self.morph_stream = MorphologyGAT(morph_in, hidden_dim, hidden_dim)
        self.gene_stream = TranscriptomicsMLP(gene_in, hidden_dim, hidden_dim)

        # Fuses the spatial embeddings and gene embeddings
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, final_emb_dim)
        )

    def forward(self, morph_x, edge_index, gene_x):
        # Pass inputs through their respective streams
        morph_emb = self.morph_stream(morph_x, edge_index)
        gene_emb = self.gene_stream(gene_x)

        # Concatenate the learned features along the feature dimension
        fused = torch.cat([morph_emb, gene_emb], dim=1)

        # Final prediction/embedding layer
        out = self.fusion(fused)
        return out


# ==========================================
# 4. Hardware Verification Test
# ==========================================
def main():
    print(f"{'=' * 50}\n[Phase E] MS-GNN Architecture Initialization\n{'=' * 50}")

    # Force PyTorch onto the Mac's GPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Targeting Hardware: {device.type.upper()}")

    # Define model hyperparameters
    NUM_MORPH_FEATURES = 9  # area, eccentricity, solidity, intensity(RGB max/mean)
    NUM_GENES = 2000  # The top highly variable genes we isolated in Phase D
    HIDDEN_DIM = 64
    FINAL_EMB_DIM = 32  # The size of the output vector representing the local niche

    print("\nInitializing MS-GNN Model...")
    model = MSGNN(
        morph_in=NUM_MORPH_FEATURES,
        gene_in=NUM_GENES,
        hidden_dim=HIDDEN_DIM,
        final_emb_dim=FINAL_EMB_DIM
    ).to(device)  # Move entire model to GPU

    # Print the model layout
    print(model)

    print("\nSimulating a forward pass with dummy tensors on the GPU...")
    start_time = time.time()

    # Generate fake data to mimic a batch of 100 cells to test the Metal backend
    dummy_morph_x = torch.randn(100, NUM_MORPH_FEATURES).to(device)
    # Simulate random KNN edges connecting the 100 cells
    dummy_edge_index = torch.randint(0, 100, (2, 300)).to(device)
    dummy_gene_x = torch.randn(100, NUM_GENES).to(device)

    # Execute the forward pass
    output = model(dummy_morph_x, dummy_edge_index, dummy_gene_x)

    elapsed = time.time() - start_time
    print(f"\n[Success] Forward pass completed in {elapsed:.4f} seconds.")
    print(f"Output tensor shape: {output.shape} (Expected: [100 cells, {FINAL_EMB_DIM} features])")


if __name__ == "__main__":
    main()
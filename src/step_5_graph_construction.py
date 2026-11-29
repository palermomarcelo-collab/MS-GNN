"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import time
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.nn import knn_graph

# 1. Define Paths
input_features_path = "/volumes/PostDoc/scanpy_8um_dataset/extracted_features/cellular_nodes.parquet"
output_graph_path = "/volumes/PostDoc/scanpy_8um_dataset/extracted_features/cellular_graph.pt"


def main():
    start_time = time.time()
    print(f"{'=' * 50}\n[Phase C] Cell-Node Graph Topology Construction\n{'=' * 50}")

    # 2. Load the Cellular Nodes
    print("\nLoading extracted cellular nodes...")
    df_nodes = pd.read_parquet(input_features_path)
    print(f"Loaded {len(df_nodes)} individual cells.")

    # 3. Prepare Node Attributes (x)
    print("\nFormatting and scaling node feature matrix...")
    feature_cols = [
        'area', 'eccentricity', 'solidity',
        'intensity_mean-0', 'intensity_mean-1', 'intensity_mean-2',
        'intensity_max-0', 'intensity_max-1', 'intensity_max-2'
    ]
    df_features = df_nodes[feature_cols]
    df_features = (df_features - df_features.mean()) / df_features.std()

    # Kept on CPU for torch-cluster compatibility
    x = torch.tensor(df_features.values, dtype=torch.float)

    # 4. Prepare Spatial Coordinates (pos)
    print("Extracting physical spatial coordinates...")
    pos = torch.tensor(df_nodes[['x_coord', 'y_coord']].values, dtype=torch.float)

    # 5. Compute the Edges (edge_index) using K-Nearest Neighbors
    K = 5
    print(f"\nComputing spatial adjacency matrix (KNN, k={K}) on CPU...")
    # torch-cluster will successfully calculate this now
    edge_index = knn_graph(pos, k=K, loop=False)

    # 6. Construct the PyTorch Geometric Data Object
    print("\nConstructing unified PyTorch Geometric graph...")
    data = Data(x=x, edge_index=edge_index, pos=pos)

    print(f"Graph properties: {data}")
    print(f"Total Edges (Interactions): {data.num_edges}")

    # 7. Save the Graph
    print(f"\nSaving graph topology to {output_graph_path}...")
    torch.save(data, output_graph_path)

    total_time = time.time() - start_time
    print(f"\n[Success] Graph construction complete in {total_time:.2f} seconds.")


if __name__ == "__main__":
    main()
"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""
import time
import os
import pandas as pd
import numpy as np
import torch
import scanpy as sc
from scipy.spatial import KDTree
from torch_geometric.data import Data

# 1. Define Paths
dataset_dir = "/volumes/PostDoc/scanpy_8um_dataset"
spatial_dir = f"{dataset_dir}/spatial"
input_graph_path = f"{dataset_dir}/extracted_features/cellular_graph.pt"
input_nodes_path = f"{dataset_dir}/extracted_features/cellular_nodes.parquet"
output_multimodal_graph = f"{dataset_dir}/extracted_features/multimodal_graph.pt"


def main():
    start_time = time.time()
    print(f"{'=' * 50}\n[Phase E] Multimodal Alignment (KDTree)\n{'=' * 50}")

    # 2. Re-load and Prep the Transcriptomic Data (Phase B logic)
    print("\nLoading and normalizing Visium HD transcriptomics...")
    sc.settings.verbosity = 0  # Keep console clean
    adata = sc.read_10x_h5(f"{dataset_dir}/filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()

    # Attach spatial coordinates and filter to tissue only
    positions = pd.read_parquet(f"{spatial_dir}/tissue_positions.parquet")
    positions.set_index("barcode", inplace=True)
    adata.obs = adata.obs.join(positions, how="left")
    adata = adata[adata.obs["in_tissue"] == 1].copy()

    # Store the 8um bin physical coordinates
    bin_coords = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()

    # Standardize gene expression and isolate the top 2000 Highly Variable Genes
    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=2000)

    # Save the HVG list for cross-sample inference (Sample 2 validation)
    hvg_list_path = f"{dataset_dir}/hvg_genes_2000.txt"
    hvg_genes = adata.var_names[adata.var.highly_variable].tolist()
    with open(hvg_list_path, "w") as f:
        for gene in hvg_genes:
            f.write(gene + "\n")
    print(f"Saved {len(hvg_genes)} HVG names to {hvg_list_path}")



    # Filter the matrix to only the 2000 HVGs to match your MS-GNN architecture
    adata = adata[:, adata.var.highly_variable].copy()

    # Convert sparse matrix to dense NumPy array for PyTorch
    gene_matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    print(f"Transcriptomic matrix shape: {gene_matrix.shape} (Bins, Genes)")

    # 3. Load the Morphological Cell Graph
    print("\nLoading cellular graph topology and nodes...")
    cellular_graph = torch.load(input_graph_path, weights_only=False)
    df_nodes = pd.read_parquet(input_nodes_path)

    # Extract the physical coordinates of the segmented nuclei
    cell_coords = df_nodes[['x_coord', 'y_coord']].values

    # 4. KDTree Spatial Mapping
    print("\nBuilding KDTree and mapping cells to nearest transcriptomic bins...")
    # Build the tree using the Visium bin coordinates
    tree = KDTree(bin_coords)

    # Query the tree using the StarDist cell coordinates
    # Returns the distance to the nearest bin, and the index of that bin in the adata object
    distances, nearest_bin_indices = tree.query(cell_coords)

    print(f"Average distance from cell centroid to bin centroid: {np.mean(distances):.2f} pixels")

    # 5. Construct the Fused Tensor
    print("\nExtracting aligned gene vectors...")
    # Index the gene_matrix using the mapping results to assign the right genes to the right cells
    aligned_gene_features = gene_matrix[nearest_bin_indices]

    # Convert to PyTorch tensor
    gene_x_tensor = torch.tensor(aligned_gene_features, dtype=torch.float)

    # 6. Save the Multimodal Graph
    print("Fusing datastreams into final MS-GNN graph object...")
    # Inject the aligned gene tensor into the existing graph object
    cellular_graph.gene_x = gene_x_tensor

    print(f"\nFinal Multimodal Graph Properties:\n{cellular_graph}")
    print(f"- Morphology Nodes (x): {cellular_graph.x.shape}")
    print(f"- Transcriptomic Nodes (gene_x): {cellular_graph.gene_x.shape}")
    print(f"- Edges (edge_index): {cellular_graph.edge_index.shape}")

    torch.save(cellular_graph, output_multimodal_graph)

    total_time = time.time() - start_time
    print(f"\n[Success] Multimodal alignment complete in {total_time:.2f} seconds.")
    print(f"Data is fully prepared for MS-GNN training at: {output_multimodal_graph}")


if __name__ == "__main__":
    main()
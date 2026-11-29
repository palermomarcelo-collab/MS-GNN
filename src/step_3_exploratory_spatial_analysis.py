"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br

"""

import scanpy as sc
import squidpy as sq
import pandas as pd
import json
import matplotlib.image as mpimg
import time

# Enable Scanpy's internal progress logging
sc.settings.verbosity = 3

TOTAL_STEPS = 7



def print_progress(step, message, start_time):
    percent = int((step / TOTAL_STEPS) * 100)
    elapsed = time.time() - start_time
    print(f"\n{'=' * 50}")
    print(f"[{percent}%] STEP {step}/{TOTAL_STEPS}: {message}")
    print(f"Elapsed Time: {elapsed:.2f} seconds")
    print(f"{'=' * 50}\n")


def main():
    start_time = time.time()

    # STEP 1: Define Paths
    print_progress(1, "Initializing paths...", start_time)
    dataset_dir = "/volumes/PostDoc/scanpy_8um_dataset"
    h5_path = f"{dataset_dir}/filtered_feature_bc_matrix.h5"
    spatial_dir = f"{dataset_dir}/spatial"
    parquet_path = f"{spatial_dir}/tissue_positions.parquet"
    image_path = f"{spatial_dir}/tissue_hires_image.png"
    scalefactors_path = f"{spatial_dir}/scalefactors_json.json"

    # STEP 2: Load the Gene Expression Matrix
    print_progress(2, "Loading HDF5 matrix...", start_time)
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    # STEP 3: Load and Align Spatial Coordinates
    print_progress(3, "Mapping spatial coordinates...", start_time)
    positions = pd.read_parquet(parquet_path)
    positions.set_index("barcode", inplace=True)

    adata.obs = adata.obs.join(positions, how="left")
    adata = adata[adata.obs["in_tissue"] == 1].copy()
    adata.obsm["spatial"] = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()

    # STEP 4: Embed Image and Scale Factors
    print_progress(4, "Embedding images and scale factors...", start_time)
    with open(scalefactors_path, "r") as f:
        scalefactors = json.load(f)

    image = mpimg.imread(image_path)
    library_id = "Visium_HD_Breast_Cancer"

    adata.uns["spatial"] = {
        library_id: {
            "images": {"hires": image},
            "scalefactors": scalefactors,
            "metadata": {"chemistry_description": "Visium HD"}
        }
    }

    # STEP 5: Preprocessing & Dimensionality Reduction
    print_progress(5, "Running preprocessing and UMAP (This may take a few minutes)...", start_time)
    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=2000)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)

    # STEP 6: Spatial Autocorrelation (Moran's I)
    print_progress(6, "Calculating spatial neighborhood graph & Moran's I (Computationally heavy)...", start_time)
    sq.gr.spatial_neighbors(adata)

    top_hvg = adata.var_names[adata.var.highly_variable][:50]

    # This is the function that requires the __main__ block
    sq.gr.spatial_autocorr(
        adata,
        mode="moran",
        genes=top_hvg,
        n_perms=100,
        n_jobs=-1  # Uses all available CPU cores securely now
    )

    print("\nTop spatially variable genes:")
    print(adata.uns["moranI"].head())

    # STEP 7: Visualization
    print_progress(7, "Generating spatial plots...", start_time)
    top_genes = adata.uns["moranI"].index[:2].tolist()
    # sc.pl.spatial(
    #     adata,
    #     color=top_genes,
    #     library_id=library_id,
    #     spot_size=8,
    #     title=[f"Spatial expression: {gene}" for gene in top_genes]
    # )
    sc.pl.spatial(
        adata,
        color=top_genes,
        library_id=library_id,
        spot_size=150,
        alpha=0.6,
        title=[f"Spatial expression: {gene}" for gene in top_genes]
    )


    total_time = time.time() - start_time
    print(f"\n[100%] Script completed successfully in {total_time:.2f} seconds.")


# This guard prevents child processes from infinitely executing the main logic
if __name__ == "__main__":
    main()
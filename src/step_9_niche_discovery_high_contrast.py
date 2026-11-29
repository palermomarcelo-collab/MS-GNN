"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sc.settings.verbosity = 3
# Updated to clear the warning
sc.set_figure_params(dpi=300, facecolor='white')

# ==========================================
# 1. Paths & Directories
# ==========================================
BASE_DIR = "/Volumes/PostDoc"
DATASET_DIR = os.path.join(BASE_DIR, "scanpy_8um_dataset")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "cellular_embeddings.npy")
NODES_PATH = os.path.join(DATASET_DIR, "extracted_features/cellular_nodes.parquet")
OUTPUT_DIR = os.path.join(BASE_DIR, "phase_g_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print(f"{'=' * 50}\n[Phase G] Spatial Niche Discovery\n{'=' * 50}")

    # ==========================================
    # 2. Load Data & Build Embedding AnnData
    # ==========================================
    print("Loading AI-generated cellular embeddings and spatial coordinates...")
    embeddings = np.load(EMBEDDINGS_PATH)
    df_nodes = pd.read_parquet(NODES_PATH)

    adata_latent = sc.AnnData(X=embeddings)
    adata_latent.obs_names = df_nodes.index.astype(str)
    adata_latent.obsm['spatial'] = df_nodes[['x_coord', 'y_coord']].to_numpy()

    # ==========================================
    # 3. Community Detection (Leiden Clustering)
    # ==========================================
    print("\nComputing neighborhood graph and Leiden clusters...")
    sc.pp.neighbors(adata_latent, n_neighbors=15, use_rep='X')
    sc.tl.umap(adata_latent)

    # Updated to use igraph to clear the warning and speed up processing
    sc.tl.leiden(
        adata_latent,
        resolution=0.5,
        key_added='spatial_niche',
        flavor='igraph',
        n_iterations=2,
        directed=False
    )

    n_niches = len(adata_latent.obs['spatial_niche'].unique())
    print(f"Discovered {n_niches} distinct spatial niches.")

    # ==========================================
    # 4. Save Visualizations (Light & Dark Modes)
    # ==========================================
    print("\nGenerating UMAP and Spatial Maps...")

    # 1. Standard UMAP
    sc.pl.umap(adata_latent, color='spatial_niche', show=False)
    plt.savefig(os.path.join(OUTPUT_DIR, "niche_umap.pdf"), bbox_inches='tight')
    plt.close()

    # ------------------------------------------
    # 2. LIGHT MODE Spatial Map (For Print Journals)
    # ------------------------------------------
    print("Generating Light-Mode Spatial Map...")
    plt.style.use('default')
    sc.set_figure_params(dpi=300, facecolor='white')

    fig_light, ax_light = plt.subplots(figsize=(10, 10))
    ax_light.set_facecolor('white')

    sc.pl.spatial(adata_latent,
                  color='spatial_niche',
                  spot_size=120,
                  alpha=1.0,
                  ax=ax_light,
                  title='Tumor Microenvironment Architecture (Light)',
                  show=False)

    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(OUTPUT_DIR, "niche_spatial_map_light.pdf"),
                facecolor='white', edgecolor='none', bbox_inches='tight')
    plt.close()

    # ------------------------------------------
    # 3. DARK MODE Spatial Map (For Presentations)
    # ------------------------------------------
    print("Generating Dark-Mode Spatial Map...")
    plt.style.use('dark_background')
    plt.rcParams.update({'figure.facecolor': 'black', 'axes.facecolor': 'black'})
    sc.set_figure_params(dpi=300, facecolor='black')

    fig_dark, ax_dark = plt.subplots(figsize=(10, 10))
    ax_dark.set_facecolor('black')

    sc.pl.spatial(adata_latent,
                  color='spatial_niche',
                  spot_size=120,
                  alpha=1.0,
                  ax=ax_dark,
                  title='Tumor Microenvironment Architecture (Dark)',
                  show=False)

    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(OUTPUT_DIR, "niche_spatial_map_dark.pdf"),
                facecolor='black', edgecolor='none', bbox_inches='tight')
    plt.close()

    # Reset to default white background for future plots in Phase G
    plt.style.use('default')
    plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    sc.set_figure_params(dpi=300, facecolor='white')

    # ==========================================
    # 5. Extract Gene Signatures for TCGA Validation
    # ==========================================
    print("\nLinking Niches back to raw transcriptomics to find Biomarkers...")

    raw_h5_path = os.path.join(DATASET_DIR, "filtered_feature_bc_matrix.h5")
    adata_rna = sc.read_10x_h5(raw_h5_path)
    adata_rna.var_names_make_unique()

    sc.pp.normalize_total(adata_rna, inplace=True)
    sc.pp.log1p(adata_rna)
    sc.pp.highly_variable_genes(adata_rna, flavor="seurat", n_top_genes=2000)
    adata_rna = adata_rna[:, adata_rna.var.highly_variable].copy()

    # Align barcode index
    spatial_dir = os.path.join(DATASET_DIR, "spatial")
    positions = pd.read_parquet(os.path.join(spatial_dir, "tissue_positions.parquet"))
    positions.set_index("barcode", inplace=True)
    positions = positions[positions['in_tissue'] == 1]

    common_barcodes = adata_rna.obs_names.intersection(positions.index)
    print(f"Successfully aligned {len(common_barcodes)} spatial bins.")

    adata_rna = adata_rna[common_barcodes].copy()
    positions = positions.loc[common_barcodes].copy()
    bin_coords = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()

    # Map Niches to RNA Bins
    tree = cKDTree(adata_latent.obsm['spatial'])
    _, nearest_cell_idx = tree.query(bin_coords)

    niche_labels = adata_latent.obs['spatial_niche'].values[nearest_cell_idx]
    adata_rna.obs['spatial_niche'] = pd.Categorical(niche_labels)

    # Filter out artifact "Micro-Niches"
    print("\nFiltering out micro-clusters (noise)...")
    niche_counts = adata_rna.obs['spatial_niche'].value_counts()
    valid_niches = niche_counts[niche_counts >= 10].index
    adata_rna = adata_rna[adata_rna.obs['spatial_niche'].isin(valid_niches)].copy()
    adata_rna.obs['spatial_niche'] = adata_rna.obs['spatial_niche'].cat.remove_unused_categories()
    print(f"Retained {len(valid_niches)} biologically viable Niches.")

    # Calculate Biomarkers (Ensuring n_genes is set to pull 50 for the detailed extraction)
    print("Calculating statistical significance of biomarkers for each Niche...")
    sc.tl.rank_genes_groups(adata_rna, 'spatial_niche', method='wilcoxon', n_genes=50)

    #sc.pl.rank_genes_groups_dotplot(adata_rna, n_genes=5, show=False)
    #plt.savefig(os.path.join(OUTPUT_DIR, "niche_biomarkers_dotplot.pdf"), bbox_inches='tight')
    #plt.close()

    import matplotlib as mpl

    # Bump global font size for the dotplot
    with mpl.rc_context({
        'font.size': 12,  # base font size (was ~10 default)
        'axes.labelsize': 12,  # axis labels
        'xtick.labelsize': 11,  # x-tick labels (gene names)
        'ytick.labelsize': 11,  # y-tick labels (niche IDs)
    }):
        sc.pl.rank_genes_groups_dotplot(adata_rna, n_genes=3, show=False)
        plt.savefig(os.path.join(OUTPUT_DIR, "niche_biomarkers_dotplot.pdf"),
                    bbox_inches='tight', dpi=600)
        plt.close()


    result = adata_rna.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    df_signatures = pd.DataFrame(
        {group + '_' + key[:1]: result[key][group]
         for group in groups for key in ['names', 'logfoldchanges', 'pvals_adj']}
    )
    df_signatures.to_csv(os.path.join(OUTPUT_DIR, "niche_gene_signatures.csv"), index=False)

    # ==========================================
    # 6. Detailed Gene Extraction (The Fix)
    # ==========================================
    print("\nExtracting detailed gene signatures for all niches...")

    gene_signatures_dict = {}
    for cluster in groups:
        gene_names = result['names'][cluster]
        pvals_adj = result['pvals_adj'][cluster]
        logfoldchanges = result['logfoldchanges'][cluster]

        gene_signatures_dict[f'Niche_{cluster}_Genes'] = gene_names
        gene_signatures_dict[f'Niche_{cluster}_Log2FC'] = logfoldchanges
        gene_signatures_dict[f'Niche_{cluster}_PvalAdj'] = pvals_adj

    signatures_df = pd.DataFrame(gene_signatures_dict)
    detailed_output_path = os.path.join(OUTPUT_DIR, "niche_gene_signatures_detailed.csv")
    signatures_df.to_csv(detailed_output_path, index=False)

    print(f"Successfully exported detailed niche gene names to: {detailed_output_path}")
    print(f"\n[Success] Phase G Complete. All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
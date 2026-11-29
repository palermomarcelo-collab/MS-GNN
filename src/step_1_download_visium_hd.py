"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import subprocess

# Define the target directory for your MS-GNN raw data
DOWNLOAD_DIR = "/volumes/PostDoc/visium_hd_breast_cancer"

# The complete dictionary of all Visium HD files for this dataset
DATASET_LINKS = {
    # 1. High-Resolution Microscope Image (Crucial for Phase C: Nuclei Segmentation)
    "tissue_image.tif": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_tissue_image.tif",

    # 2. Binned Outputs (Crucial for Phase E: Genomic Contextualization)
    "binned_outputs.tar.gz": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_binned_outputs.tar.gz",

    # 3. Spatial Alignment Data (Crucial for Cross-Scale Feature Mapping)
    "spatial.tar.gz": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_spatial.tar.gz",

    # 4. Supplemental & Exploratory Files
    "cloupe_008um.cloupe": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_cloupe_008um.cloupe",
    "feature_slice.h5": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_feature_slice.h5",
    "molecule_info.h5": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_molecule_info.h5",
    "metrics_summary.csv": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_metrics_summary.csv",
    "web_summary.html": "https://cf.10xgenomics.com/samples/spatial-exp/3.1.1/Visium_HD_Human_Breast_Cancer_Fresh_Frozen/Visium_HD_Human_Breast_Cancer_Fresh_Frozen_web_summary.html"
}


def download_with_curl(url, filename, output_dir):
    """Downloads a file using curl with resume capability."""
    filepath = os.path.join(output_dir, filename)

    print(f"Starting download: {filename}")

    # Construct the curl command:
    # -C - : allows resuming interrupted downloads
    # -L   : follows redirects
    # -#   : displays a simple progress bar
    # -o   : specifies the output file path
    curl_command = ["curl", "-C", "-", "-L", "-#", url, "-o", filepath]

    try:
        subprocess.run(curl_command, check=True)
        print(f"\nSuccessfully downloaded: {filename}\n")
    except subprocess.CalledProcessError as e:
        print(f"\nError downloading {filename}. Curl exited with status {e.returncode}.\n")


def main():
    # Create the destination directory if it doesn't exist
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR)
        print(f"Created directory: {DOWNLOAD_DIR}\n")

    # Iterate through the dictionary and download each file
    for filename, url in DATASET_LINKS.items():
        download_with_curl(url, filename, DOWNLOAD_DIR)


if __name__ == "__main__":
    main()
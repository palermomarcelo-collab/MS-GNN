"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import tarfile
import shutil

# Define paths
DOWNLOAD_DIR = "/volumes/PostDoc/visium_hd_breast_cancer"
BINNED_TAR = os.path.join(DOWNLOAD_DIR, "binned_outputs.tar.gz")
SPATIAL_TAR = os.path.join(DOWNLOAD_DIR, "spatial.tar.gz")
BIN_SIZE_DIR = "square_008um"

# Define final Scanpy-ready output directory
FINAL_DATASET_DIR = "/volumes/PostDoc/scanpy_8um_dataset"
FINAL_SPATIAL_DIR = os.path.join(FINAL_DATASET_DIR, "spatial")


def extract_tar(tar_path, extract_path):
    """Extracts a tar.gz file to a specified directory."""
    print(f"Extracting {tar_path}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_path)


def main():
    # 1. Setup temporary extraction directories
    temp_dir = os.path.join(DOWNLOAD_DIR, "temp_extraction")
    os.makedirs(temp_dir, exist_ok=True)

    # Print all directories
    print(f"DOWNLOAD_DIR: {DOWNLOAD_DIR}")
    print(f"BINNED_TAR: {BINNED_TAR}")
    print(f"SPATIAL_TAR: {SPATIAL_TAR}")
    print(f"BIN_SIZE_DIR: {BIN_SIZE_DIR}")
    print(f"FINAL_DATASET_DIR: {FINAL_DATASET_DIR}")
    print(f"FINAL_SPATIAL_DIR: {FINAL_SPATIAL_DIR}")
    print(f"temp_dir: {temp_dir}")


    # 2. Extract the archives
    if os.path.exists(BINNED_TAR) and os.path.exists(SPATIAL_TAR):
        extract_tar(BINNED_TAR, temp_dir)
        extract_tar(SPATIAL_TAR, temp_dir)
    else:
        print("Error: The required .tar.gz files were not found.")
        return

    # 3. Create the final directory structure
    os.makedirs(FINAL_SPATIAL_DIR, exist_ok=True)
    print(f"\nBuilding final structure in: {FINAL_DATASET_DIR}/")

    # 4. Define source paths from the extracted temp folders
    src_binned_dir = os.path.join(temp_dir, "binned_outputs", BIN_SIZE_DIR)
    print(f"src_binned_dir: {src_binned_dir}")

    src_binned_spatial = os.path.join(src_binned_dir, "spatial")
    print(f"src_binned_spatial: {src_binned_spatial}")

    src_global_spatial = os.path.join(temp_dir, "spatial")
    print(f"src_global_spatial: {src_global_spatial}")


    # 5. Move the HDF5 matrix
    h5_src = os.path.join(src_binned_dir, "filtered_feature_bc_matrix.h5")
    print(f"h5_src: {h5_src}")

    h5_dest = os.path.join(FINAL_DATASET_DIR, "filtered_feature_bc_matrix.h5")
    print(f"h5_dest: {h5_dest}")

    print("Moving filtered_feature_bc_matrix.h5...")
    shutil.copy2(h5_src, h5_dest)

    # 6. Move the Parquet coordinates AND Scale Factors from the binned folder
    print("Moving tissue_positions.parquet and scalefactors_json.json...")
    for filename in ["tissue_positions.parquet", "scalefactors_json.json"]:
        src_file = os.path.join(src_binned_spatial, filename)
        dest_file = os.path.join(FINAL_SPATIAL_DIR, filename)
        if os.path.exists(src_file):
            shutil.copy2(src_file, dest_file)

    # 7. Move the global spatial alignment images
    print("Merging global spatial images...")
    for filename in os.listdir(src_global_spatial):
        full_file_name = os.path.join(src_global_spatial, filename)
        if os.path.isfile(full_file_name):
            shutil.copy2(full_file_name, os.path.join(FINAL_SPATIAL_DIR, filename))

    ## 8. Clean up temporary extraction files
    #print("\nCleaning up temporary files...")
    #shutil.rmtree(temp_dir)
    #os.rmdir(temp_dir)

    print("\nSuccess! Your dataset is fully structured and ready for Scanpy.")


if __name__ == "__main__":
    main()
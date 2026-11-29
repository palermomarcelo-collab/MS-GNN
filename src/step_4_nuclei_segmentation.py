"""
# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
"""

import os
import time
import numpy as np
import pandas as pd
import tifffile as tiff
from stardist.models import StarDist2D
from csbdeep.data import PercentileNormalizer  # <-- Correct class imported here
from skimage.measure import regionprops_table

# 1. Define Paths
dataset_dir = "/volumes/PostDoc/visium_hd_breast_cancer"
image_path = os.path.join(dataset_dir, "tissue_image.tif")
output_dir = "/volumes/PostDoc/scanpy_8um_dataset/extracted_features"
os.makedirs(output_dir, exist_ok=True)

output_mask_path = os.path.join(output_dir, "nuclei_mask.tif")
output_features_path = os.path.join(output_dir, "cellular_nodes.parquet")


def main():
    start_time = time.time()
    print(f"{'=' * 50}\n[Phase C] Nuclei Segmentation & Feature Extraction\n{'=' * 50}")

    # 2. Load the Pre-trained StarDist Model
    print("\nLoading StarDist H&E model onto GPU...")
    model = StarDist2D.from_pretrained('2D_versatile_he')

    # 3. Lazy-Load the 2.64 GB TIF Image
    print(f"\nAccessing raw WSI: {image_path}")
    img = tiff.imread(image_path, aszarr=False)

    # Ensure image is in RGB format for normalization
    if img.ndim == 3 and img.shape[-1] == 3:
        pass
    elif img.ndim == 3 and img.shape[0] == 3:
        img = np.moveaxis(img, 0, -1)
    else:
        raise ValueError(f"Unexpected image shape: {img.shape}")

    # 4. Tile-Based Prediction
    print("\nSegmenting nuclei across the WSI (This is computationally heavy)...")

    # Instantiate the normalizer to scale pixel values between the 1st and 99.8th percentiles
    tile_normalizer = PercentileNormalizer(1, 99.8)

    # predict_instances_big handles the massive image by chunking it
    labels, details = model.predict_instances_big(
        img,
        axes='YXC',
        block_size=(4096, 4096, 3),
        min_overlap=(128, 128, 0),
        context=(128, 128, 0),
        normalizer=tile_normalizer,  # <-- Passing the class instance here
        n_tiles=None
    )

    print(f"Total nuclei identified: {len(details['coord'])}")

    # 5. Extract Morphological Features for the GNN
    print("\nExtracting morphological properties (texture, shape, intensity)...")
    props = regionprops_table(
        label_image=labels,
        intensity_image=img,
        properties=(
            'label',
            'centroid',
            'area',
            'eccentricity',
            'solidity',
            'intensity_mean',
            'intensity_max'
        )
    )

    # 6. Save the Output
    print("\nSaving feature vectors and segmentation mask...")
    df_nodes = pd.DataFrame(props)

    # Rename coordinates to match standard graph logic
    df_nodes.rename(columns={'centroid-0': 'y_coord', 'centroid-1': 'x_coord'}, inplace=True)

    # Save the node features as a Parquet file
    df_nodes.to_parquet(output_features_path, index=False)

    # Optional: Save the segmented mask
    tiff.imwrite(output_mask_path, labels, compression='zlib')

    total_time = time.time() - start_time
    print(f"\n[Success] Extraction complete in {total_time:.2f} seconds.")
    print(f"Cellular nodes saved to: {output_features_path}")


if __name__ == "__main__":
    main()
"""

# MS-GNN — Multimodal Spatial Graph Neural Network
# Copyright (c) 2026 Marcelo Benedeti Palermo
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE file)
# Commercial use requires a separate license: mbpalermo@edu.unisinos.br
================================================================================
Utility: Extract pixel -> micron scale factor from Visium HD scalefactors.
MS-GNN Manuscript | Marcelo Benedeti Palermo et al.
================================================================================

Reads the scalefactors_json.json file produced by 10x Space Ranger for the
Visium HD dataset used in the MS-GNN manuscript. Reports the raw JSON
contents and derives the microns-per-pixel conversion needed to convert
the pipeline's pixel-space measurements into physical units for the
manuscript.

USAGE:
    python3 extract_pixel_scale.py

WHY WE NEED THIS:
    The manuscript currently reports co-localization distances in pixels
    (e.g., "median nearest-neighbor distance 964 pixels", "radial distances
    50-500 pixels"). Reviewers have requested that these be reported in
    microns for biological interpretability. This script identifies the
    correct conversion factor from the 10x-provided metadata rather than
    guessing a typical value.
================================================================================
"""

import json
from pathlib import Path

# Path to the scalefactors JSON produced by Space Ranger
SCALEFACTORS_PATH = Path(
    "/Volumes/PostDoc/scanpy_8um_dataset/spatial/scalefactors_json.json"
)


def main():
    if not SCALEFACTORS_PATH.exists():
        print(f"ERROR: scalefactors file not found at {SCALEFACTORS_PATH}")
        print("       Check the actual path on your Mac and update the script.")
        return

    with open(SCALEFACTORS_PATH, "r") as f:
        sf = json.load(f)

    print("=" * 70)
    print("Raw contents of scalefactors_json.json")
    print("=" * 70)
    for key, value in sf.items():
        print(f"  {key}: {value}")
    print()

    print("=" * 70)
    print("Derivation of microns-per-pixel")
    print("=" * 70)

    # Method 1: some Visium HD outputs include microns_per_pixel directly
    if "microns_per_pixel" in sf:
        mpp = sf["microns_per_pixel"]
        print(f"  Method 1 (direct field):")
        print(f"    microns_per_pixel = {mpp}")
        print(f"    -> 1 pixel = {mpp:.4f} um")
        print(f"    -> 1 um = {1 / mpp:.4f} pixels")
        print()

    # Method 2: derive from bin size and spot diameter (Visium HD convention)
    # For 8um bins: spot_diameter_fullres pixels = 8 um -> mpp = 8 / diameter
    if "spot_diameter_fullres" in sf:
        diameter_px = sf["spot_diameter_fullres"]
        # For Visium HD 8um binning, each bin represents 8 microns
        bin_um = sf.get("bin_size_um", 8.0)
        mpp_derived = bin_um / diameter_px
        print(f"  Method 2 (derived from spot_diameter_fullres):")
        print(f"    spot_diameter_fullres = {diameter_px} pixels")
        print(f"    bin_size_um (assumed 8 for square_008um) = {bin_um}")
        print(f"    microns_per_pixel = {bin_um} / {diameter_px} = {mpp_derived:.4f}")
        print(f"    -> 1 pixel = {mpp_derived:.4f} um")
        print()

    print("=" * 70)
    print("Manuscript conversions (using the value above)")
    print("=" * 70)
    print("  If microns_per_pixel = X, then to convert manuscript pixel values:")
    print()
    print("  964 pixels (median NN distance Niche19 -> Niche7)  =  964 * X um")
    print("  440 pixels (permutation null expectation)          =  440 * X um")
    print("  50-500 pixels (Ripley L radial distances)          =  50X to 500X um")
    print()
    print("  Paste the correct X value into the conversation with Claude,")
    print("  or use the values below if one of the methods above succeeded.")

    # If we have a value, compute the actual conversions
    mpp_final = None
    if "microns_per_pixel" in sf:
        mpp_final = sf["microns_per_pixel"]
    elif "spot_diameter_fullres" in sf:
        mpp_final = sf.get("bin_size_um", 8.0) / sf["spot_diameter_fullres"]

    if mpp_final is not None:
        print()
        print("=" * 70)
        print(f"COMPUTED VALUES with microns_per_pixel = {mpp_final:.4f}")
        print("=" * 70)
        print(f"  964 pixels =  {964 * mpp_final:.2f} um  ({964 * mpp_final / 1000:.3f} mm)")
        print(f"  440 pixels =  {440 * mpp_final:.2f} um  ({440 * mpp_final / 1000:.3f} mm)")
        print(f"   50 pixels =  {50  * mpp_final:.2f} um")
        print(f"  500 pixels =  {500 * mpp_final:.2f} um")
        print()
        print("  Send these values to Claude to complete the pixel -> um conversion")
        print("  in the manuscript.")


if __name__ == "__main__":
    main()

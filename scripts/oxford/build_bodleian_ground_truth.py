#!/usr/bin/env python3
"""Build the reconstruction ground truth of the Bodleian Library site, which the Oxford Spires release does not ship.

For the other four sites the release has reconstruction_benchmark/<session>/gt_cloud_merged.pcd and gt_cloud.bt. For
the Bodleian Library this tool makes the same two files from the site's terrestrial scans
(ground_truth_map/bodleian-library/individual_cloud_e57.zip, unpacked) with the steps of process_gt_cloud in the
dataset's reconstruction benchmark (oxford_spires_dataset, scripts/reconstruction_benchmark/main.py): E57 to PCD,
OctoMap of all scans at 0.1 m, and all scans merged on a 1 cm voxel grid.

Requires the Oxford Spires dataset tools (oxspires_tools). The merge holds every scan point in memory at once (1.27 G
points with colour for this site); the paper's ground truth was merged tile by tile with the same voxel grid and averaging.

Example:
    scripts/oxford/build_bodleian_ground_truth.py /data/OxfordSpires/ground_truth_map/bodleian-library/individual_cloud_e57 \\
        /data/oxford_gt/bodleian-library
"""

import argparse
from pathlib import Path

from oxspires_tools.cpp import processPCDFolder
from oxspires_tools.point_cloud import merge_downsample_vilens_slam_clouds
from oxspires_tools.utils import convert_e57_folder_to_pcd_folder

OCTOMAP_RESOLUTION_M = 0.1
VOXEL_M = 0.01


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("e57_folder", type=Path, help="unpacked individual_cloud_e57 folder of the site")
    parser.add_argument("output", type=Path, help="folder for gt_cloud_merged.pcd, gt_cloud.bt and the PCD scans")
    arguments = parser.parse_args()
    pcd_folder = arguments.output / "individual_cloud_pcd"
    arguments.output.mkdir(parents=True, exist_ok=True)
    convert_e57_folder_to_pcd_folder(arguments.e57_folder, pcd_folder)
    processPCDFolder(str(pcd_folder), OCTOMAP_RESOLUTION_M, str(arguments.output / "gt_cloud.bt"))
    merge_downsample_vilens_slam_clouds(pcd_folder, VOXEL_M, arguments.output / "gt_cloud_merged.pcd")


if __name__ == "__main__":
    main()

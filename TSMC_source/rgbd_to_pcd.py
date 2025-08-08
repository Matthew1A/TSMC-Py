import re
import os
import numpy as np
import open3d as o3d
from PIL import Image
import pymeshlab
import argparse
import json

parser = argparse.ArgumentParser(description="Convert RGB and depth images into point cloud ply files.")
parser.add_argument('--data_path', type=str, required=True, help="Paths to dataset")
parser.add_argument('--RGBD_path', type=str, required=True, help="Paths to RGB and depth images")
parser.add_argument('--intrinsics_path', type=str, required=True, help="Paths to intrinsics")
parser.add_argument('--extrinsics_path', type=str, required=True, help="Paths to extrinsics")

args = parser.parse_args()

data_path = args.data_path
RGBD_path = args.RGBD_path
intrinsics_path = args.intrinsics_path
extrinsics_path = args.extrinsics_path

# Paths to RGB and depth images
rgb_paths = [
    os.path.join(RGBD_path, "cam0/rgb"),
    os.path.join(RGBD_path, "cam1/rgb"),
    os.path.join(RGBD_path, "cam2/rgb"),
    os.path.join(RGBD_path, "cam3/rgb")
]
depth_paths = [
    os.path.join(RGBD_path, "cam0/trans_depth"),
    os.path.join(RGBD_path, "cam1/trans_depth"),
    os.path.join(RGBD_path, "cam2/trans_depth"),
    os.path.join(RGBD_path, "cam3/trans_depth")
]

global_extrinsics = np.load(extrinsics_path)
# Load the JSON
with open(intrinsics_path, "r") as f:
    config = json.load(f)

# Mapping from index to serial number
camera_config = config["camera_config"]

# Intrinsic matrix list (in camera index order)
intrinsic_matrices = []

for cam_idx in range(len(camera_config)):
    serial = camera_config[str(cam_idx)]
    intrinsics = config["device_calibration"][serial]["optimal_intrinsics"]

    fx = intrinsics["fx"] / 2.0
    fy = intrinsics["fy"] / 2.0
    cx = intrinsics["cx"] / 2.0
    cy = intrinsics["cy"] / 2.0

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ])
    intrinsic_matrices.append(K)



# Create point cloud from RGB and depth images
def create_point_cloud(rgb_path, depth_path, intrinsic_matrix, extrinsic_matrix=None):
    rgb_image = np.array(Image.open(rgb_path))
    depth_image = np.array(Image.open(depth_path))
    depth_image
    # Convert depth image to meters
    if depth_image.dtype != np.float32:
        depth_image = depth_image.astype(np.float32)
        
    depth_image /= 1.0  

    rgb_o3d = o3d.geometry.Image(rgb_image)
    depth_o3d = o3d.geometry.Image(depth_image)
    rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, convert_rgb_to_intensity=False, depth_trunc = 4
    )

    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.intrinsic_matrix = intrinsic_matrix


    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsic, extrinsic_matrix)

    #if extrinsic_matrix is not None:
       # pcd.transform(np.linalg.inv(extrinsic_matrix))
    
    return pcd


# Process and merge point clouds frame by frame
frame_count = len(os.listdir(rgb_paths[0]))  #
merged_frames = []

for frame_idx in range(0, frame_count):
    frame_pcds = []

    for cam_idx in range(4): # manually synchronize multi-cameras (dataset revisement needed)
        #print(cam_idx)
        rgb_file = os.path.join(rgb_paths[cam_idx], f"{frame_idx+1}.png")
        depth_file = os.path.join(depth_paths[cam_idx], f"{frame_idx+1}_depth.png")
        print(f"cam {cam_idx}: ", rgb_file, depth_file)
        if not os.path.exists(rgb_file) or not os.path.exists(depth_file):
            print(f"Missing files: {rgb_file} or {depth_file}")
            continue
        #print(rgb_file, depth_file, intrinsic_matrices[cam_idx], global_extrinsics[cam_idx])
        pcd = create_point_cloud(rgb_file, depth_file, intrinsic_matrices[cam_idx], global_extrinsics[cam_idx])
        #o3d.visualization.draw_geometries([pcd])
        frame_pcds.append(pcd)

    if frame_pcds:
        merged_pcd = frame_pcds[0]
        merged_pcd += frame_pcds[1]
        merged_pcd += frame_pcds[2]
        merged_pcd += frame_pcds[3]
        #o3d.visualization.draw_geometries([merged_pcd])
        point_cloud_path = os.path.join(data_path, "sync_pointclouds")
        if not os.path.exists(point_cloud_path):
            os.makedirs(point_cloud_path)
        
        o3d.io.write_point_cloud(os.path.join(point_cloud_path, f"{frame_idx+1:04}.ply"), merged_pcd)

        #o3d.io.write_point_cloud(os.path.join(point_cloud_path, f"{frame_idx+1:04}.ply"), merged_pcd)
        merged_frames.append(merged_pcd)



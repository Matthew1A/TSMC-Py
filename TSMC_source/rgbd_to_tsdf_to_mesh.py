import re
import os
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
import pymeshlab
import argparse
import json

from skimage import measure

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



# Process and merge point clouds frame by frame
frame_count = len(os.listdir(rgb_paths[0]))  #



output_mesh_path = os.path.join(data_path, "sync_meshes")
output_tsdf_path = os.path.join(data_path, "sync_tsdf")
os.makedirs(output_mesh_path, exist_ok=True)
os.makedirs(output_tsdf_path, exist_ok=True)
volume_size = 5.0  # meters, adjust based on your scene size
resolution = 256
voxel_length = volume_size / resolution  # e.g., 5.0 / 256 = ~0.0195 meters per voxel
print(voxel_length)

cam_positions = global_extrinsics[:, :3, 3]  # Extract camera translations
min_bound = cam_positions.min(axis=0) - 1.0
max_bound = cam_positions.max(axis=0) + 1.0
origin = min_bound
length = np.max(max_bound - min_bound)
print(origin)
for frame_idx in range(0, 10):
    # Initialize a fresh TSDF volume for this frame
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.01,  # Adjust based on your resolution needs
        sdf_trunc=0.04,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=length,
        resolution=resolution,  # e.g., 256 for 256x256x256
        origin=origin,  # Center of the volume
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        sdf_trunc=0.04
    )


    for cam_idx in range(4):
        rgb_file = os.path.join(rgb_paths[cam_idx], f"{frame_idx+1}.png")
        depth_file = os.path.join(depth_paths[cam_idx], f"{frame_idx+1}_depth.png")
        print(f"cam {cam_idx}: ", rgb_file, depth_file)

        if not os.path.exists(rgb_file) or not os.path.exists(depth_file):
            print(f"Missing files: {rgb_file} or {depth_file}")
            continue

        rgb_raw = Image.open(rgb_file).convert("RGB")
        depth_raw = Image.open(depth_file)

        rgb_o3d = o3d.geometry.Image(np.asarray(rgb_raw).astype(np.uint8))

        # Make sure depth is 16-bit uint (in millimeters) as Open3D prefers
        depth_np = np.asarray(depth_raw)
        if depth_np.dtype != np.uint16:
            # Assume it's in float meters -> convert to mm and cast
            depth_np_mm = (depth_np * 1000.0).astype(np.uint16)
        else:
            depth_np_mm = depth_np

        depth_o3d = o3d.geometry.Image(depth_np_mm)

        # Construct RGBD image
        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d,
            convert_rgb_to_intensity=False,
            depth_scale=1000.0,  # because we are using mm
            depth_trunc=3
        )


        intrinsic = o3d.camera.PinholeCameraIntrinsic(1920, 1080, intrinsic_matrices[cam_idx])
        #intrinsic.intrinsic_matrix = intrinsic_matrices[cam_idx]

        volume.integrate(
            rgbd_image,
            intrinsic,
            global_extrinsics[cam_idx]
        )

    # Extract mesh from TSDF
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()

    '''
    points = np.asarray(mesh.vertices)
    center = points.mean(axis=0)
    points_centered = points - center
    _, _, vh = np.linalg.svd(points_centered, full_matrices=False)
    R_pca = vh.T  # Each column is a principal axis

    # Step 3: Rotate mesh to align with world XYZ (undo PCA orientation)
    R_align = np.linalg.inv(R_pca)  # Align mesh's axes to world
    mesh.rotate(R_align, center=center)

    if R_pca[2, 2] < 0:
        R_pca[:, 2] *= -1

    # Optional: force X to point rightward (positive X)
    if R_pca[0, 0] < 0:
        R_pca[:, 0] *= -1

    R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi / 4))  # example: rotate 90 deg around
    mesh.rotate(R, center=mesh.get_center())
    '''
    R = mesh.get_rotation_matrix_from_xyz((0, np.pi / 4, 0))  # example: rotate 90 deg around
    mesh.rotate(R, center=mesh.get_center())

    #mesh.simplify_quadric_decimation(1000000, boundary_weight = 10)
    mesh_path = os.path.join(output_mesh_path, f"{frame_idx+1:04}.obj")
    o3d.io.write_triangle_mesh(mesh_path, mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(mesh_path)
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=200000)
    ms.save_current_mesh(mesh_path, save_textures=False)
    print(f"Saved mesh: {mesh_path}")




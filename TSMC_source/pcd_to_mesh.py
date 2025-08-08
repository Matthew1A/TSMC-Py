import re
import os
import numpy as np
import open3d as o3d
from PIL import Image
import pymeshlab
import argparse

parser = argparse.ArgumentParser(description="Convert point cloud ply files into meshes (obj).")
parser.add_argument('--data_path', type=str, required=True, help="Paths to RGB and depth images")

args = parser.parse_args()

data_path = args.data_path
point_cloud_path = os.path.join(data_path, "sync_pointclouds")
if not os.path.exists(point_cloud_path):
    os.makedirs(point_cloud_path)


ply_path = os.path.join(point_cloud_path, "selected")
obj_path = os.path.join(data_path, "mesh")
if not os.path.exists(obj_path):
    os.makedirs(obj_path)

input_dir = ply_path
output_root_dir = obj_path

ply_files = [f for f in os.listdir(input_dir) if f.endswith('.ply')]
print(ply_files)
# Initialize the MeshLab script interface
for ply_file in ply_files:
    print(ply_file)
    ms = pymeshlab.MeshSet()
    
    # Load the point cloud file (PLY, XYZ, or other formats)
    ms.load_new_mesh(os.path.join(ply_path, ply_file))  # Replace with your point cloud file
    
    # In this example, we are selecting vertices within a specified range for x, y, z coordinates
    condition = "(x >= -2) && (x <= 1.6) && (y >= -1.8) && (y <= 1.8) && (z >= -0.9) && (z <= 4.4)"
    inverted_condition = "(x < -2 || x > 1.6 || y < -1.8 || y > 1.8 || z < -0.9 || z > 4.4)" 
    # Apply Poisson Surface Reconstruction (or use BPA)
    ms.compute_normal_for_point_clouds(k = 10)
    ms.generate_surface_reconstruction_screened_poisson(depth = 9)  # Poisson reconstruction
    ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=60000)
    
    ms.apply_filter("compute_selection_by_condition_per_vertex", condselect=inverted_condition)
    
    # Expand the selection to include connected faces
    ms.apply_filter("compute_selection_by_condition_per_face", condselect="vsel0,vsel1,vsel2")
    
    ms.apply_filter("meshing_remove_selected_vertices")
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize = 2000)
    # Save the output as a mesh (OBJ, STL, etc.)
    ms.save_current_mesh(os.path.join(obj_path, ply_file.replace('.ply', f'.obj')))  # Replace with desired output file